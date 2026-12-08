#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Comprehensive GPU-vs-CPU quantization accuracy verification suite:
  Test A: CoreML GPU quantizers (direct INT4, blockwise INT4, batched 1D LUT6 K-means)
          vs official CPU coremltools / reference code on real RWKV7-1.5B weights.
  Test B: Actual exported GGUF files (1.5B Q6_K, 2.9B/7.2B/13.3B Q4_K_M) decoded via
          official gguf.GGUFReader + gguf.quants.dequantize vs original .pth weights,
          plus GPU Q8_0 vs official CPU gguf.quants.Q8_0.
  Test C: End-to-end RWKV7-1.5B LAMBADA50 accuracy, PPL, and logits parity on cuda:0
          comparing FP32/BF16 baseline vs exported GGUF Q6_K vs CoreML direct-int4-lut6-mix.
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import coremltools as ct
from coremltools.optimize.torch.palettization import (
    PostTrainingPalettizer,
    PostTrainingPalettizerConfig,
)
from coremltools.optimize.torch.quantization import (
    PostTrainingQuantizer,
    PostTrainingQuantizerConfig,
)
import gguf
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
COREML_DIR = SCRIPT_DIR / 'rwkv-coreml'
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(COREML_DIR))

from convert_rwkv_pth_to_gguf_gpu import gpu_quantize_q8_0  # noqa: E402
from convert_rwkv_to_coreml_gpu import (  # noqa: E402
    DIRECT_INT4_MODULE_SUFFIXES,
    _gpu_batched_kmeans_1d,
    _gpu_quantize_int_per_block,
    _gpu_quantize_int_per_channel,
    _reconstruct_weight_cpu,
    QuantizedResult,
)
from rwkv_src.rwkv_modeling import RWKV_RNN  # noqa: E402
from rwkv_src.rwkv_tokenizer import RWKV_TOKENIZER  # noqa: E402


PTH_DIR = Path(os.environ.get('RWKV_PTH_DIR', '/home/rwkv/alic-li/rwkv_weights/glm'))
OUT_DIR = Path(os.environ.get('RWKV_OUT_DIR', '/home/rwkv/alic-li/rwkv_weights/g1m_mobile'))
VOCAB_PATH = REPO_ROOT / 'assets' / 'rwkv_vocab_v20230424.txt'
LAMBADA_PATH = REPO_ROOT / 'assets' / 'lambada_test_50.txt'

VALID_SIZES = ('1.5b', '2.9b', '7.2b', '13.3b')
MODEL_SPECS: dict[str, tuple[str, str, bool]] = {
    '1.5b': ('rwkv7-g1m-1.5b-20261130-ctx65536.pth', 'rwkv7-g1m-1.5b-20261130-ctx65536-Q6_K.gguf', True),
    '2.9b': ('rwkv7-g1m-2.9b-20261130-ctx65536.pth', 'rwkv7-g1m-2.9b-20261130-ctx65536-Q4_K_M.gguf', False),
    '7.2b': ('rwkv7-g1m-7.2b-20261130-ctx65536.pth', 'rwkv7-g1m-7.2b-20261130-ctx65536-Q4_K_M.gguf', False),
    '13.3b': ('rwkv7-g1m-13.3b-20261130-ctx65536.pth', 'rwkv7-g1m-13.3b-20261130-ctx65536-Q4_K_M.gguf', False),
}
LERP_COMPONENT_ORDER = ('r', 'w', 'k', 'v', 'a', 'g')
LAYER0_DUMMY_SUFFIXES = ('.time_mix_v0.weight', '.time_mix_v1.weight', '.time_mix_v2.weight')
UNQUANTIZED_LORA_SUFFIXES = (
    '.time_mix_v1.weight',
    '.time_mix_v2.weight',
    '.time_mix_a1.weight',
    '.time_mix_a2.weight',
    '.time_mix_g1.weight',
    '.time_mix_g2.weight',
)
QTYPE_MIN_THRESHOLDS: dict[str, tuple[float, float]] = {
    'F32': (100.0, 0.99999),
    'F16': (55.0, 0.99999),
    'BF16': (42.0, 0.9999),
    'Q8_0': (40.0, 0.9999),
    'Q6_K': (30.0, 0.999),
    'Q4_K': (18.0, 0.99),
}


def _parse_sizes(raw: str) -> list[str]:
    parts = [p.strip().lower() for p in raw.split(',')]
    if not raw.strip() or any(not p for p in parts):
        raise ValueError(f'Invalid --sizes argument {raw!r}; expected non-empty comma-separated list from {VALID_SIZES}')
    unknown = [p for p in parts if p not in MODEL_SPECS]
    if unknown:
        raise ValueError(f'Unknown model size(s) in --sizes: {unknown}; valid sizes are {VALID_SIZES}')
    ordered: list[str] = []
    for p in parts:
        if p not in ordered:
            ordered.append(p)
    return ordered


def _metrics(ref: np.ndarray | torch.Tensor, approx: np.ndarray | torch.Tensor) -> tuple[float, float, float, float]:
    if isinstance(ref, torch.Tensor):
        r = ref.detach().float().cpu().numpy().ravel()
    else:
        r = np.asarray(ref, dtype=np.float32).ravel()
    if isinstance(approx, torch.Tensor):
        a = approx.detach().float().cpu().numpy().ravel()
    else:
        a = np.asarray(approx, dtype=np.float32).ravel()
    assert r.shape == a.shape, f'Shape mismatch in _metrics: {r.shape} vs {a.shape}'

    n_elems = int(r.size)
    chunk_elems = 1_048_576
    max_abs = 0.0
    sum_r2 = 0.0
    sum_a2 = 0.0
    sum_diff2 = 0.0
    dot_ra = 0.0
    for start in range(0, n_elems, chunk_elems):
        end = min(n_elems, start + chunk_elems)
        rc = np.asarray(r[start:end], dtype=np.float64)
        ac = np.asarray(a[start:end], dtype=np.float64)
        dc = rc - ac
        max_abs = max(max_abs, float(np.max(np.abs(dc))))
        sum_r2 += float(np.dot(rc, rc))
        sum_a2 += float(np.dot(ac, ac))
        sum_diff2 += float(np.dot(dc, dc))
        dot_ra += float(np.dot(rc, ac))

    rmse = math.sqrt(sum_diff2 / max(n_elems, 1))
    if sum_r2 == 0.0 and sum_a2 == 0.0:
        cos = 1.0
        sqnr_db = float('inf')
    elif sum_r2 == 0.0 or sum_a2 == 0.0:
        cos = 0.0
        sqnr_db = 0.0 if sum_r2 > 0.0 else float('-inf')
    else:
        denom = math.sqrt(sum_r2) * math.sqrt(sum_a2)
        cos = max(-1.0, min(1.0, dot_ra / denom))
        sqnr_db = 300.0 if sum_diff2 == 0.0 else 10.0 * math.log10(sum_r2 / max(sum_diff2, 1e-300))
    return max_abs, rmse, sqnr_db, cos


def _ref_direct_int4_per_channel_cpu(weight: torch.Tensor) -> torch.Tensor:
    w = weight.detach().float().cpu()
    qmin, qmax = -8, 7
    xmax = torch.amax(w, dim=1, keepdim=True)
    xmin = torch.amin(w, dim=1, keepdim=True)
    abs_bound = torch.maximum(xmax.abs(), xmin.abs())
    scale = (2.0 * abs_bound) / float(qmax - qmin)
    scale = torch.clamp(scale, min=torch.finfo(torch.float32).eps)
    q = torch.round(w / scale).clamp(qmin, qmax)
    return q * scale


def test_a_coreml_gpu_vs_cpu(sd_15b: dict[str, torch.Tensor]) -> None:
    print('\n' + '=' * 72)
    print('TEST A: CoreML GPU Quantizers vs Official CPU coremltools (1.5B Real Weights)')
    print('=' * 72)

    # A1. Direct INT4 per-channel
    print('\n[A1] Direct INT4 per-channel (GPU vs CPU _compute_direct_int4_per_channel):')
    for key in ['blocks.0.att.receptance.weight', 'blocks.12.ffn.key.weight', 'blocks.23.ffn.value.weight']:
        w_cpu = sd_15b[key].float()
        ref_cpu = _ref_direct_int4_per_channel_cpu(w_cpu)
        q_g, s_g = _gpu_quantize_int_per_channel(w_cpu.cuda(), 4)
        rec_g = _reconstruct_weight_cpu(
            QuantizedResult('int', 'cuda:0', 4, tuple(w_cpu.shape), q_i8=q_g, scale_f32=s_g)
        )
        diff_gc, _, _, _ = _metrics(ref_cpu, rec_g)
        _, rmse_c, sqnr_c, cos_c = _metrics(w_cpu, ref_cpu)
        _, rmse_g, sqnr_g, cos_g = _metrics(w_cpu, rec_g)
        n_diff = int((ref_cpu != rec_g).sum().item())
        print(
            f'  {key:<32} | diff_elems={n_diff}/{w_cpu.numel()} max|GPU-CPU|={diff_gc:.2e} | CPU SQNR={sqnr_c:.2f}dB cos={cos_c:.6f} '
            f'| GPU SQNR={sqnr_g:.2f}dB cos={cos_g:.6f}'
        )
        assert abs(sqnr_g - sqnr_c) < 0.05 and abs(cos_g - cos_c) < 1e-4

    # A2. Blockwise INT4 (block_size=128) vs official PostTrainingQuantizer
    print('\n[A2] Blockwise INT4 (block_size=128, 13.3B recipe) GPU vs Official CPU PostTrainingQuantizer:')
    ptq_cfg = PostTrainingQuantizerConfig.from_dict(
        {'global_config': {'weight_dtype': 'int4', 'granularity': 'per_block', 'block_size': 128}}
    )
    for key in ['blocks.0.att.receptance.weight', 'blocks.12.ffn.key.weight']:
        w_cpu = sd_15b[key].float()
        lin = nn.Linear(w_cpu.shape[1], w_cpu.shape[0], bias=False)
        lin.weight = nn.Parameter(w_cpu.clone())
        t0 = time.time()
        lin_cpu = PostTrainingQuantizer(nn.Sequential(lin), ptq_cfg).compress(inplace=True)
        dt_cpu = time.time() - t0
        ref_cpu = lin_cpu[0].weight.detach().float()

        t0 = time.time()
        q_g, s_g = _gpu_quantize_int_per_block(w_cpu.cuda(), 4, 128)
        torch.cuda.synchronize()
        rec_g = _reconstruct_weight_cpu(
            QuantizedResult('int', 'cuda:0', 4, tuple(w_cpu.shape), q_i8=q_g, scale_f32=s_g, block_size=128)
        )
        dt_gpu = time.time() - t0
        diff_gc, _, _, _ = _metrics(ref_cpu, rec_g)
        _, _, sqnr_c, cos_c = _metrics(w_cpu, ref_cpu)
        _, _, sqnr_g, cos_g = _metrics(w_cpu, rec_g)
        print(
            f'  {key:<32} | max|GPU-CPU|={diff_gc:.2e} | CPU {sqnr_c:.2f}dB ({dt_cpu:.3f}s) '
            f'| GPU {sqnr_g:.2f}dB cos={cos_g:.6f} ({dt_gpu:.4f}s)'
        )

    # A3. LUT6 (n_bits=6, group_size=16) vs official PostTrainingPalettizer
    print('\n[A3] LUT6 (per_grouped_channel, group_size=16) GPU K-means vs Official CPU PostTrainingPalettizer:')
    pal_cfg = PostTrainingPalettizerConfig.from_dict(
        {'global_config': {'n_bits': 6, 'granularity': 'per_grouped_channel', 'group_size': 16}}
    )
    ln0_w = sd_15b['blocks.0.ln0.weight'].float().flatten()
    ln0_b = sd_15b['blocks.0.ln0.bias'].float().flatten()
    emb_fused = F.layer_norm(sd_15b['emb.weight'][:1024].float(), (2048,), weight=ln0_w, bias=ln0_b).detach()
    lut_cases = [
        ('blocks.0.att.output.weight', sd_15b['blocks.0.att.output.weight'].float(), False),
        ('blocks.12.att.output.weight', sd_15b['blocks.12.att.output.weight'].float(), False),
        ('blocks.12.att.g1 (T)', sd_15b['blocks.12.att.g1'].float().t().contiguous(), False),
        ('emb_fused[:1024]', emb_fused, True),
        ('head.weight[:1024]', sd_15b['head.weight'][:1024].float(), False),
    ]
    for label, w_cpu, is_emb in lut_cases:
        mod = nn.Embedding(w_cpu.shape[0], w_cpu.shape[1]) if is_emb else nn.Linear(w_cpu.shape[1], w_cpu.shape[0], bias=False)
        mod.weight = nn.Parameter(w_cpu.clone())
        t0 = time.time()
        pm = PostTrainingPalettizer(nn.Sequential(mod), pal_cfg).compress(num_kmeans_workers=8, inplace=True)
        dt_cpu = time.time() - t0
        ref_cpu = pm[0].weight.detach().float()

        t0 = time.time()
        idx_g, lut_g = _gpu_batched_kmeans_1d(w_cpu.cuda(), n_bits=6, group_size=16, num_iters=100, group_batch=256)
        torch.cuda.synchronize()
        dt_gpu = time.time() - t0
        rec_g = _reconstruct_weight_cpu(
            QuantizedResult('lut', 'cuda:0', 6, tuple(w_cpu.shape), indices_u8=idx_g, lut_f32=lut_g, group_size=16)
        )

        _, rmse_c, sqnr_c, cos_c = _metrics(w_cpu, ref_cpu)
        _, rmse_g, sqnr_g, cos_g = _metrics(w_cpu, rec_g)
        print(
            f'  {label:<28} | CPU: RMSE={rmse_c:.6f} SQNR={sqnr_c:.2f}dB cos={cos_c:.6f} ({dt_cpu:.2f}s) '
            f'| GPU: RMSE={rmse_g:.6f} SQNR={sqnr_g:.2f}dB cos={cos_g:.6f} ({dt_gpu:.3f}s)'
        )
        assert sqnr_g >= sqnr_c - 0.5, f'GPU LUT6 SQNR unexpectedly lower than CPU for {label}'


def _map_gguf_name_to_pth(gname: str) -> tuple[str | None, bool]:
    """Map GGUF tensor name back to original .pth key and whether LoRA transpose applies."""
    if gname == 'token_embd.weight':
        return 'emb.weight', False
    if gname == 'token_embd_norm.weight':
        return 'blocks.0.ln0.weight', False
    if gname == 'token_embd_norm.bias':
        return 'blocks.0.ln0.bias', False
    if gname == 'output_norm.weight':
        return 'ln_out.weight', False
    if gname == 'output_norm.bias':
        return 'ln_out.bias', False
    if gname == 'output.weight':
        return 'head.weight', False
    if not gname.startswith('blk.'):
        return None, False
    parts = gname.split('.')
    bid = parts[1]
    rest = '.'.join(parts[2:])
    direct_map = {
        'attn_norm.weight': f'blocks.{bid}.ln1.weight',
        'attn_norm.bias': f'blocks.{bid}.ln1.bias',
        'attn_norm_2.weight': f'blocks.{bid}.ln2.weight',
        'attn_norm_2.bias': f'blocks.{bid}.ln2.bias',
        'time_mix_receptance.weight': f'blocks.{bid}.att.receptance.weight',
        'time_mix_key.weight': f'blocks.{bid}.att.key.weight',
        'time_mix_value.weight': f'blocks.{bid}.att.value.weight',
        'time_mix_output.weight': f'blocks.{bid}.att.output.weight',
        'time_mix_ln.weight': f'blocks.{bid}.att.ln_x.weight',
        'time_mix_ln.bias': f'blocks.{bid}.att.ln_x.bias',
        'time_mix_w0.weight': f'blocks.{bid}.att.w0',
        'time_mix_a0.weight': f'blocks.{bid}.att.a0',
        'time_mix_v0.weight': f'blocks.{bid}.att.v0',
        'time_mix_k_k.weight': f'blocks.{bid}.att.k_k',
        'time_mix_k_a.weight': f'blocks.{bid}.att.k_a',
        'time_mix_r_k.weight': f'blocks.{bid}.att.r_k',
        'channel_mix_lerp_k.weight': f'blocks.{bid}.ffn.x_k',
        'channel_mix_key.weight': f'blocks.{bid}.ffn.key.weight',
        'channel_mix_value.weight': f'blocks.{bid}.ffn.value.weight',
    }
    if rest in direct_map:
        return direct_map[rest], False
    lora_map = {
        'time_mix_w1.weight': f'blocks.{bid}.att.w1',
        'time_mix_w2.weight': f'blocks.{bid}.att.w2',
        'time_mix_a1.weight': f'blocks.{bid}.att.a1',
        'time_mix_a2.weight': f'blocks.{bid}.att.a2',
        'time_mix_v1.weight': f'blocks.{bid}.att.v1',
        'time_mix_v2.weight': f'blocks.{bid}.att.v2',
        'time_mix_g1.weight': f'blocks.{bid}.att.g1',
        'time_mix_g2.weight': f'blocks.{bid}.att.g2',
    }
    if rest in lora_map:
        return lora_map[rest], True
    return None, False


def _reconstruct_lerp_fused_ref(sd: dict[str, torch.Tensor], bid: int) -> np.ndarray:
    """Stack source x_{r,w,k,v,a,g} tensors into exact GGUF time_mix_lerp_fused layout (6, C)."""
    parts = [sd[f'blocks.{bid}.att.x_{comp}'].float().numpy().reshape(-1) for comp in LERP_COMPONENT_ORDER]
    return np.stack(parts, axis=0)


def _verify_gguf_reader(
    size: str,
    gguf_name: str,
    reader: object,
    sd: dict[str, torch.Tensor],
    sample_layers: set[int],
) -> dict[str, list[tuple[float, float]]]:
    stats_by_qtype: dict[str, list[tuple[float, float]]] = defaultdict(list)
    verified_tensors: dict[str, str] = {}
    is_q4_k_m = 'Q4_K_M' in gguf_name

    for tensor in reader.tensors:  # type: ignore[attr-defined]
        if tensor.name.endswith(UNQUANTIZED_LORA_SUFFIXES):
            assert tensor.tensor_type.name in ('BF16', 'F16'), (
                f'Expected unquantized BF16/F16 for {size} {tensor.name}, got {tensor.tensor_type.name}'
            )
        elif tensor.name == 'output.weight':
            assert tensor.tensor_type.name == 'Q6_K', (
                f'Expected Q6_K for {size} output.weight, got {tensor.tensor_type.name}'
            )
        elif is_q4_k_m and tensor.name.endswith(('time_mix_output.weight', 'channel_mix_value.weight')):
            assert tensor.tensor_type.name == 'Q4_K', (
                f'Expected Q4_K (pinned llama.cpp) for {size} {tensor.name}, got {tensor.tensor_type.name}'
            )
        elif tensor.name.endswith('.time_mix_lerp_fused.weight'):
            assert tensor.tensor_type == gguf.GGMLQuantizationType.F32, (
                f'Expected F32 for {size} {tensor.name}, got {tensor.tensor_type.name}'
            )

        if tensor.name.startswith('blk.'):
            bid = int(tensor.name.split('.')[1])
            if bid not in sample_layers:
                continue
            if bid == 0 and tensor.name.endswith(LAYER0_DUMMY_SUFFIXES):
                continue  # dummy v0/v1/v2 duplicated from a0/a1/a2 in layer 0
            if tensor.name == f'blk.{bid}.time_mix_lerp_fused.weight':
                assert tensor.tensor_type == gguf.GGMLQuantizationType.F32, (
                    f'Expected F32 for {size} {tensor.name}, got {tensor.tensor_type.name}'
                )
                ref = _reconstruct_lerp_fused_ref(sd, bid)
                n_embd = ref.shape[1]
                expected_gguf_shape = (n_embd, 1, 1, len(LERP_COMPONENT_ORDER))
                actual_gguf_shape = tuple(int(d) for d in tensor.shape)
                assert actual_gguf_shape == expected_gguf_shape, (
                    f'Unexpected GGUF shape for {size} {tensor.name}: '
                    f'got {actual_gguf_shape}, expected {expected_gguf_shape}'
                )
                deq = gguf.quants.dequantize(tensor.data, tensor.tensor_type)
                assert np.all(np.isfinite(deq)), f'Non-finite values in {size} {tensor.name}'
                expected_deq_shape = (len(LERP_COMPONENT_ORDER), 1, 1, n_embd)
                assert deq.shape == expected_deq_shape, (
                    f'Unexpected decoded shape for {size} {tensor.name}: '
                    f'got {deq.shape}, expected {expected_deq_shape}'
                )
                deq_2d = deq.reshape(len(LERP_COMPONENT_ORDER), n_embd)
                _, _, sqnr, cos = _metrics(ref, deq_2d)
                min_sqnr, min_cos = QTYPE_MIN_THRESHOLDS['F32']
                assert sqnr >= min_sqnr and cos >= min_cos, (
                    f'Accuracy threshold failed for {size} {tensor.name} (F32): '
                    f'SQNR={sqnr:.2f}dB (<{min_sqnr}), cos={cos:.6f} (<{min_cos})'
                )
                verified_tensors[tensor.name] = 'F32'
                stats_by_qtype['F32'].append((sqnr, cos))
                continue

        pth_key, is_lora_t = _map_gguf_name_to_pth(tensor.name)
        if pth_key is None or pth_key not in sd:
            continue
        deq = gguf.quants.dequantize(tensor.data, tensor.tensor_type)
        assert np.all(np.isfinite(deq)), f'Non-finite values in {size} {tensor.name}'
        ref = sd[pth_key].float().numpy()
        if is_lora_t:
            ref = ref.T
        ref = np.squeeze(ref)
        deq = np.squeeze(deq)
        _, _, sqnr, cos = _metrics(ref, deq)
        qt_name = tensor.tensor_type.name
        if qt_name in QTYPE_MIN_THRESHOLDS:
            min_sqnr, min_cos = QTYPE_MIN_THRESHOLDS[qt_name]
            assert sqnr >= min_sqnr and cos >= min_cos, (
                f'Accuracy threshold failed for {size} {tensor.name} ({qt_name}): '
                f'SQNR={sqnr:.2f}dB (<{min_sqnr}), cos={cos:.6f} (<{min_cos})'
            )
        verified_tensors[tensor.name] = qt_name
        stats_by_qtype[qt_name].append((sqnr, cos))

    required_names = {'token_embd.weight', 'output.weight'}
    for bid in sample_layers:
        required_names.update({
            f'blk.{bid}.time_mix_lerp_fused.weight',
            f'blk.{bid}.time_mix_receptance.weight',
            f'blk.{bid}.time_mix_key.weight',
            f'blk.{bid}.time_mix_value.weight',
            f'blk.{bid}.time_mix_output.weight',
            f'blk.{bid}.channel_mix_key.weight',
            f'blk.{bid}.channel_mix_value.weight',
        })
    missing = sorted(required_names - set(verified_tensors.keys()))
    assert not missing, f'Required GGUF tensors missing/skipped in {size}: {missing[:10]}'
    return stats_by_qtype


def test_b_gguf_weight_accuracy(
    pth_dir: Path | None = None,
    out_dir: Path | None = None,
    sizes: list[str] | str | None = None,
) -> None:
    print('\n' + '=' * 72)
    print('TEST B: GGUF Weight-Level Reconstruction Accuracy (Actual Exported Files)')
    print('=' * 72)

    pth_root = pth_dir if pth_dir is not None else PTH_DIR
    out_root = out_dir if out_dir is not None else OUT_DIR
    if sizes is None:
        selected_sizes = list(VALID_SIZES)
    elif isinstance(sizes, str):
        selected_sizes = _parse_sizes(sizes)
    else:
        selected_sizes = _parse_sizes(','.join(sizes))

    # B1. GPU Q8_0 vs official gguf.quants.quantize Q8_0 on the first selected model's checkpoint
    b1_size = selected_sizes[0]
    b1_pth_name, _, _ = MODEL_SPECS[b1_size]
    sd_b1 = torch.load(os.fspath(pth_root / b1_pth_name), map_location='cpu', mmap=True)
    w_sample = sd_b1['blocks.0.att.receptance.weight'].float()
    q8_gpu = gpu_quantize_q8_0(w_sample.cuda())
    q8_cpu = gguf.quants.quantize(w_sample.numpy(), gguf.GGMLQuantizationType.Q8_0)
    deq8_gpu = gguf.quants.dequantize(q8_gpu, gguf.GGMLQuantizationType.Q8_0)
    deq8_cpu = gguf.quants.dequantize(q8_cpu, gguf.GGMLQuantizationType.Q8_0)
    diff8, rmse8, sqnr8, cos8 = _metrics(deq8_cpu, deq8_gpu)
    print(f'[B1] GPU Q8_0 vs CPU gguf.quants.Q8_0 on {b1_size} blocks.0.att.receptance: max_diff={diff8:.2e}, SQNR={sqnr8:.2f}dB, cos={cos8:.6f}')
    assert cos8 > 0.99999 and sqnr8 > 35.0
    del sd_b1

    # B2. Verify actual exported GGUFs across selected model sizes
    checked_sizes: list[str] = []
    for size in selected_sizes:
        pth_name, gguf_name, check_all = MODEL_SPECS[size]
        sd = torch.load(os.fspath(pth_root / pth_name), map_location='cpu', mmap=True)
        n_layer = max(int(k.split('.')[1]) for k in sd if k.startswith('blocks.')) + 1
        sample_layers = set(range(n_layer)) if check_all else {0, 1, n_layer // 2, n_layer - 1}
        gguf_file = out_root / size / 'llamacpp' / gguf_name
        assert gguf_file.is_file(), f'Missing exported GGUF: {gguf_file}'
        reader = gguf.GGUFReader(str(gguf_file))

        stats_by_qtype = _verify_gguf_reader(size, gguf_name, reader, sd, sample_layers)
        checked_sizes.append(size)

        summary = []
        for qt, vals in sorted(stats_by_qtype.items()):
            sqnrs = [v[0] for v in vals]
            coss = [v[1] for v in vals]
            summary.append(
                f'{qt}(n={len(vals)}): mean_SQNR={np.mean(sqnrs):.2f}dB min_SQNR={np.min(sqnrs):.2f}dB min_cos={np.min(coss):.5f}'
            )
        mode_tag = 'all layers' if check_all else f'layers {sorted(sample_layers)}'
        print(f'  [{size:<4} {gguf_name} ({mode_tag})] ' + ' | '.join(summary))

    assert checked_sizes == selected_sizes and len(checked_sizes) > 0, (
        f'Expected to check GGUFs for {selected_sizes}, checked {checked_sizes}'
    )

    if '13.3b' in selected_sizes:
        # Also verify 13.3B chunk1of16 literal package embedding compression
        pkgs_13 = sorted(glob.glob(str(out_root / '13.3b' / 'coreml' / '*' / '*_chunk1of16.mlpackage')))
        assert len(pkgs_13) == 1, f'Expected 13.3b chunk1of16 package, found: {pkgs_13}'
        spec13 = ct.models.MLModel(pkgs_13[0], skip_model_load=True).get_spec()
        ops13 = [op.type for fn in spec13.mlProgram.functions.values() for blk in fn.block_specializations.values() for op in blk.operations]
        print(f'  [13.3B chunk1of16 MIL] gather={ops13.count("gather")}, constexpr_blockwise_shift_scale={ops13.count("constexpr_blockwise_shift_scale")}')
        assert ops13.count('gather') >= 2 and ops13.count('constexpr_blockwise_shift_scale') >= 100


def _reconstruct_15b_state_dict_from_gguf(gguf_path: Path) -> dict[str, torch.Tensor]:
    reader = gguf.GGUFReader(str(gguf_path))
    sd: dict[str, torch.Tensor] = {}
    lerp_names = ['x_r', 'x_w', 'x_k', 'x_v', 'x_a', 'x_g']
    for tensor in reader.tensors:
        deq = torch.from_numpy(np.array(gguf.quants.dequantize(tensor.data, tensor.tensor_type), dtype=np.float32))
        if tensor.name.startswith('blk.') and tensor.name.endswith('.time_mix_lerp_fused.weight'):
            bid = int(tensor.name.split('.')[1])
            # GGUF shape reversed from (6, 1, 1, C) -> deq shape (6, 1, 1, C) or (C, 1, 1, 6)? Check shape!
            if deq.shape[0] == 6:
                flat = deq.reshape(6, -1)
            else:
                flat = deq.reshape(-1, 6).t()
            for idx, ln in enumerate(lerp_names):
                sd[f'blocks.{bid}.att.{ln}'] = flat[idx].reshape(1, 1, -1).contiguous()
            continue
        pth_key, is_lora_t = _map_gguf_name_to_pth(tensor.name)
        if pth_key is None:
            continue
        if is_lora_t:
            deq = deq.t().contiguous()
        if pth_key.endswith('.r_k'):
            deq = deq.reshape(32, 64)
        elif pth_key.endswith(('.w0', '.a0', '.v0', '.k_k', '.k_a', '.x_k')):
            deq = deq.reshape(1, 1, -1)
        sd[pth_key] = deq
    return sd


def _quantize_15b_coreml_model_inplace(model: RWKV_RNN) -> None:
    """Apply direct-int4-lut6-mix quantization directly to built RWKV_RNN modules."""
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and any(name.endswith(f'.{s}') for s in DIRECT_INT4_MODULE_SUFFIXES):
            w = mod.weight.data.float().cuda()
            q, s = _gpu_quantize_int_per_channel(w, 4)
            mod.weight.data.copy_(
                _reconstruct_weight_cpu(QuantizedResult('int', 'cuda:0', 4, tuple(w.shape), q_i8=q, scale_f32=s)).to(mod.weight.device)
            )
        elif isinstance(mod, (nn.Linear, nn.Embedding)):
            w = mod.weight.data.float().cuda()
            idx, lut = _gpu_batched_kmeans_1d(w, n_bits=6, group_size=16, num_iters=100, group_batch=256)
            mod.weight.data.copy_(
                _reconstruct_weight_cpu(
                    QuantizedResult('lut', 'cuda:0', 6, tuple(w.shape), indices_u8=idx, lut_f32=lut, group_size=16)
                ).to(mod.weight.device)
            )


def _build_rwkv_rnn_from_sd(sd: dict[str, torch.Tensor], device: str = 'cuda:0') -> RWKV_RNN:
    import types
    model_args = types.SimpleNamespace(
        USE_CUDA=True,
        fp16=False,
        USE_EMBEDDING=True,
        SKIP_LMHEAD=False,
        MODEL_NAME='in_memory',
    )
    orig_load = torch.load
    torch.load = lambda *a, **kw: sd  # type: ignore[assignment]
    try:
        m = RWKV_RNN(model_args)
    finally:
        torch.load = orig_load
    m.to(device).eval()
    return m


def _eval_lambada50(
    model: RWKV_RNN, tokenizer: RWKV_TOKENIZER, samples: list[tuple[str, str]]
) -> tuple[int, float, float, int, list[torch.Tensor]]:
    correct_cnt = 0
    total_target_tokens = 0
    logprob_sum = 0.0
    first_logits: list[torch.Tensor] = []
    n_layer = model.args.n_layer
    n_head = model.args.n_head
    head_size = model.args.head_size
    n_embd = model.args.n_embd
    device = next(model.parameters()).device

    with torch.no_grad():
        for prompt, target in samples:
            src_ids = [0] + tokenizer.encode(prompt)
            tgt_ids = tokenizer.encode(target)
            total_target_tokens += len(tgt_ids)
            states = []
            for _ in range(n_layer):
                states.append(torch.zeros(1, 1, n_embd, device=device, dtype=torch.float32))
                states.append(torch.zeros(1, n_head, head_size, head_size, device=device, dtype=torch.float32))
                states.append(torch.zeros(1, 1, n_embd, device=device, dtype=torch.float32))

            inp = torch.tensor([src_ids], dtype=torch.long, device=device)
            logits, states = model(inp, states)
            # RWKV_RNN prefill slices last token on last layer -> shape (1, vocab) or (1, 1, vocab)
            cur_logits = logits.reshape(-1).float()
            assert torch.all(torch.isfinite(cur_logits)), 'Non-finite logits returned during LAMBADA evaluation'
            first_logits.append(cur_logits.cpu())

            all_ok = True
            sample_lp = 0.0
            for ti, tid in enumerate(tgt_ids):
                log_probs = F.log_softmax(cur_logits, dim=-1)
                sample_lp += float(log_probs[tid].item())
                pred_id = int(torch.argmax(cur_logits).item())
                if pred_id != tid:
                    all_ok = False
                if ti + 1 < len(tgt_ids):
                    nxt = torch.tensor([[tid]], dtype=torch.long, device=device)
                    logits, states = model(nxt, states)
                    cur_logits = logits.reshape(-1).float()

            if all_ok:
                correct_cnt += 1
            logprob_sum += sample_lp

    ppl_word = math.exp(-logprob_sum / len(samples))
    ppl_token = math.exp(-logprob_sum / max(total_target_tokens, 1))
    return correct_cnt, ppl_word, ppl_token, total_target_tokens, first_logits


def test_c_e2e_lambada50(
    sd_15b: dict[str, torch.Tensor],
    out_dir: Path | None = None,
    vocab_path: Path | None = None,
    lambada_path: Path | None = None,
    skip_coreml: bool = False,
) -> None:
    print('\n' + '=' * 72)
    print('TEST C: End-to-End RWKV7-1.5B LAMBADA50 & Logits Parity on cuda:0')
    print('=' * 72)

    out_root = out_dir if out_dir is not None else OUT_DIR
    v_path = vocab_path if vocab_path is not None else VOCAB_PATH
    l_path = lambada_path if lambada_path is not None else LAMBADA_PATH

    raw_text = l_path.read_text(encoding='utf-8')
    passages = [p for p in raw_text.split('|') if p.strip()]
    samples = []
    for p in passages:
        idx = p.rfind(' ')
        assert idx != -1
        samples.append((p[:idx], p[idx:]))
    tokenizer = RWKV_TOKENIZER(str(v_path))

    # 1. Baseline BF16->FP32
    sd_base = {k: v.float().clone() for k, v in sd_15b.items()}
    m_base = _build_rwkv_rnn_from_sd(sd_base)
    acc_b, ppl_w_b, ppl_t_b, n_tok, logits_b = _eval_lambada50(m_base, tokenizer, samples)
    del m_base, sd_base
    torch.cuda.empty_cache()
    print(f'Loaded {len(samples)} LAMBADA passages ({n_tok} target tokens) from {l_path.name}')
    print(
        f'  [Baseline FP32/BF16]          Acc={acc_b}/{len(samples)} ({100*acc_b/len(samples):.1f}%), '
        f'PPL(word,N={len(samples)})={ppl_w_b:.4f}, PPL(tok,N={n_tok})={ppl_t_b:.4f}'
    )
    assert acc_b >= 20 and ppl_w_b < 15.0

    # 2. Exported GGUF Q6_K
    gguf_path = out_root / '1.5b' / 'llamacpp' / 'rwkv7-g1m-1.5b-20261130-ctx65536-Q6_K.gguf'
    sd_gguf = _reconstruct_15b_state_dict_from_gguf(gguf_path)
    m_gguf = _build_rwkv_rnn_from_sd(sd_gguf)
    acc_g, ppl_w_g, ppl_t_g, _, logits_g = _eval_lambada50(m_gguf, tokenizer, samples)
    del m_gguf, sd_gguf
    torch.cuda.empty_cache()

    cos_g = [float(F.cosine_similarity(lb.unsqueeze(0), lg.unsqueeze(0)).item()) for lb, lg in zip(logits_b, logits_g)]
    top1_g = sum(int(torch.argmax(lb).item()) == int(torch.argmax(lg).item()) for lb, lg in zip(logits_b, logits_g))
    print(
        f'  [Exported GGUF Q6_K]          Acc={acc_g}/{len(samples)} ({100*acc_g/len(samples):.1f}%), '
        f'PPL(word,N={len(samples)})={ppl_w_g:.4f} (Δ={ppl_w_g - ppl_w_b:+.4f}), PPL(tok,N={n_tok})={ppl_t_g:.4f}, '
        f'logits_cos={np.mean(cos_g):.6f}, top1_agree={top1_g}/{len(samples)}'
    )
    assert abs(acc_g - acc_b) <= 2 and ppl_w_g <= ppl_w_b * 1.15 and float(np.mean(cos_g)) >= 0.999

    if not skip_coreml:
        # 3. CoreML direct-int4-lut6-mix (GPU-quantized)
        m_cml = _build_rwkv_rnn_from_sd({k: v.float().clone() for k, v in sd_15b.items()})
        _quantize_15b_coreml_model_inplace(m_cml)
        acc_c, ppl_w_c, ppl_t_c, _, logits_c = _eval_lambada50(m_cml, tokenizer, samples)
        del m_cml
        torch.cuda.empty_cache()

        cos_c = [float(F.cosine_similarity(lb.unsqueeze(0), lc.unsqueeze(0)).item()) for lb, lc in zip(logits_b, logits_c)]
        top1_c = sum(int(torch.argmax(lb).item()) == int(torch.argmax(lc).item()) for lb, lc in zip(logits_b, logits_c))
        print(
            f'  [CoreML direct-int4-lut6-mix] Acc={acc_c}/{len(samples)} ({100*acc_c/len(samples):.1f}%), '
            f'PPL(word,N={len(samples)})={ppl_w_c:.4f} (Δ={ppl_w_c - ppl_w_b:+.4f}), PPL(tok,N={n_tok})={ppl_t_c:.4f}, '
            f'logits_cos={np.mean(cos_c):.6f}, top1_agree={top1_c}/{len(samples)}'
        )
        assert float(np.mean(cos_c)) >= 0.95 and ppl_w_c < 30.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='GPU-vs-CPU quantization accuracy verification suite')
    parser.add_argument('--pth-dir', type=Path, default=PTH_DIR, help='Directory containing source .pth checkpoints')
    parser.add_argument('--out-dir', type=Path, default=OUT_DIR, help='Directory containing exported model artifacts')
    parser.add_argument('--vocab', type=Path, default=VOCAB_PATH, help='Path to RWKV vocab txt file')
    parser.add_argument('--lambada', type=Path, default=LAMBADA_PATH, help='Path to LAMBADA50 passage file')
    parser.add_argument('--sizes', type=str, default='1.5b,2.9b,7.2b,13.3b', help='Comma-separated sizes for GGUF verification')
    parser.add_argument('--skip-coreml-test', action='store_true', help='Skip Test A (CoreML GPU vs CPU) and Test C CoreML pass')
    parser.add_argument('--skip-lambada', action='store_true', help='Skip Test C end-to-end LAMBADA50 evaluation')
    return parser.parse_args()


def _verify_metrics_edge_cases() -> None:
    nonzero = np.array([1.0, -2.0, 3.0], dtype=np.float32)
    zeros = np.zeros(3, dtype=np.float32)
    _, _, sqnr_z, cos_z = _metrics(nonzero, zeros)
    assert cos_z == 0.0 and sqnr_z == 0.0, f'Expected (0.0, 0.0) for zeroed reconstruction, got ({sqnr_z}, {cos_z})'
    _, _, sqnr_zz, cos_zz = _metrics(zeros, zeros)
    assert cos_zz == 1.0 and math.isinf(sqnr_zz), f'Expected (inf, 1.0) for both-zero, got ({sqnr_zz}, {cos_zz})'

    # Large tensor regression (16M elements): FP64 chunked accumulation avoids FP32 dot drift > 1.0.
    rng = np.random.default_rng(7)
    r_big = (rng.standard_normal(16_777_216) * 0.02).astype(np.float32)
    a_big = (r_big + rng.standard_normal(16_777_216) * 3e-4).astype(np.float32)
    _, _, _, cos_big = _metrics(r_big, a_big)
    assert 0.999 <= cos_big <= 1.0, f'Large-tensor cosine out of range: {cos_big}'


def main() -> None:
    global PTH_DIR, OUT_DIR, VOCAB_PATH, LAMBADA_PATH
    args = parse_args()
    PTH_DIR = args.pth_dir.expanduser().resolve()
    OUT_DIR = args.out_dir.expanduser().resolve()
    VOCAB_PATH = args.vocab.expanduser().resolve()
    LAMBADA_PATH = args.lambada.expanduser().resolve()
    try:
        sizes = _parse_sizes(args.sizes)
    except ValueError as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        sys.exit(2)

    _verify_metrics_edge_cases()

    sd_15b = None
    if not args.skip_coreml_test or not args.skip_lambada:
        sd_15b = torch.load(os.fspath(PTH_DIR / 'rwkv7-g1m-1.5b-20261130-ctx65536.pth'), map_location='cpu', mmap=True)
    if not args.skip_coreml_test:
        assert sd_15b is not None
        test_a_coreml_gpu_vs_cpu(sd_15b)
    test_b_gguf_weight_accuracy(pth_dir=PTH_DIR, out_dir=OUT_DIR, sizes=sizes)
    if not args.skip_lambada:
        assert sd_15b is not None
        test_c_e2e_lambada50(
            sd_15b,
            out_dir=OUT_DIR,
            vocab_path=VOCAB_PATH,
            lambada_path=LAMBADA_PATH,
            skip_coreml=args.skip_coreml_test,
        )
    print('\nALL ACCURACY CHECKS COMPLETED!')


if __name__ == '__main__':
    main()

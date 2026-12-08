#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
8x MI250 (ROCm) GPU-parallel CoreML quantization & low-host-RAM chunked exporter.

Stage 0: Memory-map .pth without expanding full model to FP32 in host RAM.
Stage 1: Distribute Linear/Embedding weights across available GPUs (HBM) to run
         batched 1D K-means (LUT4/LUT6/LUT8) and INT4/INT8/OmniQuant quantization
         in parallel, keeping compressed weights + metadata resident in GPU HBM.
Stage 2: Construct and export one chunk at a time on CPU (keeping peak host RAM
         well below 62 GB), injecting pre-computed _COREML_ compression metadata
         and saving combined decode+prefill .mlpackage files ready for Mac
         `compile.sh`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import math
import os
import shutil
import sys
import time
import types
from dataclasses import dataclass
from pathlib import Path

import coremltools as ct
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from rwkv_src.rwkv_modeling import (  # noqa: E402
    RWKV_Block,
    RWKV_RNN,
    RWKV_RNN_Stateful,
    _compute_chunk_boundaries,
    check_rwkv_info,
)

OMNIQUANT_BITWIDTH = 4
OMNIQUANT_QMIN = -(1 << (OMNIQUANT_BITWIDTH - 1))
OMNIQUANT_QMAX = (1 << (OMNIQUANT_BITWIDTH - 1)) - 1
OMNIQUANT_MODULE_MAP = {
    'attn.r_proj.weight_quantizer': 'att.receptance',
    'attn.k_proj.weight_quantizer': 'att.key',
    'attn.v_proj.weight_quantizer': 'att.value',
    'attn.o_proj.weight_quantizer': 'att.output',
    'ffn.key.weight_quantizer': 'ffn.key',
    'ffn.value.weight_quantizer': 'ffn.value',
}
DIRECT_INT4_MODULE_SUFFIXES = (
    'att.receptance',
    'att.key',
    'att.value',
    'ffn.key',
    'ffn.value',
)
LUT4_MIXED_INT4_SUFFIXES = (
    'att.key',
    'att.value',
    'ffn.key',
)
PREFILL_SEQ_LENGTH = 16


def _get_mem_mb() -> tuple[float, float]:
    rss = hwm = 0.0
    try:
        with open('/proc/self/status', 'r', encoding='utf-8') as f:
            for line in f:
                if line.startswith('VmRSS:'):
                    rss = int(line.split()[1]) / 1024.0
                elif line.startswith('VmHWM:'):
                    hwm = int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return rss, hwm


@dataclass
class ModuleQuantJob:
    module_name: str
    pth_key: str
    transpose: bool
    mode: str  # 'lut', 'int_channel', 'int_block', 'omniquant'
    n_bits: int
    group_size: int = 16
    block_size: int = 128
    fuse_ln0: bool = False
    omni_up_key: str | None = None
    omni_low_key: str | None = None
    layer_idx: int | None = None


@dataclass
class QuantizedResult:
    mode: str  # 'lut' or 'int'
    device: str
    n_bits: int
    shape: tuple[int, int]
    # For 'lut':
    indices_u8: torch.Tensor | None = None
    lut_f32: torch.Tensor | None = None
    group_size: int = 16
    # For 'int':
    q_i8: torch.Tensor | None = None
    scale_f32: torch.Tensor | None = None
    block_size: int | None = None


def _prefix_sum_lloyd_1d(
    x_sorted: torch.Tensor,
    ps1: torch.Tensor,
    ps2: torch.Tensor,
    centroids: torch.Tensor,
    iters: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, m_len = x_sorted.shape
    device = x_sorted.device
    z0 = torch.zeros((bsz, 1), dtype=torch.long, device=device)
    zm = torch.full((bsz, 1), m_len, dtype=torch.long, device=device)
    c = centroids
    for _ in range(iters):
        c, _ = torch.sort(c, dim=1)
        mid = 0.5 * (c[:, :-1] + c[:, 1:])
        b = torch.searchsorted(x_sorted, mid)
        lo = torch.cat([z0, b], dim=1)
        hi = torch.cat([b, zm], dim=1)
        cnt = hi - lo
        s1 = torch.gather(ps1, 1, hi) - torch.gather(ps1, 1, lo)
        new_c = torch.where(cnt > 0, (s1 / cnt.clamp(min=1)).float(), c)
        if torch.max(torch.abs(new_c - c)).item() < 1e-7:
            c = new_c
            break
        c = new_c

    c, _ = torch.sort(c, dim=1)
    mid = 0.5 * (c[:, :-1] + c[:, 1:])
    b = torch.searchsorted(x_sorted, mid)
    lo = torch.cat([z0, b], dim=1)
    hi = torch.cat([b, zm], dim=1)
    cnt = hi - lo
    s1 = torch.gather(ps1, 1, hi) - torch.gather(ps1, 1, lo)
    s2 = torch.gather(ps2, 1, hi) - torch.gather(ps2, 1, lo)
    sse = (s2 - 2.0 * c.double() * s1 + (c.double() ** 2) * cnt.double()).sum(dim=1)
    return c, sse


def _gpu_batched_kmeans_1d(
    weight_f32: torch.Tensor,
    n_bits: int,
    group_size: int,
    num_iters: int = 100,
    group_batch: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run per-grouped-channel 1D K-means on GPU via sorted prefix-sum max-SSE
    splitting + uniform dual-start + O(BK log M) searchsorted Lloyd refinement."""
    out_ch, in_ch = weight_f32.shape
    if group_size <= 0 or out_ch % group_size != 0:
        raise ValueError(
            f'out_features={out_ch} must be divisible by group_size={group_size}'
        )
    num_groups = out_ch // group_size
    n_clusters = 1 << n_bits
    elements_per_group = group_size * in_ch
    flat = weight_f32.reshape(num_groups, elements_per_group)
    device = flat.device

    indices_all = torch.empty((num_groups, elements_per_group), dtype=torch.uint8, device=device)
    lut_all = torch.empty((num_groups, n_clusters), dtype=torch.float32, device=device)
    lloyd_iters = max(num_iters, 100)

    for g0 in range(0, num_groups, group_batch):
        g1 = min(num_groups, g0 + group_batch)
        x = flat[g0:g1].contiguous()  # (B, M)
        bsz, m_len = x.shape

        x_sorted, _ = torch.sort(x, dim=1)
        if m_len <= n_clusters:
            # Fewer weights than clusters: snap directly to sorted values (pad remainder).
            padded = torch.zeros((bsz, n_clusters), dtype=torch.float32, device=device)
            padded[:, :m_len] = x_sorted
            if m_len < n_clusters:
                padded[:, m_len:] = x_sorted[:, -1:]
            dists = torch.abs(x.unsqueeze(-1) - padded.unsqueeze(1))
            indices_all[g0:g1] = torch.argmin(dists, dim=-1).to(torch.uint8)
            lut_all[g0:g1] = padded
            continue

        xd = x_sorted.double()
        z0_f = torch.zeros((bsz, 1), dtype=torch.float64, device=device)
        ps1 = torch.cat([z0_f, torch.cumsum(xd, dim=1)], dim=1)
        ps2 = torch.cat([z0_f, torch.cumsum(xd * xd, dim=1)], dim=1)
        z0 = torch.zeros((bsz, 1), dtype=torch.long, device=device)
        zm = torch.full((bsz, 1), m_len, dtype=torch.long, device=device)
        b_arange = torch.arange(bsz, device=device)

        # Candidate 1: Greedy max-SSE binary splitting from 1 -> K centroids.
        c = (ps1[:, -1:] / m_len).float()
        while c.shape[1] < n_clusters:
            k_cur = c.shape[1]
            c, _ = torch.sort(c, dim=1)
            if k_cur > 1:
                mid = 0.5 * (c[:, :-1] + c[:, 1:])
                b = torch.searchsorted(x_sorted, mid)
                lo = torch.cat([z0, b], dim=1)
                hi = torch.cat([b, zm], dim=1)
            else:
                lo, hi = z0, zm
            cnt = hi - lo
            s1 = torch.gather(ps1, 1, hi) - torch.gather(ps1, 1, lo)
            s2 = torch.gather(ps2, 1, hi) - torch.gather(ps2, 1, lo)
            mean = (s1 / cnt.clamp(min=1)).float()
            sse = (s2 - s1 * s1 / cnt.clamp(min=1)).clamp(min=0.0)
            sse = torch.where(cnt > 1, sse, torch.full_like(sse, -1.0))
            worst = torch.argmax(sse, dim=1)

            w_lo = lo[b_arange, worst].unsqueeze(1)
            w_hi = hi[b_arange, worst].unsqueeze(1)
            w_mean = mean[b_arange, worst].unsqueeze(1)
            w_mid = torch.searchsorted(x_sorted, w_mean)
            w_mid = torch.clamp(w_mid, min=w_lo + 1)
            w_mid = torch.minimum(w_mid, torch.maximum(w_lo + 1, w_hi - 1))

            c_left = ((torch.gather(ps1, 1, w_mid) - torch.gather(ps1, 1, w_lo)) / (w_mid - w_lo).clamp(min=1)).float()
            c_right = ((torch.gather(ps1, 1, w_hi) - torch.gather(ps1, 1, w_mid)) / (w_hi - w_mid).clamp(min=1)).float()
            c[b_arange, worst] = c_left.squeeze(1)
            c = torch.cat([c, c_right], dim=1)
            if c.shape[1] in (4, 8, 16, 32, 48, n_clusters):
                c, _ = _prefix_sum_lloyd_1d(x_sorted, ps1, ps2, c, iters=15)

        c1, sse1 = _prefix_sum_lloyd_1d(x_sorted, ps1, ps2, c, iters=lloyd_iters)

        # Candidate 2: Uniform min-max linspace initialization + Lloyd.
        xmin = x_sorted[:, :1]
        xmax = x_sorted[:, -1:]
        t = torch.linspace(0.0, 1.0, n_clusters, device=device).unsqueeze(0)
        c_uni = xmin + t * (xmax - xmin)
        c2, sse2 = _prefix_sum_lloyd_1d(x_sorted, ps1, ps2, c_uni, iters=lloyd_iters)

        best_c = torch.where((sse1 <= sse2).unsqueeze(1), c1, c2)
        best_c, _ = torch.sort(best_c, dim=1)

        mid = 0.5 * (best_c[:, :-1] + best_c[:, 1:])
        indices_all[g0:g1] = torch.searchsorted(mid, x).to(torch.uint8)
        lut_all[g0:g1] = best_c

    lut_f32 = lut_all.reshape(num_groups, 1, n_clusters, 1).contiguous()
    return indices_all.reshape(out_ch, in_ch), lut_f32


def _gpu_quantize_int_per_channel(weight_f32: torch.Tensor, n_bits: int) -> tuple[torch.Tensor, torch.Tensor]:
    qmin = -(1 << (n_bits - 1))
    qmax = (1 << (n_bits - 1)) - 1
    xmax = torch.amax(weight_f32, dim=1, keepdim=True)
    xmin = torch.amin(weight_f32, dim=1, keepdim=True)
    abs_bound = torch.maximum(xmax.abs(), xmin.abs())
    scale = (2.0 * abs_bound) / float(qmax - qmin)
    scale = torch.clamp(scale, min=torch.finfo(torch.float32).eps)
    q = torch.round(weight_f32 / scale).clamp(qmin, qmax).to(torch.int8)
    return q, scale


def _gpu_quantize_int_per_block(
    weight_f32: torch.Tensor, n_bits: int, block_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    out_ch, in_ch = weight_f32.shape
    if in_ch % block_size != 0:
        return _gpu_quantize_int_per_channel(weight_f32, n_bits)
    qmin = -(1 << (n_bits - 1))
    qmax = (1 << (n_bits - 1)) - 1
    n_blocks = in_ch // block_size
    w_blk = weight_f32.reshape(out_ch, n_blocks, block_size)
    xmax = torch.amax(w_blk, dim=2, keepdim=True)
    xmin = torch.amin(w_blk, dim=2, keepdim=True)
    abs_bound = torch.maximum(xmax.abs(), xmin.abs())
    scale = (2.0 * abs_bound) / float(qmax - qmin)
    scale = torch.clamp(scale, min=torch.finfo(torch.float32).eps)
    q = torch.round(w_blk / scale).clamp(qmin, qmax).to(torch.int8).reshape(out_ch, in_ch)
    return q, scale.squeeze(-1).contiguous()


def _gpu_quantize_omniquant(
    weight_f32: torch.Tensor,
    upbound_factor: torch.Tensor,
    lowbound_factor: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    out_ch = weight_f32.shape[0]
    up = upbound_factor.to(weight_f32.device, dtype=torch.float32).reshape(out_ch, 1)
    low = lowbound_factor.to(weight_f32.device, dtype=torch.float32).reshape(out_ch, 1)
    xmax = torch.sigmoid(up) * torch.amax(weight_f32, dim=1, keepdim=True)
    xmin = torch.sigmoid(low) * torch.amin(weight_f32, dim=1, keepdim=True)
    abs_bound = torch.maximum(xmax.abs(), xmin.abs())
    scale = (2.0 * abs_bound) / float(OMNIQUANT_QMAX - OMNIQUANT_QMIN)
    scale = torch.clamp(scale, min=torch.finfo(torch.float32).eps)
    q = torch.round(weight_f32 / scale).clamp(OMNIQUANT_QMIN, OMNIQUANT_QMAX).to(torch.int8)
    return q, scale


def _reconstruct_weight_cpu(res: QuantizedResult) -> torch.Tensor:
    out_ch, in_ch = res.shape
    if res.mode == 'lut':
        assert res.indices_u8 is not None and res.lut_f32 is not None
        num_groups = out_ch // res.group_size
        idx = res.indices_u8.reshape(num_groups, res.group_size * in_ch).long()
        lut = res.lut_f32.reshape(num_groups, -1)
        w = torch.gather(lut, 1, idx).reshape(out_ch, in_ch)
        return w.cpu().float().contiguous()
    assert res.q_i8 is not None and res.scale_f32 is not None
    if res.block_size is not None and in_ch % res.block_size == 0 and res.scale_f32.shape[1] > 1:
        n_blocks = in_ch // res.block_size
        w = res.q_i8.reshape(out_ch, n_blocks, res.block_size).float() * res.scale_f32.unsqueeze(-1)
        return w.reshape(out_ch, in_ch).cpu().float().contiguous()
    w = res.q_i8.float() * res.scale_f32
    return w.cpu().float().contiguous()


def _set_or_replace_buffer(module: nn.Module, name: str, value: torch.Tensor) -> None:
    value = value.detach().clone()
    if name in module._buffers:
        module._buffers[name] = value
    else:
        module.register_buffer(name, value)


def _attach_coreml_metadata(module: nn.Module, res: QuantizedResult) -> None:
    if res.mode == 'lut':
        assert res.lut_f32 is not None
        _set_or_replace_buffer(module, '_COREML_/weight/compression_type', torch.tensor([2], dtype=torch.int64))
        _set_or_replace_buffer(module, '_COREML_/weight/lut', res.lut_f32.detach().cpu().float())
    else:
        assert res.scale_f32 is not None
        _set_or_replace_buffer(module, '_COREML_/weight/compression_type', torch.tensor([3], dtype=torch.int64))
        _set_or_replace_buffer(module, '_COREML_/weight/quantization_n_bits', torch.tensor(res.n_bits, dtype=torch.int64))
        _set_or_replace_buffer(module, '_COREML_/weight/quantization_scale', res.scale_f32.detach().cpu().float())


def _build_quant_jobs(
    n_layer: int,
    parser_args: argparse.Namespace,
    omniquant_params: dict | None,
    active_omni_map: dict[str, str],
) -> list[ModuleQuantJob]:
    def pick_spec(module_name: str) -> tuple[str, int, int, int]:
        # Returns (mode, n_bits, group_size, block_size)
        if omniquant_params is not None:
            if parser_args.omniquant_fallback == 'int8':
                return ('int_channel', 8, 1, 1)
            return ('lut', 6, 16, 1)
        if parser_args.direct_int4_lut6_mix:
            if any(module_name.endswith(f'.{s}') for s in DIRECT_INT4_MODULE_SUFFIXES):
                return ('int_channel', 4, 1, 1)
            return ('lut', 6, 16, 1)
        if parser_args.lut4_mixed:
            if any(module_name.endswith(f'.{s}') for s in LUT4_MIXED_INT4_SUFFIXES):
                return ('lut', 4, 8, 1)
            return ('lut', 6, 32, 1)
        if parser_args.int4:
            return ('int_block', 4, 1, 128)
        if parser_args.int8:
            return ('int_channel', 8, 1, 1)
        if parser_args.lut8:
            return ('lut', 8, 128, 1)
        if parser_args.lut6:
            return ('lut', 6, 16, 1)
        if parser_args.lut4:
            return ('lut', 4, 32, 1)
        return ('none', 16, 1, 1)

    jobs: list[ModuleQuantJob] = []

    def add_job(module_name: str, pth_key: str, transpose: bool = False, fuse_ln0: bool = False, layer_idx: int | None = None):
        if omniquant_params is not None and layer_idx is not None:
            layer_p = omniquant_params.get(layer_idx, omniquant_params.get(str(layer_idx)))
            if isinstance(layer_p, dict):
                for omni_prefix, suffix in active_omni_map.items():
                    if module_name == f'blocks.{layer_idx}.{suffix}':
                        up_k = f'{omni_prefix}.upbound_factor'
                        low_k = f'{omni_prefix}.lowbound_factor'
                        if up_k in layer_p and low_k in layer_p:
                            jobs.append(ModuleQuantJob(
                                module_name=module_name,
                                pth_key=pth_key,
                                transpose=transpose,
                                mode='omniquant',
                                n_bits=4,
                                omni_up_key=up_k,
                                omni_low_key=low_k,
                                layer_idx=layer_idx,
                            ))
                            return
        mode, n_bits, group_size, block_size = pick_spec(module_name)
        if mode == 'none':
            return
        jobs.append(ModuleQuantJob(
            module_name=module_name,
            pth_key=pth_key,
            transpose=transpose,
            mode=mode,
            n_bits=n_bits,
            group_size=group_size,
            block_size=block_size,
            fuse_ln0=fuse_ln0,
            layer_idx=layer_idx,
        ))

    add_job('embedding', 'emb.weight', transpose=False, fuse_ln0=True)
    for i in range(n_layer):
        p = f'blocks.{i}.'
        add_job(f'{p}att.receptance', f'{p}att.receptance.weight', layer_idx=i)
        add_job(f'{p}att.key', f'{p}att.key.weight', layer_idx=i)
        add_job(f'{p}att.value', f'{p}att.value.weight', layer_idx=i)
        add_job(f'{p}att.output', f'{p}att.output.weight', layer_idx=i)
        add_job(f'{p}att.matmul_time_decay_w1', f'{p}att.w1', transpose=True, layer_idx=i)
        add_job(f'{p}att.matmul_time_decay_w2', f'{p}att.w2', transpose=True, layer_idx=i)
        add_job(f'{p}att.matmul_a1', f'{p}att.a1', transpose=True, layer_idx=i)
        add_job(f'{p}att.matmul_a2', f'{p}att.a2', transpose=True, layer_idx=i)
        if i != 0:
            add_job(f'{p}att.matmul_v1', f'{p}att.v1', transpose=True, layer_idx=i)
            add_job(f'{p}att.matmul_v2', f'{p}att.v2', transpose=True, layer_idx=i)
        add_job(f'{p}att.matmul_g1', f'{p}att.g1', transpose=True, layer_idx=i)
        add_job(f'{p}att.matmul_g2', f'{p}att.g2', transpose=True, layer_idx=i)
        add_job(f'{p}ffn.key', f'{p}ffn.key.weight', layer_idx=i)
        add_job(f'{p}ffn.value', f'{p}ffn.value.weight', layer_idx=i)
    add_job('head', 'head.weight')
    return jobs


def _build_chunk_rnn_from_mmap(
    state_dict: dict,
    model_args: types.SimpleNamespace,
    chunks: int,
    chunk_idx: int,
    quant_results: dict[str, QuantizedResult],
) -> RWKV_RNN:
    """Build only one chunk of RWKV_RNN using mmap state_dict + GPU-quantized weights."""
    obj = RWKV_RNN.__new__(RWKV_RNN)
    nn.Module.__init__(obj)
    obj.args = model_args
    obj.eval()

    boundaries = _compute_chunk_boundaries(model_args.n_layer, chunks)
    obj.layer_begin, obj.layer_end = boundaries[chunk_idx]
    obj.chunk_idx = chunk_idx
    obj.chunks = chunks
    obj.device = torch.device('cpu')
    obj.gpu = False

    if chunk_idx == 0:
        if 'embedding' in quant_results:
            emb_w = _reconstruct_weight_cpu(quant_results['embedding'])
        else:
            w_emb = state_dict['emb.weight'].float()
            ln0_w = state_dict['blocks.0.ln0.weight'].float().flatten()
            ln0_b = state_dict['blocks.0.ln0.bias'].float().flatten()
            emb_w = F.layer_norm(w_emb, w_emb.size()[-1:], weight=ln0_w, bias=ln0_b).detach()
        obj.embedding = nn.Embedding(emb_w.shape[0], emb_w.shape[1])
        obj.embedding.weight = nn.Parameter(emb_w)
        if 'embedding' in quant_results:
            _attach_coreml_metadata(obj.embedding, quant_results['embedding'])

    blocks = []
    for layer_id in range(obj.layer_begin, obj.layer_end):
        prefix_att = f'blocks.{layer_id}.att.'
        prefix_ffn = f'blocks.{layer_id}.ffn.'
        layer_w: dict[str, torch.Tensor] = {}

        # Load non-quantized params for this layer only.
        for k, v in state_dict.items():
            if k.startswith(f'blocks.{layer_id}.') and not k.endswith('.ln0.weight') and not k.endswith('.ln0.bias'):
                layer_w[k] = v.float()

        # Replace quantized weights with GPU-reconstructed tensors before building blocks.
        linear_map = {
            f'{prefix_att}receptance.weight': (f'{prefix_att}receptance', False),
            f'{prefix_att}key.weight': (f'{prefix_att}key', False),
            f'{prefix_att}value.weight': (f'{prefix_att}value', False),
            f'{prefix_att}output.weight': (f'{prefix_att}output', False),
            f'{prefix_att}w1': (f'{prefix_att}matmul_time_decay_w1', True),
            f'{prefix_att}w2': (f'{prefix_att}matmul_time_decay_w2', True),
            f'{prefix_att}a1': (f'{prefix_att}matmul_a1', True),
            f'{prefix_att}a2': (f'{prefix_att}matmul_a2', True),
            f'{prefix_att}g1': (f'{prefix_att}matmul_g1', True),
            f'{prefix_att}g2': (f'{prefix_att}matmul_g2', True),
            f'{prefix_ffn}key.weight': (f'{prefix_ffn}key', False),
            f'{prefix_ffn}value.weight': (f'{prefix_ffn}value', False),
        }
        if layer_id != 0:
            linear_map[f'{prefix_att}v1'] = (f'{prefix_att}matmul_v1', True)
            linear_map[f'{prefix_att}v2'] = (f'{prefix_att}matmul_v2', True)

        for pth_k, (mod_name, is_t) in linear_map.items():
            if mod_name in quant_results:
                w_rec = _reconstruct_weight_cpu(quant_results[mod_name])
                layer_w[pth_k] = w_rec.t().contiguous() if is_t else w_rec

        blk = RWKV_Block(
            layer_w,
            model_args.n_embd,
            model_args.head_size,
            model_args.n_ffn,
            layer_id=layer_id,
            layer_begin=obj.layer_begin,
            num_layers=model_args.n_layer,
            version=model_args.version,
            model_args=model_args,
        )
        for _, (mod_name, _) in linear_map.items():
            if mod_name in quant_results:
                submod = blk.get_submodule(mod_name.replace(f'blocks.{layer_id}.', '', 1))
                _attach_coreml_metadata(submod, quant_results[mod_name])
        blocks.append(blk)
        del layer_w

    obj.blocks = nn.ModuleList(blocks)

    if chunk_idx == chunks - 1 and not model_args.SKIP_LMHEAD:
        obj.ln_out = nn.LayerNorm(model_args.n_embd, eps=1e-5)
        obj.ln_out.weight = nn.Parameter(state_dict['ln_out.weight'].float())
        obj.ln_out.bias = nn.Parameter(state_dict['ln_out.bias'].float())
        obj.head = nn.Linear(model_args.n_embd, model_args.vocab_size, bias=False)
        if 'head' in quant_results:
            obj.head.weight = nn.Parameter(_reconstruct_weight_cpu(quant_results['head']))
            _attach_coreml_metadata(obj.head, quant_results['head'])
        else:
            obj.head.weight = nn.Parameter(state_dict['head.weight'].float())

    if quant_results:
        _set_or_replace_buffer(obj, '_COREML_/metadata_version', torch.tensor(1, dtype=torch.int64))
    return obj


class PackedStateMixin:
    def _unpack_state(self, state_tokenshift, state_wkv):
        states = []
        for i in range(self.layers_this_chunk):
            att_idx = 2 * i
            ffn_idx = att_idx + 1
            states.append(state_tokenshift[:, att_idx:att_idx + 1, :])
            states.append(state_wkv[i:i + 1, :, :, :])
            states.append(state_tokenshift[:, ffn_idx:ffn_idx + 1, :])
        return states

    def _pack_tokenshift(self, states):
        updates = []
        for i in range(self.layers_this_chunk):
            updates.append(states[3 * i].reshape(1, 1, self.model.args.n_embd))
            updates.append(states[3 * i + 2].reshape(1, 1, self.model.args.n_embd))
        return torch.cat(updates, dim=1)

    def _pack_wkv(self, states):
        updates = []
        for i in range(self.layers_this_chunk):
            updates.append(states[3 * i + 1])
        return torch.cat(updates, dim=0)


class TensorStateRWKV(PackedStateMixin, nn.Module):
    def __init__(self, model: RWKV_RNN):
        super().__init__()
        self.model = model
        self.layers_this_chunk = model.layer_end - model.layer_begin

    def forward(self, in0, state_tokenshift, state_wkv, v_first=None):
        state = self._unpack_state(state_tokenshift, state_wkv)
        outputs = self.model(in0, state, v_first)
        if len(outputs) == 3:
            x, state, v_first = outputs
            return x, self._pack_tokenshift(state), self._pack_wkv(state), v_first
        x, state = outputs
        return x, self._pack_tokenshift(state), self._pack_wkv(state)


class WKVStateRWKV(PackedStateMixin, nn.Module):
    def __init__(self, model: RWKV_RNN):
        super().__init__()
        self.model = model
        self.args = model.args
        self.layer_begin = model.layer_begin
        self.layer_end = model.layer_end
        self.layers_this_chunk = self.layer_end - self.layer_begin
        self.chunk_idx = model.chunk_idx
        self.chunks = model.chunks
        self.register_buffer(
            'state_wkv',
            torch.zeros(self.layers_this_chunk, self.args.n_head, self.args.head_size, self.args.head_size),
        )

    def forward(self, in0, state_tokenshift, v_first=None):
        state = self._unpack_state(state_tokenshift, self.state_wkv)
        outputs = self.model(in0, state, v_first)
        if len(outputs) == 3:
            x, state, v_first = outputs
            state_tokenshift_out = self._pack_tokenshift(state)
            state_wkv_out = self._pack_wkv(state)
            self.state_wkv[:] = state_wkv_out + torch.finfo(torch.float32).smallest_normal
            return x, state_tokenshift_out, v_first
        x, state = outputs
        state_tokenshift_out = self._pack_tokenshift(state)
        state_wkv_out = self._pack_wkv(state)
        self.state_wkv[:] = state_wkv_out + torch.finfo(torch.float32).smallest_normal
        return x, state_tokenshift_out


def _build_chunk_wrapper(
    state_dict: dict,
    model_args: types.SimpleNamespace,
    chunks: int,
    chunk_idx: int,
    state_mode: str,
    quant_results: dict[str, QuantizedResult],
) -> nn.Module:
    rnn = _build_chunk_rnn_from_mmap(state_dict, model_args, chunks, chunk_idx, quant_results)
    if state_mode == 'coreml':
        # Convert RWKV_RNN chunk into RWKV_RNN_Stateful without reloading pth.
        obj = RWKV_RNN_Stateful.__new__(RWKV_RNN_Stateful)
        nn.Module.__init__(obj)
        obj.args = rnn.args
        obj.eval()
        obj.layer_begin = rnn.layer_begin
        obj.layer_end = rnn.layer_end
        obj.layers_this_chunk = obj.layer_end - obj.layer_begin
        obj.chunk_idx = rnn.chunk_idx
        obj.chunks = rnn.chunks
        obj.device = rnn.device
        obj.gpu = False
        if chunk_idx == 0:
            obj.embedding = rnn.embedding
        obj.blocks = rnn.blocks
        if chunk_idx == chunks - 1 and not obj.args.SKIP_LMHEAD:
            obj.ln_out = rnn.ln_out
            obj.head = rnn.head
        obj.register_buffer('state_tokenshift', torch.zeros(1, 2 * obj.layers_this_chunk, obj.args.n_embd))
        obj.register_buffer(
            'state_wkv',
            torch.zeros(obj.layers_this_chunk, obj.args.n_head, obj.args.head_size, obj.args.head_size),
        )
        if quant_results:
            _set_or_replace_buffer(obj, '_COREML_/metadata_version', torch.tensor(1, dtype=torch.int64))
        return obj
    if state_mode == 'tensor':
        wrapper = TensorStateRWKV(rnn)
    else:
        wrapper = WKVStateRWKV(rnn)
    if quant_results:
        _set_or_replace_buffer(wrapper, '_COREML_/metadata_version', torch.tensor(1, dtype=torch.int64))
    return wrapper


def _build_output_names(parser_args: argparse.Namespace) -> tuple[str, list[str]]:
    base = os.path.basename(str(parser_args.model)).replace('.pth', '')

    def tag(prefix: str) -> str:
        name = f'{base}-{prefix}'
        if parser_args.omniquant_parameters is not None:
            name += f'-omni-int4{parser_args.omniquant_fallback}mix'
            if parser_args.att_output_fallback:
                name += f'-attout-{parser_args.omniquant_fallback}'
        elif parser_args.direct_int4_lut6_mix:
            name += '-direct-int4lut6mix-attout-lut6'
        elif parser_args.lut4_mixed:
            name += '-lut4-mixed'
        elif parser_args.int4:
            name += '-int4'
        elif parser_args.int8:
            name += '-int8'
        elif parser_args.lut8:
            name += '-lut8'
        elif parser_args.lut6:
            name += '-lut6'
        elif parser_args.lut4:
            name += '-lut4'
        if parser_args.state_mode == 'tensor':
            name += '-tensorstate'
        elif parser_args.state_mode == 'wkv-coreml':
            name += '-wkvstate'
        return name

    combined = tag('coreml')
    if parser_args.decode_compute_units != 'cpu-ne':
        combined += f'-decode-{parser_args.decode_compute_units.replace("-", "")}'
    if parser_args.prefill_compute_units != 'cpu-ne':
        combined += f'-prefill-{parser_args.prefill_compute_units.replace("-", "")}'
    return combined, [tag('decode'), tag('prefill')]


def _build_inputs(seq_len: int, chunk_idx: int, chunks: int, state_mode: str, layers_this_chunk: int, args):
    if chunk_idx == 0:
        inputs = [torch.zeros((1, seq_len), dtype=torch.int32)]
    else:
        inputs = [torch.zeros(1, seq_len, args.n_embd)]
        if chunks > 1 and state_mode == 'coreml':
            inputs.append(torch.zeros(1, seq_len, args.n_embd))
    if state_mode == 'tensor':
        inputs.append(torch.zeros(1, 2 * layers_this_chunk, args.n_embd))
        inputs.append(torch.zeros(layers_this_chunk, args.n_head, args.head_size, args.head_size))
        if chunk_idx > 0 and chunks > 1:
            inputs.append(torch.zeros(1, seq_len, args.n_embd))
    elif state_mode == 'wkv-coreml':
        inputs.append(torch.zeros(1, 2 * layers_this_chunk, args.n_embd))
        if chunk_idx > 0 and chunks > 1:
            inputs.append(torch.zeros(1, seq_len, args.n_embd))
    return inputs


def _build_coreml_io(inputs, chunk_idx: int, num_chunks: int, state_mode: str):
    dtype = np.float16
    if state_mode == 'tensor':
        ct_inputs = [
            ct.TensorType('in0', inputs[0].shape, dtype=np.int32 if chunk_idx == 0 else dtype),
            ct.TensorType('state_tokenshift_in', inputs[1].shape, dtype=dtype),
            ct.TensorType('state_wkv_in', inputs[2].shape, dtype=dtype),
        ]
        if chunk_idx > 0 and num_chunks > 1:
            ct_inputs.append(ct.TensorType('v_first_in', inputs[3].shape, dtype=dtype))
        ct_outputs = [
            ct.TensorType(name='out0', dtype=dtype),
            ct.TensorType(name='state_tokenshift_out', dtype=dtype),
            ct.TensorType(name='state_wkv_out', dtype=dtype),
        ]
        if chunk_idx == 0 and num_chunks > 1:
            ct_outputs.append(ct.TensorType(name='v_first_out', dtype=dtype))
        return ct_inputs, ct_outputs
    if state_mode == 'wkv-coreml':
        ct_inputs = [
            ct.TensorType('in0', inputs[0].shape, dtype=np.int32 if chunk_idx == 0 else dtype),
            ct.TensorType('state_tokenshift_in', inputs[1].shape, dtype=dtype),
        ]
        if chunk_idx > 0 and num_chunks > 1:
            ct_inputs.append(ct.TensorType('v_first_in', inputs[2].shape, dtype=dtype))
        ct_outputs = [
            ct.TensorType(name='out0', dtype=dtype),
            ct.TensorType(name='state_tokenshift_out', dtype=dtype),
        ]
        if chunk_idx == 0 and num_chunks > 1:
            ct_outputs.append(ct.TensorType(name='v_first_out', dtype=dtype))
        return ct_inputs, ct_outputs
    if chunk_idx == 0:
        ct_inputs = [ct.TensorType('in0', inputs[0].shape, dtype=np.int32)]
        ct_outputs = [ct.TensorType(name='out0', dtype=dtype)]
        if num_chunks > 1:
            ct_outputs.append(ct.TensorType(name='v_first_out', dtype=dtype))
    else:
        ct_inputs = [
            ct.TensorType('in0', inputs[0].shape, dtype=dtype),
            ct.TensorType('v_first_in', inputs[1].shape, dtype=dtype),
        ]
        ct_outputs = [ct.TensorType(name='out0', dtype=dtype)]
    return ct_inputs, ct_outputs


def _convert_mode(jit_model, inputs, mode_tag: str, chunk_idx: int, chunks: int, state_mode: str, layers_this_chunk: int, args, output_dir: Path, name_prefix: str) -> str:
    ct_inputs, ct_outputs = _build_coreml_io(inputs, chunk_idx, chunks, state_mode)
    states = []
    if state_mode == 'coreml':
        states = [
            ct.StateType(wrapped_type=ct.TensorType(shape=(1, 2 * layers_this_chunk, args.n_embd), dtype=np.float16), name='state_tokenshift'),
            ct.StateType(wrapped_type=ct.TensorType(shape=(layers_this_chunk, args.n_head, args.head_size, args.head_size), dtype=np.float16), name='state_wkv'),
        ]
    elif state_mode == 'wkv-coreml':
        states = [
            ct.StateType(wrapped_type=ct.TensorType(shape=(layers_this_chunk, args.n_head, args.head_size, args.head_size), dtype=np.float16), name='state_wkv'),
        ]
    mlmodel = ct.convert(
        jit_model,
        inputs=ct_inputs,
        outputs=ct_outputs,
        states=states,
        minimum_deployment_target=ct.target.iOS18,
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
    )
    out_name = f'{name_prefix}_chunk{chunk_idx + 1}of{chunks}'
    mlmodel.save(str(output_dir / f'{out_name}.mlpackage'))
    return out_name


def _install_fast_find_indices_for_lut(device: str = 'cuda:0') -> None:
    """Replace coremltools' CPU find_indices_for_lut (which allocates ~129 GB on large LUT6 layers)
    with a chunked GPU-accelerated version capping scratch memory to ~512 MB."""
    from coremltools.converters.mil.mil import types as mil_types
    from coremltools.optimize import _utils as optimize_utils

    orig_fn = optimize_utils.find_indices_for_lut
    if getattr(orig_fn, '_is_rwkv_gpu_patched', False):
        return

    def fast_find_indices_for_lut(
        data: np.ndarray, lut: np.ndarray, vector_axis: int | None = None
    ) -> np.ndarray:
        if data.ndim == 2 and lut.ndim == 4 and lut.shape[-1] == 1:
            d0, d1 = data.shape
            g0, g1, n_pal, _ = lut.shape
            if d0 % g0 == 0 and d1 % g1 == 0 and n_pal > 0 and (n_pal & (n_pal - 1)) == 0:
                bs0 = d0 // g0
                bs1 = d1 // g1
                out_u8 = np.empty((d0, d1), dtype=np.uint8)
                batch_g0 = max(1, min(g0, (128 * 1024 * 1024) // max(1, bs0 * d1 * n_pal)))
                for i0 in range(0, g0, batch_g0):
                    i1 = min(g0, i0 + batch_g0)
                    data_chunk = (
                        torch.from_numpy(np.ascontiguousarray(data[i0 * bs0 : i1 * bs0]))
                        .to(device=device, dtype=torch.float32)
                        .reshape(i1 - i0, bs0, g1, bs1, 1)
                    )
                    lut_chunk = (
                        torch.from_numpy(np.ascontiguousarray(lut[i0:i1, :, :, 0]))
                        .to(device=device, dtype=torch.float32)
                        .reshape(i1 - i0, 1, g1, 1, n_pal)
                    )
                    idx = (
                        torch.argmin(torch.abs(data_chunk - lut_chunk), dim=-1)
                        .to(torch.uint8)
                        .reshape((i1 - i0) * bs0, d1)
                        .cpu()
                        .numpy()
                    )
                    out_u8[i0 * bs0 : i1 * bs0] = idx
                    del data_chunk, lut_chunk
                nbits = int(math.log2(n_pal))
                out_dtype = mil_types.nptype_from_builtin(mil_types.string_to_builtin(f'uint{nbits}'))
                return out_u8.astype(out_dtype)
        return orig_fn(data, lut, vector_axis)

    fast_find_indices_for_lut._is_rwkv_gpu_patched = True  # type: ignore[attr-defined]
    optimize_utils.find_indices_for_lut = fast_find_indices_for_lut


def _resolve_lut_group_size(out_ch: int, requested_group_size: int) -> int:
    """Return requested_group_size if it divides out_ch, otherwise the largest divisor <= requested."""
    if out_ch <= 0 or requested_group_size <= 0:
        raise ValueError(f'out_features={out_ch} and group_size={requested_group_size} must be positive')
    if out_ch % requested_group_size == 0:
        return requested_group_size
    for d in range(min(out_ch, requested_group_size), 0, -1):
        if out_ch % d == 0:
            return d
    return 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='GPU-parallel CoreML converter for RWKV7 (ROCm/CUDA)')
    parser.add_argument('model', type=Path, help='Path to RWKV .pth file')
    parser.add_argument('--chunks', type=int, default=4, help='Number of model chunks')
    parser.add_argument('--output-dir', type=Path, default=None, help='Parent output directory (default: current dir)')
    parser.add_argument('--gpus', type=int, default=None, help='Number of GPUs to use (default: all visible)')
    parser.add_argument('--kmeans-iters', type=int, default=100, help='Max Lloyd iterations for GPU 1D K-means')
    parser.add_argument('--kmeans-group-batch', type=int, default=256, help='Groups processed simultaneously per GPU')
    parser.add_argument('--int8', action='store_true')
    parser.add_argument('--int4', action='store_true')
    parser.add_argument('--lut8', action='store_true')
    parser.add_argument('--lut6', action='store_true')
    parser.add_argument('--lut4', action='store_true')
    parser.add_argument('--lut4-mixed', action='store_true', help='LUT4 (group 8) on att.key/value & ffn.key, LUT6 (group 32) elsewhere')
    parser.add_argument('--direct-int4-lut6-mix', action='store_true')
    parser.add_argument('--omniquant-parameters', type=Path, default=None)
    parser.add_argument('--omniquant-fallback', choices=['int8', 'lut6'], default='int8')
    parser.add_argument('--att-output-fallback', action='store_true')
    parser.add_argument('--state-mode', choices=['coreml', 'tensor', 'wkv-coreml'], default='tensor')
    parser.add_argument('--decode-compute-units', choices=['cpu-ne', 'cpu-gpu', 'all', 'cpu'], default='cpu-ne')
    parser.add_argument('--prefill-compute-units', choices=['cpu-ne', 'cpu-gpu', 'all', 'cpu'], default='cpu-ne')
    return parser.parse_args()


def main() -> None:
    t_start = time.time()
    parser_args = parse_args()

    modes = [
        parser_args.int8,
        parser_args.int4,
        parser_args.lut8,
        parser_args.lut6,
        parser_args.lut4,
        parser_args.lut4_mixed,
        parser_args.direct_int4_lut6_mix,
    ]
    if sum(bool(m) for m in modes) > 1:
        raise ValueError('Choose at most one compression mode flag.')
    if parser_args.omniquant_parameters is not None and any(modes):
        raise ValueError('--omniquant-parameters cannot be combined with other compression flags.')

    available_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    num_gpus = min(parser_args.gpus, available_gpus) if parser_args.gpus is not None else available_gpus
    if num_gpus == 0:
        raise RuntimeError('No CUDA/ROCm GPU detected.')

    print(f'[CoreML-GPU] Using {num_gpus} GPU(s): {[torch.cuda.get_device_name(i) for i in range(num_gpus)]}')
    print(f'[CoreML-GPU] Memory-mapping {parser_args.model} ...')
    state_dict = torch.load(os.fspath(parser_args.model), map_location='cpu', mmap=True)

    version, n_layer, n_head = check_rwkv_info(state_dict)
    assert version == 7, f'Only RWKV7 is supported, got version {version}'
    n_embd = state_dict['emb.weight'].shape[1]
    vocab_size = state_dict['emb.weight'].shape[0]
    n_att = state_dict['blocks.0.att.key.weight'].shape[0]
    n_ffn = state_dict['blocks.0.ffn.key.weight'].shape[0]
    head_size = n_embd // n_head

    model_args = types.SimpleNamespace(
        USE_CUDA=False,
        fp16=False,
        USE_EMBEDDING=True,
        SKIP_LMHEAD=False,
        MODEL_NAME=str(parser_args.model).replace('.pth', ''),
        version=version,
        n_layer=n_layer,
        n_head=n_head,
        n_embd=n_embd,
        vocab_size=vocab_size,
        n_att=n_att,
        n_ffn=n_ffn,
        head_size=head_size,
    )
    print(f'[CoreML-GPU] RWKV7 n_layer={n_layer}, n_embd={n_embd}, n_head={n_head}, vocab={vocab_size}, chunks={parser_args.chunks}')

    omniquant_params = None
    active_omni_map = dict(OMNIQUANT_MODULE_MAP)
    if parser_args.att_output_fallback:
        active_omni_map.pop('attn.o_proj.weight_quantizer', None)
    if parser_args.omniquant_parameters is not None:
        omniquant_params = torch.load(os.fspath(parser_args.omniquant_parameters), map_location='cpu')

    jobs = _build_quant_jobs(n_layer, parser_args, omniquant_params, active_omni_map)
    adapted_lut_jobs: list[tuple[str, int, int, int]] = []
    for job in jobs:
        if job.mode == 'lut':
            t_shape = state_dict[job.pth_key].shape
            out_ch = int(t_shape[1] if job.transpose else t_shape[0])
            eff_gs = _resolve_lut_group_size(out_ch, job.group_size)
            if eff_gs != job.group_size:
                adapted_lut_jobs.append((job.module_name, out_ch, job.group_size, eff_gs))
                job.group_size = eff_gs
    if adapted_lut_jobs:
        examples = ', '.join(
            f'{name}(out={oc}: {req}->{eff})' for name, oc, req, eff in adapted_lut_jobs[:5]
        )
        suffix = f' ... (+{len(adapted_lut_jobs) - 5} more)' if len(adapted_lut_jobs) > 5 else ''
        print(
            f'[CoreML-GPU] Adapted LUT group_size for {len(adapted_lut_jobs)} module(s) '
            f'not divisible by requested group_size: {examples}{suffix}'
        )
    # Sort largest tensors first so greedy GPU assignment balances total work & HBM across 8 GPUs.
    jobs.sort(key=lambda j: state_dict[j.pth_key].numel(), reverse=True)
    gpu_loads = [0] * num_gpus
    gpu_buckets: list[list[ModuleQuantJob]] = [[] for _ in range(num_gpus)]
    for job in jobs:
        gid = min(range(num_gpus), key=lambda i: gpu_loads[i])
        gpu_buckets[gid].append(job)
        gpu_loads[gid] += state_dict[job.pth_key].numel()

    ln0_w_cpu = state_dict['blocks.0.ln0.weight'].float().flatten()
    ln0_b_cpu = state_dict['blocks.0.ln0.bias'].float().flatten()

    def run_gpu_bucket(gid: int, bucket: list[ModuleQuantJob]) -> dict[str, QuantizedResult]:
        device = f'cuda:{gid}'
        torch.cuda.set_device(gid)
        out: dict[str, QuantizedResult] = {}
        for job in bucket:
            w = state_dict[job.pth_key].to(device=device, dtype=torch.float32)
            if job.transpose:
                w = w.t().contiguous()
            if job.fuse_ln0:
                w = F.layer_norm(
                    w,
                    (w.shape[-1],),
                    weight=ln0_w_cpu.to(device),
                    bias=ln0_b_cpu.to(device),
                )
            shape = (int(w.shape[0]), int(w.shape[1]))
            if job.mode == 'lut':
                idx_u8, lut_f32 = _gpu_batched_kmeans_1d(
                    w,
                    n_bits=job.n_bits,
                    group_size=job.group_size,
                    num_iters=parser_args.kmeans_iters,
                    group_batch=parser_args.kmeans_group_batch,
                )
                out[job.module_name] = QuantizedResult(
                    mode='lut',
                    device=device,
                    n_bits=job.n_bits,
                    shape=shape,
                    indices_u8=idx_u8,
                    lut_f32=lut_f32,
                    group_size=job.group_size,
                )
            elif job.mode == 'int_channel':
                q, scale = _gpu_quantize_int_per_channel(w, job.n_bits)
                out[job.module_name] = QuantizedResult(
                    mode='int',
                    device=device,
                    n_bits=job.n_bits,
                    shape=shape,
                    q_i8=q,
                    scale_f32=scale,
                    block_size=None,
                )
            elif job.mode == 'int_block':
                q, scale = _gpu_quantize_int_per_block(w, job.n_bits, job.block_size)
                out[job.module_name] = QuantizedResult(
                    mode='int',
                    device=device,
                    n_bits=job.n_bits,
                    shape=shape,
                    q_i8=q,
                    scale_f32=scale,
                    block_size=job.block_size,
                )
            elif job.mode == 'omniquant':
                assert omniquant_params is not None and job.layer_idx is not None
                lp = omniquant_params.get(job.layer_idx, omniquant_params.get(str(job.layer_idx)))
                q, scale = _gpu_quantize_omniquant(w, lp[job.omni_up_key], lp[job.omni_low_key])
                out[job.module_name] = QuantizedResult(
                    mode='int',
                    device=device,
                    n_bits=4,
                    shape=shape,
                    q_i8=q,
                    scale_f32=scale,
                    block_size=None,
                )
            del w
        torch.cuda.synchronize(gid)
        return out

    t_q0 = time.time()
    quant_results: dict[str, QuantizedResult] = {}
    if jobs:
        print(f'[CoreML-GPU] Quantizing {len(jobs)} modules in parallel across {num_gpus} GPUs ...')
        with concurrent.futures.ThreadPoolExecutor(max_workers=num_gpus) as pool:
            futs = [pool.submit(run_gpu_bucket, gid, bucket) for gid, bucket in enumerate(gpu_buckets) if bucket]
            for fut in concurrent.futures.as_completed(futs):
                quant_results.update(fut.result())
    t_q1 = time.time()
    rss, hwm = _get_mem_mb()
    print(f'[CoreML-GPU] GPU quantization finished in {t_q1 - t_q0:.2f}s (host RSS={rss:.0f} MB, HWM={hwm:.0f} MB)')
    _install_fast_find_indices_for_lut('cuda:0')

    combined_base_name, (decode_prefix, prefill_prefix) = _build_output_names(parser_args)
    parent_dir = parser_args.output_dir if parser_args.output_dir is not None else Path('.')
    output_dir = parent_dir / combined_base_name
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / 'config.yaml', 'w', encoding='utf-8') as f:
        f.write(f'basename: {combined_base_name}\n')
        f.write(f'num_chunks: {parser_args.chunks}\n')
        f.write(f'state_mode: {parser_args.state_mode}\n')
        f.write(f'decode_compute_units: {parser_args.decode_compute_units}\n')
        f.write(f'prefill_compute_units: {parser_args.prefill_compute_units}\n')
        if parser_args.omniquant_parameters is not None:
            f.write(f'omniquant_fallback: {parser_args.omniquant_fallback}\n')
            f.write(f'att_output_fallback: {str(parser_args.att_output_fallback).lower()}\n')
        elif parser_args.direct_int4_lut6_mix:
            f.write('quantization: direct-int4lut6mix\n')
            f.write('direct_int4_granularity: per_channel\n')
            f.write('fallback: lut6\n')
            f.write('att_output_fallback: true\n')
        elif parser_args.lut4_mixed:
            f.write('quantization: lut4-mixed\n')
        elif parser_args.lut8:
            f.write('quantization: lut8\n')
        elif parser_args.lut6:
            f.write('quantization: lut6\n')
        elif parser_args.lut4:
            f.write('quantization: lut4\n')
        elif parser_args.int4:
            f.write('quantization: int4\n')
        elif parser_args.int8:
            f.write('quantization: int8\n')
        if adapted_lut_jobs:
            f.write('lut_adaptive_group_size: true\n')
            f.write(f'lut_adapted_modules: {len(adapted_lut_jobs)}\n')
            for mod_name, out_ch, req_gs, eff_gs in adapted_lut_jobs:
                f.write(f'lut_group_size_override.{mod_name}: {eff_gs} # out={out_ch}, requested={req_gs}\n')

    boundaries = _compute_chunk_boundaries(n_layer, parser_args.chunks)
    for chunk_idx, (lb, le) in enumerate(boundaries):
        t_c0 = time.time()
        layers_this_chunk = le - lb
        print(f'[CoreML-GPU] Exporting chunk {chunk_idx + 1}/{parser_args.chunks} (layers {lb}..{le - 1}) ...')
        chunk_model = _build_chunk_wrapper(
            state_dict, model_args, parser_args.chunks, chunk_idx, parser_args.state_mode, quant_results
        )
        chunk_model.eval()

        inputs_decode = _build_inputs(1, chunk_idx, parser_args.chunks, parser_args.state_mode, layers_this_chunk, model_args)
        inputs_prefill = _build_inputs(PREFILL_SEQ_LENGTH, chunk_idx, parser_args.chunks, parser_args.state_mode, layers_this_chunk, model_args)

        def reset_buffers(m: nn.Module):
            for buf_name, buf in m.named_buffers():
                if buf_name.startswith('state_'):
                    buf.zero_()

        desc = ct.utils.MultiFunctionDescriptor()

        if parser_args.state_mode in ('coreml', 'wkv-coreml'):
            reset_buffers(chunk_model)
        jit_decode = torch.jit.trace(chunk_model, example_inputs=inputs_decode, check_trace=False)
        decode_name = _convert_mode(
            jit_decode, inputs_decode, 'decode', chunk_idx, parser_args.chunks,
            parser_args.state_mode, layers_this_chunk, model_args, output_dir, decode_prefix,
        )
        del jit_decode

        if parser_args.state_mode in ('coreml', 'wkv-coreml'):
            reset_buffers(chunk_model)
        jit_prefill = torch.jit.trace(chunk_model, example_inputs=inputs_prefill, check_trace=False)
        prefill_name = _convert_mode(
            jit_prefill, inputs_prefill, 'prefill', chunk_idx, parser_args.chunks,
            parser_args.state_mode, layers_this_chunk, model_args, output_dir, prefill_prefix,
        )
        del jit_prefill
        del chunk_model
        gc.collect()

        desc.add_function(str(output_dir / f'{decode_name}.mlpackage'), src_function_name='main', target_function_name='decode')
        desc.add_function(str(output_dir / f'{prefill_name}.mlpackage'), src_function_name='main', target_function_name='prefill')
        desc.default_function_name = 'decode'

        combined_chunk = f'{combined_base_name}_chunk{chunk_idx + 1}of{parser_args.chunks}.mlpackage'
        ct.utils.save_multifunction(desc, str(output_dir / combined_chunk))
        shutil.rmtree(output_dir / f'{decode_name}.mlpackage')
        shutil.rmtree(output_dir / f'{prefill_name}.mlpackage')
        # Release quantized tensors belonging to this exported chunk.
        if chunk_idx == 0:
            quant_results.pop('embedding', None)
        for layer_id in range(lb, le):
            lp = f'blocks.{layer_id}.'
            for k in [k for k in list(quant_results.keys()) if k.startswith(lp)]:
                quant_results.pop(k, None)
        if chunk_idx == parser_args.chunks - 1:
            quant_results.pop('head', None)
        gc.collect()
        torch.cuda.empty_cache()

        rss, hwm = _get_mem_mb()
        print(f'[CoreML-GPU] Chunk {chunk_idx + 1}/{parser_args.chunks} saved in {time.time() - t_c0:.2f}s (host RSS={rss:.0f} MB, HWM={hwm:.0f} MB)')

    rss, hwm = _get_mem_mb()
    print(f'[CoreML-GPU] All done in {time.time() - t_start:.2f}s -> {output_dir} (peak host HWM={hwm:.0f} MB)')


if __name__ == '__main__':
    main()

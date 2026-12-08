#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
8x MI250 (ROCm) GPU-parallel & mmap-streamed RWKV .pth -> GGUF quantizer.

Supports F32, F16, BF16, Q8_0, Q6_K, Q4_K_M, TQ1_0, TQ2_0 without expanding the
entire checkpoint into CPU host RAM.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import logging
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

if 'NO_LOCAL_GGUF' not in os.environ and (SCRIPT_DIR / 'gguf-py').is_dir():
    sys.path.insert(1, str(SCRIPT_DIR / 'gguf-py'))
import gguf  # noqa: E402

from convert_rwkv_pth_to_gguf import (  # noqa: E402
    Model,
    check_rwkv_info,
    get_v7_lora_rank,
)

logger = logging.getLogger('rwkv-to-gguf-gpu')
QK_K = 256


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


def _round_half_away(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.floor(torch.abs(x) + 0.5)


def gpu_quantize_q8_0(x: torch.Tensor) -> np.ndarray:
    """Quantize tensor on GPU into GGML Q8_0 (34 bytes per 32 weights)."""
    shape = x.shape
    assert shape[-1] % 32 == 0
    xb = x.reshape(-1, 32).float()
    d = torch.amax(torch.abs(xb), dim=1, keepdim=True) / 127.0
    inv_d = torch.where(d == 0, torch.zeros_like(d), 1.0 / d)
    qs = _round_half_away(xb * inv_d).clamp(-128, 127).to(torch.int8)
    d_bytes = d.to(torch.float16).view(torch.uint8)
    qs_bytes = qs.view(torch.uint8)
    packed = torch.cat([d_bytes, qs_bytes], dim=1)
    byte_shape = gguf.quant_shape_to_byte_shape(shape, gguf.GGMLQuantizationType.Q8_0)
    return packed.cpu().numpy().reshape(byte_shape)


def _gpu_quantize_q6_k_chunk(xb: torch.Tensor) -> torch.Tensor:
    """Quantize a super-block chunk (B, 16, 16) via llama.cpp make_qx_quants (rmse_type=1)."""
    n_blk = xb.shape[0]
    device = xb.device

    idx_max = torch.argmax(torch.abs(xb), dim=2, keepdim=True)
    max_v = torch.gather(xb, 2, idx_max)  # signed max-magnitude element per 16-weight sub-block
    inv_max = torch.where(max_v != 0.0, 1.0 / max_v, torch.zeros_like(max_v))
    w = xb * xb

    isc = -32.0 * inv_max
    l_q = _round_half_away(isc * xb).clamp(-32.0, 31.0)
    sum_lx = torch.sum(w * xb * l_q, dim=2, keepdim=True)
    sum_l2 = torch.sum(w * l_q * l_q, dim=2, keepdim=True)
    best_scale = torch.where(sum_l2 > 0.0, sum_lx / sum_l2.clamp(min=1e-30), torch.zeros_like(sum_lx))
    best_score = best_scale * sum_lx

    for is_ in range(-9, 10):
        if is_ == 0:
            continue
        isc2 = -(32.0 + 0.1 * is_) * inv_max
        l2_q = _round_half_away(isc2 * xb).clamp(-32.0, 31.0)
        slx = torch.sum(w * xb * l2_q, dim=2, keepdim=True)
        sl2 = torch.sum(w * l2_q * l2_q, dim=2, keepdim=True)
        better = (max_v != 0.0) & (sl2 > 0.0) & (slx * slx > best_score * sl2)
        cand_scale = torch.where(sl2 > 0.0, slx / sl2.clamp(min=1e-30), best_scale)
        best_scale = torch.where(better, cand_scale, best_scale)
        best_score = torch.where(better, cand_scale * slx, best_score)

    s_flat = torch.where(max_v.squeeze(-1) != 0.0, best_scale.squeeze(-1), torch.zeros((n_blk, 16), device=device))
    imax_s = torch.argmax(torch.abs(s_flat), dim=1, keepdim=True)
    max_s = torch.gather(s_flat, 1, imax_s)
    d_f32 = max_s / (-128.0)
    d_f16 = d_f32.to(torch.float16)
    d_eff = d_f16.float()
    inv_d = torch.where(d_eff != 0.0, 1.0 / d_eff, torch.zeros_like(d_eff))
    scales_i8 = _round_half_away(s_flat * inv_d).clamp(-128, 127).to(torch.int8)

    eff_s = (d_eff * scales_i8.float()).unsqueeze(-1)
    inv_eff_s = torch.where(eff_s != 0.0, 1.0 / eff_s, torch.zeros_like(eff_s))
    q_u8 = (_round_half_away(xb * inv_eff_s).clamp(-32, 31) + 32).to(torch.uint8)

    # Reshape to (n_blk, 8, 32) matching Q6_K.dequantize_blocks:
    # Half 0: [0..31], [32..63], [64..95], [96..127]; Half 1: [128..159], [160..191], [192..223], [224..255]
    q8 = q_u8.reshape(n_blk, 2, 4, 32)
    q_lo = (q8 & 0x0F).to(torch.uint8)
    ql = torch.cat([
        q_lo[:, :, 0, :] | (q_lo[:, :, 2, :] << 4),
        q_lo[:, :, 1, :] | (q_lo[:, :, 3, :] << 4),
    ], dim=2).reshape(n_blk, 128)

    q_hi = ((q8 >> 4) & 0x03).to(torch.uint8)
    qh = (
        q_hi[:, :, 0, :]
        | (q_hi[:, :, 1, :] << 2)
        | (q_hi[:, :, 2, :] << 4)
        | (q_hi[:, :, 3, :] << 6)
    ).reshape(n_blk, 64)

    return torch.cat([ql, qh, scales_i8.view(torch.uint8), d_f16.view(torch.uint8)], dim=1)


def gpu_quantize_q6_k(x: torch.Tensor, blk_batch: int = 65536) -> np.ndarray:
    """Quantize tensor on GPU into GGML Q6_K (210 bytes per 256 weights)."""
    shape = x.shape
    assert shape[-1] % QK_K == 0
    xb_all = x.reshape(-1, QK_K // 16, 16).float()  # (n_blk, 16, 16)
    n_blk = xb_all.shape[0]
    packed_out = torch.empty((n_blk, 210), dtype=torch.uint8, device=xb_all.device)
    for b0 in range(0, n_blk, blk_batch):
        b1 = min(n_blk, b0 + blk_batch)
        packed_out[b0:b1] = _gpu_quantize_q6_k_chunk(xb_all[b0:b1])
    byte_shape = gguf.quant_shape_to_byte_shape(shape, gguf.GGMLQuantizationType.Q6_K)
    return packed_out.cpu().numpy().reshape(byte_shape)


def _gpu_quantize_q4_k_chunk(xb: torch.Tensor) -> torch.Tensor:
    """Quantize a super-block chunk (B, 8, 32) via llama.cpp make_qkx2_quants (w = rms + |x|)."""
    n_blk = xb.shape[0]
    av_x = torch.sqrt(torch.mean(xb * xb, dim=2, keepdim=True))
    w = av_x + torch.abs(xb)

    xmin = torch.amin(xb, dim=2, keepdim=True).clamp(max=0.0)
    xmax = torch.amax(xb, dim=2, keepdim=True)
    span = xmax - xmin
    safe_span = torch.where(span > 0.0, span, torch.ones_like(span))

    sum_w = torch.sum(w, dim=2, keepdim=True)
    sum_x = torch.sum(w * xb, dim=2, keepdim=True)

    best_s = torch.where(span > 0.0, span / 15.0, torch.zeros_like(span))
    best_min = xmin.clone()
    l0 = _round_half_away((15.0 / safe_span) * (xb - best_min)).clamp(0.0, 15.0)
    best_mad = torch.sum(w * (best_s * l0 + best_min - xb) ** 2, dim=2, keepdim=True)

    for is_ in range(21):
        cur_span = xmax - best_min
        safe_cur_span = torch.where(cur_span > 0.0, cur_span, torch.ones_like(cur_span))
        isc = (-1.0 + 0.1 * is_ + 15.0) / safe_cur_span
        l_aux = _round_half_away(isc * (xb - best_min)).clamp(0.0, 15.0)
        sum_l = torch.sum(w * l_aux, dim=2, keepdim=True)
        sum_l2 = torch.sum(w * l_aux * l_aux, dim=2, keepdim=True)
        sum_xl = torch.sum(w * xb * l_aux, dim=2, keepdim=True)
        det = sum_w * sum_l2 - sum_l * sum_l
        safe_det = torch.where(det > 0.0, det, torch.ones_like(det))
        this_s = (sum_w * sum_xl - sum_x * sum_l) / safe_det
        this_min = (sum_l2 * sum_x - sum_l * sum_xl) / safe_det

        pos_min = this_min > 0.0
        this_min = torch.where(pos_min, torch.zeros_like(this_min), this_min)
        this_s = torch.where(
            pos_min,
            torch.where(sum_l2 > 0.0, sum_xl / sum_l2.clamp(min=1e-30), torch.zeros_like(this_s)),
            this_s,
        )

        mad = torch.sum(w * (this_s * l_aux + this_min - xb) ** 2, dim=2, keepdim=True)
        valid = (span > 0.0) & (det > 0.0) & (this_s > 0.0) & (mad < best_mad)
        best_mad = torch.where(valid, mad, best_mad)
        best_s = torch.where(valid, this_s, best_s)
        best_min = torch.where(valid, this_min, best_min)

    scale = best_s.squeeze(-1)  # (n_blk, 8)
    min_val = (-best_min).clamp(min=0.0).squeeze(-1)  # (n_blk, 8)

    max_scale = torch.amax(scale, dim=1, keepdim=True)
    max_min = torch.amax(min_val, dim=1, keepdim=True)
    inv_scale = torch.where(max_scale > 0.0, 63.0 / max_scale, torch.zeros_like(max_scale))
    inv_min = torch.where(max_min > 0.0, 63.0 / max_min, torch.zeros_like(max_min))
    sc = _round_half_away(scale * inv_scale).clamp(0, 63).to(torch.uint8)  # (n_blk, 8)
    m = _round_half_away(min_val * inv_min).clamp(0, 63).to(torch.uint8)  # (n_blk, 8)

    d_f16 = (max_scale / 63.0).to(torch.float16)
    dmin_f16 = (max_min / 63.0).to(torch.float16)
    d_eff = d_f16.float()
    dmin_eff = dmin_f16.float()

    eff_s = (d_eff * sc.float()).unsqueeze(-1)
    eff_m = (dmin_eff * m.float()).unsqueeze(-1)
    inv_eff_s = torch.where(eff_s > 0.0, 1.0 / eff_s, torch.zeros_like(eff_s))
    q_u8 = _round_half_away((xb + eff_m) * inv_eff_s).clamp(0, 15).to(torch.uint8)  # (n_blk, 8, 32)

    # Pack scales[12] per Q4_K.get_scale_min layout:
    # bytes 0..3: (sc[0..3] & 0x3F) | ((sc[4..7] & 0x30) << 2)
    # bytes 4..7: (m[0..3]  & 0x3F) | ((m[4..7]  & 0x30) << 2)
    # bytes 8..11: (sc[4..7] & 0x0F) | ((m[4..7] & 0x0F) << 4)
    s_b0 = (sc[:, 0:4] & 0x3F) | ((sc[:, 4:8] & 0x30) << 2)
    s_b1 = (m[:, 0:4] & 0x3F) | ((m[:, 4:8] & 0x30) << 2)
    s_b2 = (sc[:, 4:8] & 0x0F) | ((m[:, 4:8] & 0x0F) << 4)
    scales_bytes = torch.cat([s_b0, s_b1, s_b2], dim=1)  # (n_blk, 12)

    # Pack qs[128]: pairs of sub-blocks (0,1), (2,3), (4,5), (6,7)
    q_pairs = q_u8.reshape(n_blk, 4, 2, 32)
    qs_bytes = (q_pairs[:, :, 0, :] | (q_pairs[:, :, 1, :] << 4)).reshape(n_blk, 128)

    return torch.cat([d_f16.view(torch.uint8), dmin_f16.view(torch.uint8), scales_bytes, qs_bytes], dim=1)


def gpu_quantize_q4_k(x: torch.Tensor, blk_batch: int = 65536) -> np.ndarray:
    """Quantize tensor on GPU into GGML Q4_K (144 bytes per 256 weights)."""
    shape = x.shape
    assert shape[-1] % QK_K == 0
    xb_all = x.reshape(-1, 8, 32).float()  # (n_blk, 8, 32)
    n_blk = xb_all.shape[0]
    packed_out = torch.empty((n_blk, 144), dtype=torch.uint8, device=xb_all.device)
    for b0 in range(0, n_blk, blk_batch):
        b1 = min(n_blk, b0 + blk_batch)
        packed_out[b0:b1] = _gpu_quantize_q4_k_chunk(xb_all[b0:b1])
    byte_shape = gguf.quant_shape_to_byte_shape(shape, gguf.GGMLQuantizationType.Q4_K)
    return packed_out.cpu().numpy().reshape(byte_shape)


def _gpu_quantize_tensor(
    data_torch: torch.Tensor,
    qtype: gguf.GGMLQuantizationType,
    device: str,
) -> tuple[np.ndarray, gguf.GGMLQuantizationType]:
    if qtype == gguf.GGMLQuantizationType.F32:
        return data_torch.float().cpu().numpy(), qtype
    if qtype == gguf.GGMLQuantizationType.F16:
        return data_torch.half().cpu().numpy(), qtype
    if qtype == gguf.GGMLQuantizationType.BF16:
        arr = data_torch.bfloat16().contiguous().cpu().view(torch.uint8).numpy()
        return arr, qtype

    if data_torch.shape[-1] % 256 != 0 and qtype in (gguf.GGMLQuantizationType.Q4_K, gguf.GGMLQuantizationType.Q6_K):
        if data_torch.shape[-1] % 32 == 0:
            qtype = gguf.GGMLQuantizationType.Q8_0
        else:
            return data_torch.half().cpu().numpy(), gguf.GGMLQuantizationType.F16
    if data_torch.shape[-1] % 32 != 0 and qtype in (gguf.GGMLQuantizationType.Q8_0, gguf.GGMLQuantizationType.TQ1_0, gguf.GGMLQuantizationType.TQ2_0):
        return data_torch.half().cpu().numpy(), gguf.GGMLQuantizationType.F16

    if qtype == gguf.GGMLQuantizationType.Q8_0:
        return gpu_quantize_q8_0(data_torch.to(device=device)), qtype
    if qtype == gguf.GGMLQuantizationType.Q6_K:
        return gpu_quantize_q6_k(data_torch.to(device=device)), qtype
    if qtype == gguf.GGMLQuantizationType.Q4_K:
        return gpu_quantize_q4_k(data_torch.to(device=device)), qtype

    # TQ1_0 / TQ2_0 fallback to gguf reference CPU quantizer
    arr = data_torch.float().cpu().numpy()
    try:
        return gguf.quants.quantize(arr, qtype), qtype
    except gguf.QuantError:
        return arr.astype(np.float16), gguf.GGMLQuantizationType.F16


RWKV_LLAMA_UNQUANTIZED_2D_SUFFIXES = (
    'time_mix_v1.weight',
    'time_mix_v2.weight',
    'time_mix_a1.weight',
    'time_mix_a2.weight',
    'time_mix_g1.weight',
    'time_mix_g2.weight',
)


def _assert_not_same_file(model_path: Path, out_path: Path) -> None:
    in_resolved = model_path.expanduser().resolve()
    out_resolved = out_path.expanduser().resolve()
    same_target = in_resolved == out_resolved
    if not same_target and model_path.exists() and out_path.exists():
        try:
            same_target = os.path.samefile(model_path, out_path)
        except OSError:
            pass
    if same_target:
        raise ValueError(f'Refusing to overwrite input checkpoint with output path: {out_path}')


def _resolve_output_path(model_path: Path, outfile: Path | None, outtype: str) -> Path:
    if outfile is None:
        out_path = model_path.with_name(f'{model_path.stem}-{outtype}.gguf')
    elif outfile.is_dir():
        out_path = outfile / f'{model_path.stem}-{outtype}.gguf'
    else:
        out_path = outfile

    _assert_not_same_file(model_path, out_path)
    return out_path


def _select_qtype(
    model_inst: Model,
    name: str,
    new_name: str,
    bid: int | None,
    n_dims: int,
    block_count: int,
    ncols: int,
    source_dtype: torch.dtype,
) -> gguf.GGMLQuantizationType:
    if n_dims <= 1 or new_name.endswith('_norm.weight'):
        return gguf.GGMLQuantizationType.F32
    if (
        any(
            model_inst.match_model_tensor_name(new_name, key, bid)
            for key in (
                gguf.MODEL_TENSOR.TIME_MIX_FIRST,
                gguf.MODEL_TENSOR.TIME_MIX_W1,
                gguf.MODEL_TENSOR.TIME_MIX_W2,
                gguf.MODEL_TENSOR.TIME_MIX_DECAY_W1,
                gguf.MODEL_TENSOR.TIME_MIX_DECAY_W2,
            )
        )
        or not new_name.endswith('.weight')
        or 'lerp' in new_name
    ):
        return gguf.GGMLQuantizationType.F32

    ft = model_inst.ftype
    if ft == gguf.LlamaFileType.ALL_F32:
        return gguf.GGMLQuantizationType.F32
    if ft == gguf.LlamaFileType.MOSTLY_F16:
        return gguf.GGMLQuantizationType.F16
    if ft == gguf.LlamaFileType.MOSTLY_BF16:
        return gguf.GGMLQuantizationType.BF16

    # Match pinned llama.cpp src/llama-quant.cpp tensor_allows_quantization():
    # small RWKV 2D LoRA tensors (v1/v2/a1/a2/g1/g2) stay unquantized (F16/BF16).
    if any(new_name.endswith(sfx) for sfx in RWKV_LLAMA_UNQUANTIZED_2D_SUFFIXES):
        return (
            gguf.GGMLQuantizationType.F16
            if source_dtype == torch.float16
            else gguf.GGMLQuantizationType.BF16
        )

    if ft == gguf.LlamaFileType.MOSTLY_Q8_0:
        return gguf.GGMLQuantizationType.Q8_0
    if ft == gguf.LlamaFileType.MOSTLY_TQ1_0:
        if model_inst.match_model_tensor_name(new_name, gguf.MODEL_TENSOR.TOKEN_EMBD, bid) or model_inst.match_model_tensor_name(new_name, gguf.MODEL_TENSOR.OUTPUT, bid):
            return gguf.GGMLQuantizationType.F16
        return gguf.GGMLQuantizationType.TQ1_0
    if ft == gguf.LlamaFileType.MOSTLY_TQ2_0:
        if model_inst.match_model_tensor_name(new_name, gguf.MODEL_TENSOR.TOKEN_EMBD, bid) or model_inst.match_model_tensor_name(new_name, gguf.MODEL_TENSOR.OUTPUT, bid):
            return gguf.GGMLQuantizationType.F16
        return gguf.GGMLQuantizationType.TQ2_0
    if ft == gguf.LlamaFileType.MOSTLY_Q6_K:
        return gguf.GGMLQuantizationType.Q6_K
    if ft == gguf.LlamaFileType.MOSTLY_Q4_K_M:
        # Match pinned llama.cpp (aab68217) llama_tensor_get_type_impl for RWKV7:
        # output.weight -> Q6_K (or Q8_0 if ncols % 256 != 0); remaining quantizable
        # RWKV7 weights (token_embd, time_mix_r/k/v/o, channel_mix_k/v) -> Q4_K.
        if new_name == 'output.weight':
            return (
                gguf.GGMLQuantizationType.Q8_0
                if ncols % 256 != 0
                else gguf.GGMLQuantizationType.Q6_K
            )
        return gguf.GGMLQuantizationType.Q4_K
    raise ValueError(f'Unsupported ftype: {ft}')


def run_self_test() -> None:
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    print(f'[SelfTest] Running GGUF GPU quantizer checks on {device} ...')
    torch.manual_seed(42)
    x = torch.randn(16, 1024, device=device, dtype=torch.float32) * 0.25
    x_cpu = x.cpu().numpy()

    # 1. Q8_0 vs official gguf.quants.Q8_0
    q8_gpu = gpu_quantize_q8_0(x)
    q8_ref = gguf.quants.quantize(x_cpu, gguf.GGMLQuantizationType.Q8_0)
    deq8_gpu = gguf.quants.dequantize(q8_gpu, gguf.GGMLQuantizationType.Q8_0)
    deq8_ref = gguf.quants.dequantize(q8_ref, gguf.GGMLQuantizationType.Q8_0)
    cos8 = float(np.sum(x_cpu * deq8_gpu) / (np.linalg.norm(x_cpu) * np.linalg.norm(deq8_gpu)))
    max_diff8 = float(np.max(np.abs(deq8_gpu - deq8_ref)))
    print(f'  Q8_0: cos={cos8:.6f}, max_diff_vs_ref={max_diff8:.6f}')
    assert cos8 > 0.9999 and max_diff8 < 1e-4

    # 2. Q6_K round-trip through gguf.quants.dequantize
    q6_gpu = gpu_quantize_q6_k(x)
    deq6_gpu = gguf.quants.dequantize(q6_gpu, gguf.GGMLQuantizationType.Q6_K)
    cos6 = float(np.sum(x_cpu * deq6_gpu) / (np.linalg.norm(x_cpu) * np.linalg.norm(deq6_gpu)))
    print(f'  Q6_K: cos={cos6:.6f}, shape={q6_gpu.shape}')
    assert cos6 > 0.999

    # 3. Q4_K round-trip through gguf.quants.dequantize
    q4_gpu = gpu_quantize_q4_k(x)
    deq4_gpu = gguf.quants.dequantize(q4_gpu, gguf.GGMLQuantizationType.Q4_K)
    cos4 = float(np.sum(x_cpu * deq4_gpu) / (np.linalg.norm(x_cpu) * np.linalg.norm(deq4_gpu)))
    print(f'  Q4_K: cos={cos4:.6f}, shape={q4_gpu.shape}')
    assert cos4 > 0.99

    # 4. Q4_K parity check vs faithful CPU quantize_row_q4_K_ref (ggml-quants.c)
    x_q4 = torch.randn(4, 512, device=device, dtype=torch.float32) * 0.25
    x_q4_np = x_q4.cpu().numpy()
    deq_q4_gpu = gguf.quants.dequantize(gpu_quantize_q4_k(x_q4), gguf.GGMLQuantizationType.Q4_K)
    xb_ref = x_q4_np.reshape(-1, 8, 32).astype(np.float32)
    deq_q4_ref = np.empty_like(xb_ref)
    for b in range(xb_ref.shape[0]):
        scales_b = np.zeros(8, dtype=np.float32)
        mins_b = np.zeros(8, dtype=np.float32)
        for j in range(8):
            xv = xb_ref[b, j]
            av_x = float(np.sqrt(np.mean(xv * xv)))
            wv = av_x + np.abs(xv)
            xmin = min(0.0, float(np.min(xv)))
            xmax = float(np.max(xv))
            if xmax != xmin:
                sum_w = float(np.sum(wv))
                sum_x = float(np.sum(wv * xv))
                best_s = (xmax - xmin) / 15.0
                l0 = np.clip(np.rint((15.0 / (xmax - xmin)) * (xv - xmin)), 0.0, 15.0)
                best_err = float(np.sum(wv * (best_s * l0 + xmin - xv) ** 2))
                best_m = xmin
                for is_ in range(21):
                    isc = (-1.0 + 0.1 * is_ + 15.0) / (xmax - best_m)
                    laux = np.clip(np.rint(isc * (xv - best_m)), 0.0, 15.0)
                    sl = float(np.sum(wv * laux))
                    sl2 = float(np.sum(wv * laux * laux))
                    sxl = float(np.sum(wv * laux * xv))
                    det = sum_w * sl2 - sl * sl
                    if det > 0.0:
                        ts = (sum_w * sxl - sum_x * sl) / det
                        tm = (sl2 * sum_x - sl * sxl) / det
                        if tm > 0.0:
                            tm = 0.0
                            ts = sxl / sl2
                        err = float(np.sum(wv * (ts * laux + tm - xv) ** 2))
                        if err < best_err:
                            best_err = err
                            best_s = ts
                            best_m = tm
                scales_b[j] = best_s
                mins_b[j] = -best_m
        ms, mm = float(np.max(scales_b)), float(np.max(mins_b))
        sc_b = np.clip(np.rint(scales_b * (63.0 / ms if ms > 0 else 0.0)), 0, 63)
        m_b = np.clip(np.rint(mins_b * (63.0 / mm if mm > 0 else 0.0)), 0, 63)
        df = np.float16(ms / 63.0).astype(np.float32)
        dmf = np.float16(mm / 63.0).astype(np.float32)
        es = (df * sc_b)[:, None]
        em = (dmf * m_b)[:, None]
        qb = np.clip(np.rint(np.where(es > 0, (xb_ref[b] + em) / np.where(es > 0, es, 1.0), 0.0)), 0, 15)
        deq_q4_ref[b] = es * qb - em
    deq_q4_ref = deq_q4_ref.reshape(x_q4_np.shape)
    sqnr_g = 10.0 * np.log10(np.mean(x_q4_np ** 2) / np.mean((x_q4_np - deq_q4_gpu) ** 2))
    sqnr_r = 10.0 * np.log10(np.mean(x_q4_np ** 2) / np.mean((x_q4_np - deq_q4_ref) ** 2))
    print(f'  Q4_K vs ref: gpu={sqnr_g:.4f}dB, ref={sqnr_r:.4f}dB (Δ={sqnr_g - sqnr_r:+.4f}dB)')
    assert abs(sqnr_g - sqnr_r) < 0.02

    # 5. Q4_K regression on constant negative, zero, positive, and mixed sub-blocks
    neg_const = torch.full((1, 256), -1.0, device=device, dtype=torch.float32)
    deq_neg = gguf.quants.dequantize(gpu_quantize_q4_k(neg_const), gguf.GGMLQuantizationType.Q4_K)
    print(f'  Q4_K neg-const: min={deq_neg.min():.6f}, max={deq_neg.max():.6f}')
    assert np.allclose(deq_neg, -1.0, atol=1e-2), f'Negative constant Q4_K failed: {deq_neg[:8]}'

    zero_const = torch.zeros((1, 256), device=device, dtype=torch.float32)
    deq_zero = gguf.quants.dequantize(gpu_quantize_q4_k(zero_const), gguf.GGMLQuantizationType.Q4_K)
    assert np.all(deq_zero == 0.0), f'Zero constant Q4_K failed: {deq_zero[:8]}'

    pos_const = torch.full((1, 256), 1.0, device=device, dtype=torch.float32)
    deq_pos = gguf.quants.dequantize(gpu_quantize_q4_k(pos_const), gguf.GGMLQuantizationType.Q4_K)
    assert np.allclose(deq_pos, 1.0, atol=1e-2), f'Positive constant Q4_K failed: {deq_pos[:8]}'

    mixed_subblocks = torch.cat([
        torch.full((1, 32), -1.0, device=device),
        torch.zeros((1, 32), device=device),
        torch.full((1, 32), 1.0, device=device),
        torch.full((1, 32), -0.25, device=device),
        torch.full((1, 32), 0.5, device=device),
        torch.full((1, 32), -2.0, device=device),
        torch.randn((1, 32), device=device) * 0.3,
        torch.full((1, 32), -0.05, device=device),
    ], dim=1)
    deq_mixed = gguf.quants.dequantize(gpu_quantize_q4_k(mixed_subblocks), gguf.GGMLQuantizationType.Q4_K)
    for sb_idx, expected_val in [(0, -1.0), (1, 0.0), (2, 1.0), (3, -0.25), (4, 0.5), (5, -2.0), (7, -0.05)]:
        sl = deq_mixed[0, sb_idx * 32 : (sb_idx + 1) * 32]
        assert np.allclose(sl, expected_val, atol=3e-2), (
            f'Mixed Q4_K sub-block {sb_idx} expected {expected_val}, got [{sl.min()}, {sl.max()}]'
        )

    # 5. BF16 packing on non-contiguous transposed LoRA tensor (no torch.uint16 required)
    bf16_t = torch.randn((2048, 64), dtype=torch.bfloat16).transpose(0, 1)
    bf16_arr, bf16_qt = _gpu_quantize_tensor(bf16_t, gguf.GGMLQuantizationType.BF16, device)
    assert bf16_qt == gguf.GGMLQuantizationType.BF16
    deq_bf16 = gguf.quants.dequantize(bf16_arr, gguf.GGMLQuantizationType.BF16)
    assert np.array_equal(deq_bf16, bf16_t.float().cpu().numpy())

    # 7. Output path safety checks (.pt, .PTH, .pth, explicit & post-template collision guard)
    for suf in ('.pt', '.PTH', '.pth'):
        inp = Path(f'/tmp/rwkv_dummy_checkpoint{suf}')
        out = _resolve_output_path(inp, None, 'q4_k_m')
        assert out == Path('/tmp/rwkv_dummy_checkpoint-q4_k_m.gguf') and out != inp
    try:
        _resolve_output_path(Path('/tmp/rwkv_dummy_checkpoint.pt'), Path('/tmp/rwkv_dummy_checkpoint.pt'), 'q4_k_m')
    except ValueError:
        pass
    else:
        raise AssertionError('Expected ValueError when --outfile equals input checkpoint')

    with tempfile.TemporaryDirectory() as td:
        sentinel = b'ORIGINAL_WEIGHTS_SENTINEL'
        for tmpl_str, expected_name in [
            ('checkpoint-{FTYPE}.pth', 'checkpoint-Q4_K_M.pth'),
            ('checkpoint-{ftype}.pth', 'checkpoint-q4_k_m.pth'),
        ]:
            inp_file = Path(td) / expected_name
            inp_file.write_bytes(sentinel)
            template_out = Path(td) / tmpl_str
            resolved_before = _resolve_output_path(inp_file, template_out, 'q4_k_m')
            expanded_after = resolved_before.parent / gguf.fill_templated_filename(resolved_before.name, 'Q4_K_M')
            try:
                _assert_not_same_file(inp_file, expanded_after)
            except ValueError:
                pass
            else:
                raise AssertionError(f'Expected ValueError when expanded template {tmpl_str} points to {inp_file}')
            assert inp_file.read_bytes() == sentinel, 'Input checkpoint content mutated on collision!'

    print('[SelfTest] PASSED!')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='GPU-parallel RWKV .pth -> GGUF quantizer')
    parser.add_argument('model', type=Path, nargs='?', help='Path to RWKV .pth file')
    parser.add_argument('vocab', type=Path, nargs='?', help='Path to rwkv_vocab_v20230424.txt')
    parser.add_argument('--outfile', type=Path, default=None)
    parser.add_argument(
        '--outtype',
        type=str,
        choices=['f32', 'f16', 'bf16', 'q8_0', 'q6_k', 'q4_k_m', 'tq1_0', 'tq2_0', 'auto'],
        default='q4_k_m',
    )
    parser.add_argument('--gpus', type=int, default=None)
    parser.add_argument('--model-name', type=str, default=None)
    parser.add_argument('--use-temp-file', action='store_true')
    parser.add_argument('--verbose', action='store_true')
    parser.add_argument('--self-test', action='store_true')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)

    if args.self_test:
        run_self_test()
        return

    if args.model is None or args.vocab is None:
        raise SystemExit('model and vocab arguments are required unless --self-test is set')

    t0 = time.time()
    available_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    num_gpus = min(args.gpus, available_gpus) if args.gpus is not None else available_gpus
    if num_gpus == 0:
        raise RuntimeError('No CUDA/ROCm GPU detected.')

    ftype_map: dict[str, gguf.LlamaFileType] = {
        'f32': gguf.LlamaFileType.ALL_F32,
        'f16': gguf.LlamaFileType.MOSTLY_F16,
        'bf16': gguf.LlamaFileType.MOSTLY_BF16,
        'q8_0': gguf.LlamaFileType.MOSTLY_Q8_0,
        'q6_k': gguf.LlamaFileType.MOSTLY_Q6_K,
        'q4_k_m': gguf.LlamaFileType.MOSTLY_Q4_K_M,
        'tq1_0': gguf.LlamaFileType.MOSTLY_TQ1_0,
        'tq2_0': gguf.LlamaFileType.MOSTLY_TQ2_0,
        'auto': gguf.LlamaFileType.GUESSED,
    }

    fname_out = _resolve_output_path(args.model, args.outfile, args.outtype)
    fname_out.parent.mkdir(parents=True, exist_ok=True)

    print(f'[GGUF-GPU] Using {num_gpus} GPU(s), memory-mapping {args.model} ...')
    state_dict = torch.load(os.fspath(args.model), map_location='cpu', mmap=True)
    version, n_layer, n_head, n_embd, n_vocab = check_rwkv_info(state_dict)
    print(f'[GGUF-GPU] version={version}, n_layer={n_layer}, n_head={n_head}, n_embd={n_embd}, n_vocab={n_vocab}')

    hparams = {
        'num_hidden_layers': n_layer,
        'head_size': n_embd // n_head,
        'hidden_size': n_embd,
        'vocab_size': n_vocab,
        'layer_norm_epsilon': 1e-5,
        'intermediate_size': None,
    }
    if int(version) == 6:
        hparams['architectures'] = ['Rwkv6ForCausalLM']
        hparams['rescale_every'] = 6
    elif int(version) == 7:
        hparams['architectures'] = ['Rwkv7ForCausalLM']
        ld, li, lv, lg = get_v7_lora_rank(state_dict)
        hparams['lora_rank_decay'] = ld
        hparams['lora_rank_iclr'] = li
        hparams['lora_rank_value_residual_mix'] = lv
        hparams['lora_rank_gate'] = lg
    else:
        raise ValueError(f'Unsupported RWKV version: {version}')

    model_class = Model.from_model_architecture(hparams['architectures'][0])
    # Clear class-level lerp_weights cache in case of repeated calls.
    model_class.lerp_weights = {}
    model_instance = model_class(
        model_path=args.model,
        state_dict=state_dict,
        vocab_path=args.vocab,
        ftype=ftype_map[args.outtype],
        fname_out=fname_out,
        use_temp_file=args.use_temp_file,
        eager=False,
        hparams=hparams,
        model_name=args.model_name,
    )

    # Collect transformed tensors lazily in ordered list, then quantize across 8 GPUs.
    tensor_items: list[tuple[int, str, torch.Tensor, gguf.GGMLQuantizationType]] = []
    idx_counter = 0
    with torch.inference_mode():
        for name, data_torch in model_instance.get_tensors():
            if data_torch.dtype not in (torch.float16, torch.float32, torch.bfloat16):
                data_torch = data_torch.float()
            bid = None
            for part in name.split('.'):
                if part.isdecimal():
                    bid = int(part)
                    break
            for new_name, mod_tensor in model_instance.modify_tensors(data_torch, name, bid):
                n_dims = mod_tensor.ndim
                ncols = int(mod_tensor.shape[-1]) if n_dims >= 1 else 0
                qtype = _select_qtype(
                    model_instance,
                    name,
                    new_name,
                    bid,
                    n_dims,
                    n_layer,
                    ncols,
                    data_torch.dtype,
                )
                tensor_items.append((idx_counter, new_name, mod_tensor, qtype))
                idx_counter += 1

    # Load-balance across GPUs by tensor numel.
    indexed_sorted = sorted(tensor_items, key=lambda x: x[2].numel(), reverse=True)
    gpu_loads = [0] * num_gpus
    gpu_buckets: list[list[tuple[int, str, torch.Tensor, gguf.GGMLQuantizationType]]] = [[] for _ in range(num_gpus)]
    for item in indexed_sorted:
        gid = min(range(num_gpus), key=lambda i: gpu_loads[i])
        gpu_buckets[gid].append(item)
        gpu_loads[gid] += item[2].numel()

    def quant_bucket(gid: int, bucket: list[tuple[int, str, torch.Tensor, gguf.GGMLQuantizationType]]):
        device = f'cuda:{gid}'
        torch.cuda.set_device(gid)
        res = []
        for idx, new_name, t, qtype in bucket:
            arr, actual_qtype = _gpu_quantize_tensor(t, qtype, device)
            res.append((idx, new_name, arr, actual_qtype))
        torch.cuda.synchronize(gid)
        return res

    t_q0 = time.time()
    results_by_idx: dict[int, tuple[str, np.ndarray, gguf.GGMLQuantizationType]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=num_gpus) as pool:
        futs = [pool.submit(quant_bucket, gid, b) for gid, b in enumerate(gpu_buckets) if b]
        for fut in concurrent.futures.as_completed(futs):
            for idx, new_name, arr, actual_qtype in fut.result():
                results_by_idx[idx] = (new_name, arr, actual_qtype)

    t_q1 = time.time()
    rss, hwm = _get_mem_mb()
    print(f'[GGUF-GPU] Quantized {len(results_by_idx)} tensors on {num_gpus} GPUs in {t_q1 - t_q0:.2f}s (host RSS={rss:.0f} MB, HWM={hwm:.0f} MB)')

    q_counts: dict[str, int] = {}
    for idx in range(len(results_by_idx)):
        new_name, arr, actual_qtype = results_by_idx[idx]
        q_counts[actual_qtype.name] = q_counts.get(actual_qtype.name, 0) + 1
        model_instance.gguf_writer.add_tensor(new_name, arr, raw_dtype=actual_qtype)

    model_instance.prepare_metadata(vocab_only=False)
    _assert_not_same_file(args.model, model_instance.fname_out)
    model_instance.fname_out.parent.mkdir(parents=True, exist_ok=True)
    model_instance.gguf_writer.write_header_to_file(path=model_instance.fname_out)
    model_instance.gguf_writer.write_kv_data_to_file()
    model_instance.gguf_writer.write_tensors_to_file(progress=True)
    model_instance.gguf_writer.close()

    rss, hwm = _get_mem_mb()
    size_gb = model_instance.fname_out.stat().st_size / (1024 ** 3)
    print(f'[GGUF-GPU] Wrote {model_instance.fname_out} ({size_gb:.2f} GB) in {time.time() - t0:.2f}s | counts={q_counts} | peak HWM={hwm:.0f} MB')


if __name__ == '__main__':
    main()

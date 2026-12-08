#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified quantization pipeline driver driven by converter/quant_matrix.toml.
Runs MI250-capable jobs (CoreML GPU quantization + chunked .mlpackage export,
GGUF GPU quantization, WebRWKV FP16 safetensors) and prints external-SDK notes
plus the final Mac compile.sh command.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import tomllib
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Run RWKV7 quantization pipeline from quant_matrix.toml')
    parser.add_argument('--config', type=Path, default=SCRIPT_DIR / 'quant_matrix.toml')
    parser.add_argument('--size', choices=['1.5b', '2.9b', '7.2b', '13.3b'], required=True)
    parser.add_argument('--model', type=Path, required=True, help='Input RWKV .pth checkpoint')
    parser.add_argument('--out-dir', type=Path, required=True, help='Output directory for converted artifacts')
    parser.add_argument('--backends', type=str, default='coreml,llamacpp', help='Comma-separated backends or "all"')
    parser.add_argument('--gpus', type=int, default=None, help='Override GPU count from TOML')
    parser.add_argument('--kmeans-group-batch', type=int, default=None, help='Override CoreML K-means group batch size per GPU')
    parser.add_argument('--vocab', type=Path, default=None, help='Override vocab file path')
    parser.add_argument('--dry-run', action='store_true')
    return parser.parse_args()


def _run_cmd(cmd: list[str], cwd: Path, dry_run: bool) -> None:
    print('>>>', ' '.join(cmd), flush=True)
    if dry_run:
        return
    t0 = time.time()
    subprocess.run(cmd, cwd=str(cwd), check=True)
    print(f'<<< Done in {time.time() - t0:.2f}s\n', flush=True)


def main() -> None:
    args = parse_args()
    config_path = args.config.expanduser().resolve()
    model_path = args.model.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()

    with config_path.open('rb') as f:
        cfg = tomllib.load(f)

    meta = cfg['meta']
    model_cfg = cfg['models'][args.size]
    gpus = args.gpus if args.gpus is not None else int(meta.get('default_gpus', 8))
    vocab = (
        args.vocab.expanduser().resolve()
        if args.vocab is not None
        else (REPO_ROOT / meta['default_vocab']).resolve()
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.backends.strip().lower() == 'all':
        selected = [k for k in model_cfg.keys() if isinstance(model_cfg[k], dict)]
    else:
        selected = [b.strip() for b in args.backends.split(',') if b.strip()]

    stem = model_path.stem
    coreml_out_subdirs: list[Path] = []

    for backend in selected:
        if backend not in model_cfg:
            raise KeyError(f'Backend {backend!r} not configured for size {args.size}')
        bcfg = model_cfg[backend]
        runner = bcfg.get('runner', 'external')

        if backend == 'coreml':
            coreml_parent = out_dir / 'coreml'
            coreml_parent.mkdir(parents=True, exist_ok=True)
            recipe = bcfg['recipe']
            recipe_flag = f'--{recipe}'
            cmd = [
                sys.executable,
                str(SCRIPT_DIR / 'rwkv-coreml' / 'convert_rwkv_to_coreml_gpu.py'),
                str(model_path),
                recipe_flag,
                '--chunks', str(bcfg['chunks']),
                '--state-mode', str(bcfg['state_mode']),
                '--decode-compute-units', str(bcfg['decode_compute_units']),
                '--prefill-compute-units', str(bcfg['prefill_compute_units']),
                '--kmeans-iters', str(bcfg.get('kmeans_iters', 25)),
                '--gpus', str(gpus),
                '--output-dir', str(coreml_parent),
            ]
            if args.kmeans_group_batch is not None:
                cmd.extend(['--kmeans-group-batch', str(args.kmeans_group_batch)])
            _run_cmd(cmd, SCRIPT_DIR / 'rwkv-coreml', args.dry_run)
            coreml_out_subdirs.append(coreml_parent)

        elif backend == 'llamacpp':
            gguf_dir = out_dir / 'llamacpp'
            gguf_dir.mkdir(parents=True, exist_ok=True)
            outtype = bcfg['outtype']
            outfile = gguf_dir / f'{stem}-{outtype.upper()}.gguf'
            cmd = [
                sys.executable,
                str(SCRIPT_DIR / 'convert_rwkv_pth_to_gguf_gpu.py'),
                str(model_path),
                str(vocab),
                '--outtype', outtype,
                '--outfile', str(outfile),
                '--gpus', str(gpus),
            ]
            _run_cmd(cmd, SCRIPT_DIR, args.dry_run)

        elif backend == 'webrwkv':
            st_dir = out_dir / 'webrwkv'
            st_dir.mkdir(parents=True, exist_ok=True)
            outfile = st_dir / f'{stem}-fp16.st'
            cmd = [
                sys.executable,
                str(SCRIPT_DIR / 'convert_rwkv_to_safetensors.py'),
                '--input', str(model_path),
                '--output', str(outfile),
            ]
            _run_cmd(cmd, SCRIPT_DIR, args.dry_run)
            print(f'[Note] WebRWKV intermediate FP16 safetensors written to {outfile}. Target runtime quant: {bcfg.get("target_quant")}.')

        else:
            print(
                f'[Skip: {backend}] runner={runner}, quant={bcfg.get("quantization")} — {bcfg.get("notes", "external SDK required")}'
            )

    if coreml_out_subdirs:
        print('=== Next Step on 16GB Mac (compile .mlpackage -> .mlmodelc) ===')
        print(f'1. rsync -avP <remote_host>:{coreml_out_subdirs[0]}/ ./coreml_packages/')
        print('2. For the exported subdirectory: ./converter/rwkv-coreml/compile.sh ./coreml_packages/<model_dir>')


if __name__ == '__main__':
    main()

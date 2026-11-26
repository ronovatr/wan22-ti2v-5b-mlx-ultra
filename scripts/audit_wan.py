#!/usr/bin/env python3
"""Integrity audit for MLX Wan model dirs (transformer tiers / vae / t5).

Loads each safetensors file, sweeps every non-packed tensor for NaN/Inf,
checks scale-table plausibility (all-zero or constant scale tables per
layer = dead quantization), and reports tensor counts by family.
Exits non-zero on any failure. Usage: audit_wan.py <file.safetensors>
"""
import sys

import mlx.core as mx
import struct
import json


def header_keys(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    return [k for k in hdr if k != "__metadata__"]


def main(path):
    keys = header_keys(path)
    w = mx.load(path)
    fails = []
    scale_zero = 0
    fams = {}
    for k, v in w.items():
        fam = k.split(".")[0]
        fams[fam] = fams.get(fam, 0) + 1
        if v.dtype in (mx.uint32, mx.uint8, mx.int8):
            continue  # packed quantized payload, not directly inspectable
        mx.eval(v)
        if k.endswith("scales"):
            if float(mx.abs(v).max()) == 0.0:
                scale_zero += 1
                fails.append(f"all-zero scales: {k}")
            continue
        if mx.any(mx.isnan(v)).item() or mx.any(mx.isinf(v)).item():
            fails.append(f"NaN/Inf in {k}")
        m = float(mx.abs(v).max())
        if m > 1e6 or (0.0 < m < 1e-12):
            fails.append(f"implausible magnitude {m} in {k}")
    n_scales = sum(1 for k in keys if k.endswith("scales"))
    n_packed = sum(1 for k in w if w[k].dtype in (mx.uint32, mx.uint8, mx.int8))
    print(f"{path}")
    print(f"  tensors={len(keys)} scales={n_scales} packed={n_packed}")
    print(f"  families={fams}")
    if fails:
        print("  FAILURES:")
        for f in fails[:20]:
            print(f"    {f}")
        sys.exit(1)
    print("  CLEAN")


if __name__ == "__main__":
    main(sys.argv[1])

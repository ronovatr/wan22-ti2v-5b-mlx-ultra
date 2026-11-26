#!/usr/bin/env python3
"""Patch utils.load_wan_model to support per-layer mixed-bit layer_bits quantization.

When config.json["quantization"] includes "layer_bits" (mapping layer path -> bits,
omitting layers kept in bf16), quantizes each bit bucket cleanly while preserving
full backward compatibility for uniform quantization configs. Idempotent.
"""
from pathlib import Path as _Path
import mlx_video.models.wan_2.utils as _wan_utils
P = str(_Path(_wan_utils.__file__))
s = open(P).read()

OLD = """    if quantization:
        from mlx_video.models.wan_2.convert import _quantize_predicate

        nn.quantize(
            model,
            group_size=quantization["group_size"],
            bits=quantization["bits"],
            class_predicate=lambda path, m: _quantize_predicate(path, m),
        )"""

NEW = """    if quantization:
        from mlx_video.models.wan_2.convert import _quantize_predicate

        _lb = quantization.get("layer_bits")
        if _lb:
            _gs = int(quantization["group_size"])
            for _b in sorted(set(int(v) for v in _lb.values())):
                _targets = {k for k, v in _lb.items() if int(v) == _b}
                nn.quantize(
                    model,
                    group_size=_gs,
                    bits=_b,
                    class_predicate=lambda path, m, _t=_targets: path in _t,
                )
        else:
            nn.quantize(
                model,
                group_size=quantization["group_size"],
                bits=quantization["bits"],
                class_predicate=lambda path, m: _quantize_predicate(path, m),
            )"""

if "layer_bits" in s and "_targets = {k for k, v in _lb.items()" in s and "load_wan_model" in s:
    # Check specifically that load_wan_model already has layer_bits (t5 loader also uses _lb)
    if "class_predicate=lambda path, m, _t=_targets: path in _t" in s:
        print("OK: utils.load_wan_model already patched (no-op)")
        raise SystemExit(0)

assert s.count(OLD) == 1, f"expected 1 anchor match in {P}, found {s.count(OLD)}"
open(P, "w").write(s.replace(OLD, NEW))
print(f"Patched {P}: load_wan_model mixed-bit layer_bits active")

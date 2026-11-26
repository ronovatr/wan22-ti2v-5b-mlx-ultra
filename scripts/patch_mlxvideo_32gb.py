#!/usr/bin/env python3
"""Re-apply the two 32-GB-machine patches to an installed mlx-video.

1. utils.load_t5_encoder: keep bf16 T5 weights instead of upcasting all
   weights to fp32 (11 GB bf16 source + 22.7 GB fp32 materialization cannot
   fit 32 GB; the encoder already computes QK^T/softmax in fp32 internally).
2. generate.generate_video: --save-latents — dump latents and exit before
   VAE decode so decoding runs in a separate process with a clean allocator.

Idempotent: skips any patch already present. Fails loudly on drifted
anchors rather than writing a half-patched file.
"""
import sys

from pathlib import Path as _Path
import mlx_video.models.wan_2.utils as _wan_utils
BASE = str(_Path(_wan_utils.__file__).parent) + "/"


def apply(path, replacements):
    s = open(path).read()
    changed = False
    for marker, old, new in replacements:
        if marker in s:
            print(f"  {path.split('/')[-1]}: already patched ({marker[:40]})")
            continue
        n = s.count(old)
        assert n == 1, f"{path}: anchor for {marker[:40]!r} matched {n} times"
        s = s.replace(old, new)
        changed = True
    if changed:
        open(path, "w").write(s)
        print(f"  {path.split('/')[-1]}: patched")


# --- 1. T5 loader: bf16 stays bf16 ---
UTILS = BASE + "utils.py"
apply(
    UTILS,
    [
        (
            "PATCH (hermes, 2026-11-22): keep bf16 T5 weights",
            "    weights = mx.load(str(model_path))\n"
            "    weights = {k: v.astype(mx.float32) for k, v in weights.items()}\n"
            "    encoder.load_weights",
            "    weights = mx.load(str(model_path))\n"
            "    # PATCH (hermes, 2026-11-22): keep bf16 T5 weights as-is. The encoder\n"
            "    # computes QK^T and softmax in float32 internally (text_encoder.py),\n"
            "    # so a global fp32 upcast is redundant and its 2x materialization\n"
            "    # (11+23 GB) cannot fit a 32 GB machine. Only upcast other dtypes.\n"
            "    if any(w.dtype not in (mx.float32, mx.bfloat16) for w in weights.values()):\n"
            "        weights = {k: v.astype(mx.float32) for k, v in weights.items()}\n"
            "    encoder.load_weights",
        )
    ],
)

# --- 2. generate.py: --save-latents exit before VAE decode ---
GEN = BASE + "generate.py"
apply(
    GEN,
    [
        (
            "save_latents: str | None = None",
            "    debug_latents: bool = False,\n)",
            "    debug_latents: bool = False,\n    save_latents: str | None = None,\n)",
        ),
        (
            "PATCH (hermes, 2026-11-22): dump latents",
            "    # Free transformer models and text embeddings\n    if is_dual:",
            "    # PATCH (hermes, 2026-11-22): dump latents and exit before VAE decode.\n"
            "    # Lets the decode run in a separate process with a clean allocator:\n"
            "    # in-process T5 (11 GB) + transformer (4 GB) high-water plus the fp32\n"
            "    # VAE decode pages to swap on 32 GB machines at 720p/81f.\n"
            "    if save_latents is not None:\n"
            "        np.savez(\n"
            "            save_latents,\n"
            "            latents=np.array(latents),\n"
            "            num_frames=num_frames,\n"
            "            fps=config.sample_fps,\n"
            "            height=height,\n"
            "            width=width,\n"
            "            trim_first_frames=trim_first_frames,\n"
            "        )\n"
            '        print(f"\\n{Colors.GREEN}Latents saved to {save_latents}{Colors.RESET}")\n'
            "        return\n\n"
            "    # Free transformer models and text embeddings\n    if is_dual:",
        ),
        (
            '"--save-latents"',
            "    args = parser.parse_args()\n",
            '    parser.add_argument(\n'
            '        "--save-latents",\n'
            "        type=str,\n"
            "        default=None,\n"
            '        help="Save latents to .npz and exit before VAE decode '
            "(decode in a \"\n"
            '        "separate process via vae_decode.py)",\n'
            "    )\n\n"
            "    args = parser.parse_args()\n",
        ),
        (
            "save_latents=args.save_latents",
            "        debug_latents=args.debug_latents,\n    )",
            "        debug_latents=args.debug_latents,\n        save_latents=args.save_latents,\n    )",
        ),
        (
            "re-seed after model loading",
            "    # Generate initial noise\n    noise = mx.random.normal(target_shape)",
            "    # Generate initial noise (re-seed after model loading so quantized\n"
            "    # nn.quantize calls cannot shift MLX PRNG state relative to bf16)\n"
            "    mx.random.seed(seed)\n"
            "    noise = mx.random.normal(target_shape)",
        ),
    ],
)

print("done")

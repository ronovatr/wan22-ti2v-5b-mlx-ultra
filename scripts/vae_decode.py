#!/usr/bin/env python3
"""Standalone Wan2.2 VAE decoder for latents dumped by generate.py
--save-latents (run after the sampler process has exited, so the MLX
allocator high-water of T5+transformer never coexists with the fp32
VAE decode). Mirrors generate.py's decode block exactly.

Usage:
  vae_decode.py --model-dir <mlx_model_dir> --latents <file.npz> \
      --output <out.mp4> [--tiling auto]
"""
import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", required=True)
    p.add_argument("--latents", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--tiling", default="auto")
    args = p.parse_args()

    from mlx_video.models.wan_2.config import WanModelConfig
    from mlx_video.models.wan_2.utils import load_vae_decoder
    from mlx_video.models.wan_2.vae22 import denormalize_latents
    from mlx_video.models.ltx_2.video_vae.tiling import TilingConfig
    from mlx_video.models.wan_2.postprocess import save_video

    model_dir = Path(args.model_dir)
    with open(model_dir / "config.json") as f:
        config_dict = json.load(f)
    for key in ("patch_size", "vae_stride", "window_size", "sample_guide_scale"):
        if key in config_dict and isinstance(config_dict[key], list):
            config_dict[key] = tuple(config_dict[key])
    config = WanModelConfig(
        **{
            k: v
            for k, v in config_dict.items()
            if k in WanModelConfig.__dataclass_fields__
        }
    )

    d = np.load(args.latents)
    latents = mx.array(d["latents"])  # [C, T_lat, H_lat, W_lat]
    num_frames = int(d["num_frames"])
    fps = int(d["fps"])
    height = int(d["height"])
    width = int(d["width"])
    trim = int(d["trim_first_frames"])

    print(f"latents {latents.shape} -> {width}x{height} {num_frames}f @ {fps}fps")

    vae = load_vae_decoder(model_dir / "vae.safetensors", config)

    if args.tiling == "auto":
        tiling_config = TilingConfig.auto(height, width, num_frames)
    elif args.tiling == "aggressive":
        tiling_config = TilingConfig.aggressive()
    elif args.tiling == "none":
        tiling_config = None
    else:
        raise SystemExit(f"unknown tiling mode {args.tiling}")

    # [C, T, H, W] -> [1, T, H, W, C] channels-last for Wan2.2 VAE
    z = latents.transpose(1, 2, 3, 0)[None]
    z = denormalize_latents(z)
    if tiling_config is not None:
        video = vae.decode_tiled(z, tiling_config)
    else:
        video = vae(z)
    mx.eval(video)

    video = np.array(video[0])  # [T', H', W', 3]
    video = (video + 1.0) / 2.0
    video = np.clip(video * 255.0, 0, 255).astype(np.uint8)
    if trim > 0:
        video = video[trim * 4 :]
        print(f"trimmed first {trim * 4} frames ({video.shape[0]} remaining)")
    save_video(video, args.output, fps=fps)
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()

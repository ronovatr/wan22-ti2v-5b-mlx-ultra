#!/usr/bin/env python3
"""Accuracy + performance benchmark for Wan 2.2 UMT5-XXL T5 quantizations.

Evaluates:
  A. 6-prompt direct context + downstream bf16 DiT noise-prediction & CFG drift
  B. 16-prompt unseen robustness sweep (mean/median rel_rms, spikes > 0.2)
across bf16, legacy g64 RTN, full-rank -max, pre-QAT ultra base, and
Option C EfficientQAT -ultra builds.
"""
import argparse
import gc
import json
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

EVAL_PROMPTS = [
    "The subject begins to move naturally, warm sunlight, shallow depth of field, cinematic",
    "A red apple on a wooden table, the camera slowly orbits around it, studio lighting",
    "Waves crash against a rocky shore at sunset, golden light, slow motion, 4k",
    "A cat walks across a sunlit room, dust motes floating, handheld camera feel",
    "An elderly artisan hand-paints delicate cobalt flowers onto white porcelain in a sunlit Kyoto workshop, shallow depth of field, slow rack focus.",
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走",
]

PROMPTS16 = list(EVAL_PROMPTS) + [
    "A vintage steam locomotive crossing a stone viaduct in autumn mist, plumes of white steam trailing across russet pine slopes, smooth aerial drone pan, natural overcast daylight.",
    "Soft studio chiaroscuro over a ceramic vase holding wilted white peonies on weathered oak, linen drapes stirring gently in an unseen breeze, medium format film look.",
    "High-speed close-up of dark ink blooming inside clear aquarium water like storm clouds, backlit porcelain white backdrop, silky fluid turbulence, razor-sharp edges.",
    "俯拍视角下，一叶木舟划破清晨静谧的漓江薄雾，远处喀斯特山峰层峦叠嶂，水面波纹缓缓散开，中国水墨意境与写实光影结合。",
    "A golden retriever runs along a sandy beach at sunset, splashes of glowing orange water, slow motion tracking shot",
    "Close-up of raindrops trickling down a blurred coffee shop window at night, warm bokeh street lights outside",
    "An old sailing ship cuts through misty arctic waters past towering blue icebergs, moody overcast sky, wide cinematic shot",
    "A chef slices fresh salmon sashimi with a sharp Damascus knife on a cedar cutting board, studio macro lighting",
    "Timelapse of milky way stars rotating slowly above jagged desert rock formations, crisp astrophotography",
    "Two dancers spin gracefully under a single dramatic spotlight in a dark theater, dust particles glittering in the beam",
]


def load_cfg(bf16_dir: Path):
    from mlx_video.models.wan_2.config import WanModelConfig

    d = json.load(open(bf16_dir / "config.json"))
    d.pop("quantization", None)
    for key in ("patch_size", "vae_stride", "window_size", "sample_guide_scale"):
        if key in d and isinstance(d[key], list):
            d[key] = tuple(d[key])
    return WanModelConfig(
        **{k: v for k, v in d.items() if k in WanModelConfig.__dataclass_fields__}
    )


def stats(q: np.ndarray, r: np.ndarray):
    d = q - r
    mse = float(np.mean(d * d))
    rel = float(np.sqrt(mse) / (r.std() + 1e-12))
    ncc = float(np.mean((q - q.mean()) * (r - r.mean())) / (q.std() * r.std() + 1e-12))
    m_shift = float(np.linalg.norm(q.mean(axis=0) - r.mean(axis=0)) / (np.linalg.norm(r.mean(axis=0)) + 1e-12))
    return rel, mse, ncc, m_shift


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="./models")
    args = ap.parse_args()

    mx.set_cache_limit(2 * 1024**3)
    base = Path(args.base)
    bf16_dir = base / "Wan2.2-TI2V-5B-MLX-bf16"
    cfg = load_cfg(bf16_dir)

    from transformers import AutoTokenizer
    from mlx_video.models.wan_2.utils import encode_text, load_t5_encoder, load_wan_model

    tok = AutoTokenizer.from_pretrained("google/umt5-xxl")

    disk_candidates = [
        ("bf16", bf16_dir / "t5_encoder.safetensors"),
        ("q4embed", base / "t5_encoder_q4embed.safetensors"),
        ("q4max", base / "t5_encoder_q4max.safetensors"),
        ("q4u_base", base / "t5_encoder_q4ultra_base.safetensors"),
        ("q4ultra", base / "t5_encoder_q4ultra.safetensors"),
        ("q6max", base / "t5_encoder_q6max.safetensors"),
        ("q6u_base", base / "t5_encoder_q6ultra_base.safetensors"),
        ("q6ultra", base / "t5_encoder_q6ultra.safetensors"),
        ("q8embed", base / "t5_encoder_q8embed.safetensors"),
        ("q8linear", base / "t5_encoder_q8linear.safetensors"),
        ("q8max", base / "t5_encoder_q8max.safetensors"),
        ("q8ultra", base / "t5_encoder_q8ultra.safetensors"),
    ]
    disk_candidates = [(n, p) for n, p in disk_candidates if p.exists()]

    perf = {}
    contexts16 = {}
    order = []

    for name, path in disk_candidates:
        size_gib = path.stat().st_size / 2**30
        t0 = time.perf_counter()
        enc = load_t5_encoder(path, cfg)
        load_s = time.perf_counter() - t0

        _w = encode_text(enc, tok, "warmup prompt", cfg.text_len)
        mx.eval(_w)
        del _w

        t0 = time.perf_counter()
        cs = []
        for idx, pr in enumerate(PROMPTS16):
            if idx == len(EVAL_PROMPTS):
                enc6_s = time.perf_counter() - t0
            c = encode_text(enc, tok, pr, cfg.text_len)
            mx.eval(c)
            cs.append(np.array(c.astype(mx.float32)))

        perf[name] = (size_gib, load_s, enc6_s)
        contexts16[name] = cs
        order.append(name)
        print(f"[T5 {name:10s}] size={size_gib:5.2f} GiB | load={load_s:5.2f}s | enc_6p={enc6_s:5.2f}s ({enc6_s/len(EVAL_PROMPTS):.3f}s/p)", flush=True)
        del enc
        gc.collect()
        mx.clear_cache()

    ref16 = contexts16["bf16"]
    ref6 = ref16[: len(EVAL_PROMPTS)]

    print("\n[DiT] Loading bf16 DiT for downstream conditioning drift...", flush=True)
    model = load_wan_model(bf16_dir / "model.safetensors", cfg, None)
    mx.random.seed(0)
    x = mx.random.normal((48, 4, 30, 52))
    mx.eval(x)
    t_batch = mx.array([500.0])
    rcs = model.prepare_rope([(4, 15, 26)])
    mx.eval(rcs)

    def dit_pred(ctx_np: np.ndarray) -> np.ndarray:
        ctx = mx.array(ctx_np).astype(mx.bfloat16)
        emb = model.embed_text([ctx])
        kv = model.prepare_cross_kv(emb[0:1])
        pred = model([x], t=t_batch, context=emb[0:1], seq_len=1560, cross_kv_caches=kv, y=None, rope_cos_sin=rcs)
        out = np.array(pred[0].astype(mx.float32))
        del ctx, emb, kv, pred
        mx.clear_cache()
        return out

    ref_dit = [dit_pred(c) for c in ref6]
    ref_uncond = ref_dit[-1]
    ref_cfg = [ref_uncond + 5.0 * (ref_dit[i] - ref_uncond) for i in range(4)]

    print("\n=== T5 ACCURACY, 16-PROMPT ROBUSTNESS & DOWNSTREAM DiT DRIFT (vs bf16) ===")
    hdr = (
        f"{'variant':>10} {'GiB':>5} {'load_s':>6} {'enc_s':>6} | "
        f"{'6p_rel':>6} {'6p_ncc':>6} {'m_sh':>6} | "
        f"{'16p_mn':>6} {'16p_md':>6} {'16ncc':>6} {'spk':>3} | "
        f"{'dit_rel':>7} {'cfg_rel':>7} {'cfg_ncc':>7}"
    )
    print(hdr)
    print("-" * len(hdr))

    results = {}
    for name in order:
        size_gib, load_s, enc6_s = perf[name]
        if name == "bf16":
            print(
                f"{name:>10} {size_gib:5.2f} {load_s:6.2f} {enc6_s:6.2f} | "
                f"{0.0:6.4f} {1.0:6.4f} {0.0:6.4f} | "
                f"{0.0:6.4f} {0.0:6.4f} {1.0:6.4f} {0:3d} | "
                f"{0.0:7.4f} {0.0:7.4f} {1.0:7.4f}"
            )
            continue

        cs16 = contexts16[name]
        cs6 = cs16[: len(EVAL_PROMPTS)]

        r16, n16 = [], []
        for q, r in zip(cs16, ref16):
            rel, _, ncc, _ = stats(q, r)
            r16.append(rel); n16.append(ncc)
        spikes = sum(1 for v in r16 if v > 0.2)

        c_rels, c_mses, c_nccs, c_msh = [], [], [], []
        for q, r in zip(cs6, ref6):
            rel, mse, ncc, msh = stats(q, r)
            c_rels.append(rel); c_mses.append(mse); c_nccs.append(ncc); c_msh.append(msh)

        q_dit = [dit_pred(c) for c in cs6]
        q_uncond = q_dit[-1]
        d_rels, d_mses = [], []
        for i in range(5):
            rel, mse, _, _ = stats(q_dit[i], ref_dit[i])
            d_rels.append(rel); d_mses.append(mse)

        cfg_rels, cfg_mses, cfg_nccs = [], [], []
        for i in range(4):
            q_cfg = q_uncond + 5.0 * (q_dit[i] - q_uncond)
            rel, mse, ncc, _ = stats(q_cfg, ref_cfg[i])
            cfg_rels.append(rel); cfg_mses.append(mse); cfg_nccs.append(ncc)

        results[name] = {
            "ctx_mse": float(np.mean(c_mses)),
            "med16": float(np.median(r16)),
            "mn16": float(np.mean(r16)),
            "dit_mse": float(np.mean(d_mses)),
            "cfg_mse": float(np.mean(cfg_mses)),
            "m_shift": float(np.mean(c_msh)),
        }
        print(
            f"{name:>10} {size_gib:5.2f} {load_s:6.2f} {enc6_s:6.2f} | "
            f"{np.mean(c_rels):6.4f} {np.mean(c_nccs):6.4f} {np.mean(c_msh):6.4f} | "
            f"{np.mean(r16):6.4f} {np.median(r16):6.4f} {np.mean(n16):6.4f} {spikes:3d} | "
            f"{np.mean(d_rels):7.4f} {np.mean(cfg_rels):7.4f} {np.mean(cfg_nccs):7.4f}",
            flush=True,
        )

    print("\n=== KEY COMPARISONS ===")
    pairs = [
        ("q4ultra", "q4u_base"),
        ("q4ultra", "q4max"),
        ("q4ultra", "q4embed"),
        ("q6ultra", "q6u_base"),
        ("q6ultra", "q6max"),
        ("q6ultra", "q8linear"),
        ("q8ultra", "q8max"),
        ("q8ultra", "q8linear"),
    ]
    for a, b in pairs:
        if a in results and b in results:
            c_red = 100.0 * (1.0 - results[a]["ctx_mse"] / results[b]["ctx_mse"])
            m16_red = 100.0 * (1.0 - (results[a]["med16"] / results[b]["med16"]) ** 2)
            d_red = 100.0 * (1.0 - results[a]["dit_mse"] / results[b]["dit_mse"])
            g_red = 100.0 * (1.0 - results[a]["cfg_mse"] / results[b]["cfg_mse"])
            print(
                f"{a:>8} vs {b:<8}: 6p_MSE {c_red:+.1f}% | 16p_med_MSE {m16_red:+.1f}% | "
                f"dit_MSE {d_red:+.1f}% | cfg_MSE {g_red:+.1f}%"
            )


if __name__ == "__main__":
    main()

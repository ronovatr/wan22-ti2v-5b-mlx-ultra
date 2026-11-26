#!/usr/bin/env python3
"""Head-to-head parity benchmark: AWQ-lite vs RTN across q8, q6, q4 on Wan 2.2 TI2V-5B.

Runs two benchmarks against the bf16 reference:
  A) Exact parity_quant.py match (t=500, seed=0, 832x480x13f, single prompt, B=1)
  B) Held-out multi-prompt + multi-timestep CFG (t=[900, 600, 300, 100], gs=5.0)
     using prompts disjoint from AWQ calibration.
"""
import argparse
import gc
import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

PARITY_A_PROMPT = "The subject begins to move naturally, warm sunlight"
HELDOUT_B_PROMPTS = [
    "A medieval blacksmith hammering glowing steel on an anvil, sparks flying, dramatic chiaroscuro",
    "Snowflakes drifting gently over a quiet pine forest at dusk, soft blue hour light",
]
TIMESTEPS_B = [900.0, 600.0, 300.0, 100.0]


def load_config(model_dir: Path):
    from mlx_video.models.wan_2.config import WanModelConfig

    with open(model_dir / "config.json") as f:
        d = json.load(f)
    q = d.pop("quantization", None)
    for key in ("patch_size", "vae_stride", "window_size", "sample_guide_scale"):
        if key in d and isinstance(d[key], list):
            d[key] = tuple(d[key])
    cfg = WanModelConfig(
        **{k: v for k, v in d.items() if k in WanModelConfig.__dataclass_fields__}
    )
    return cfg, q


def metrics(pred: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    d = pred.astype(np.float64) - ref.astype(np.float64)
    ref_f = ref.astype(np.float64)
    pred_f = pred.astype(np.float64)
    mse = float(np.mean(d**2))
    rel_rms = float(np.sqrt(mse) / (ref_f.std() + 1e-12))
    max_abs = float(np.abs(d).max())
    ncc = float(
        np.mean((pred_f - pred_f.mean()) * (ref_f - ref_f.mean()))
        / (pred_f.std() * ref_f.std() + 1e-12)
    )
    return {"max_abs": max_abs, "mse": mse, "rel_rms": rel_rms, "ncc": ncc}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-dir", type=Path, default=Path("./models"))
    p.add_argument(
        "--models",
        nargs="+",
        default=["bf16", "q8", "q8-awq", "q6", "q6-awq", "q4", "q4-awq"],
    )
    args = p.parse_args()

    from transformers import AutoTokenizer
    from mlx_video.models.wan_2.utils import encode_text, load_t5_encoder, load_wan_model

    ref_dir = args.base_dir / "Wan2.2-TI2V-5B-MLX-bf16"
    cfg_ref, _ = load_config(ref_dir)

    print("Encoding benchmark prompts with bf16 T5...", flush=True)
    tok = AutoTokenizer.from_pretrained("google/umt5-xxl")
    t5 = load_t5_encoder(ref_dir / "t5_encoder.safetensors", cfg_ref)

    ctx_a = np.array(
        encode_text(t5, tok, PARITY_A_PROMPT, cfg_ref.text_len).astype(mx.float32)
    )
    ctx_b_cond = [
        np.array(encode_text(t5, tok, pr, cfg_ref.text_len).astype(mx.float32))
        for pr in HELDOUT_B_PROMPTS
    ]
    ctx_b_uncond = np.array(
        encode_text(t5, tok, cfg_ref.sample_neg_prompt, cfg_ref.text_len).astype(mx.float32)
    )
    del t5, tok
    gc.collect()
    mx.clear_cache()

    # Fixed latents matching parity_quant.py (832x480, 13f -> 48x4x30x52, seq_len=1560)
    mx.random.seed(0)
    x_a = mx.random.normal((48, 4, 30, 52))
    mx.eval(x_a)
    x_b = []
    for p_idx in range(len(HELDOUT_B_PROMPTS)):
        mx.random.seed(10 + p_idx)
        xb = mx.random.normal((48, 4, 30, 52))
        mx.eval(xb)
        x_b.append(xb)

    seq_len = 1560
    gs = 5.0
    results_a: dict[str, np.ndarray] = {}
    results_b_cond: dict[str, list[np.ndarray]] = {}
    results_b_cfg: dict[str, list[np.ndarray]] = {}

    for tag in args.models:
        mdir = args.base_dir / f"Wan2.2-TI2V-5B-MLX-{tag}"
        cfg, q = load_config(mdir)
        print(f"Running model {tag} (quant={q})...", flush=True)
        model = load_wan_model(mdir / "model.safetensors", cfg, q)

        f_grid = 4 // cfg.patch_size[0]
        h_grid = 30 // cfg.patch_size[1]
        w_grid = 52 // cfg.patch_size[2]

        # --- Benchmark A ---
        emb_a = model.embed_text([mx.array(ctx_a)])
        mx.eval(emb_a)
        ctx_a_emb = emb_a[0:1]
        kv_a = model.prepare_cross_kv(ctx_a_emb)
        rcs_a = model.prepare_rope([(f_grid, h_grid, w_grid)])
        mx.eval(kv_a, rcs_a)
        pred_a = model(
            [x_a],
            t=mx.array([500.0]),
            context=ctx_a_emb,
            seq_len=seq_len,
            cross_kv_caches=kv_a,
            y=None,
            rope_cos_sin=rcs_a,
        )
        mx.eval(pred_a[0])
        results_a[tag] = np.array(pred_a[0].astype(mx.float32))
        del emb_a, ctx_a_emb, kv_a, rcs_a, pred_a
        mx.clear_cache()

        # --- Benchmark B (held-out prompts x 4 timesteps, CFG B=2) ---
        rcs_b = model.prepare_rope([(f_grid, h_grid, w_grid), (f_grid, h_grid, w_grid)])
        mx.eval(rcs_b)
        b_cond_list = []
        b_cfg_list = []
        uncond_mx = mx.array(ctx_b_uncond)

        for p_idx, cond_np in enumerate(ctx_b_cond):
            emb_b = model.embed_text([mx.array(cond_np), uncond_mx])
            mx.eval(emb_b)
            ctx_cfg = mx.concatenate([emb_b[0:1], emb_b[1:2]], axis=0)
            kv_b = model.prepare_cross_kv(ctx_cfg)
            mx.eval(kv_b)
            xb = x_b[p_idx]
            for tv in TIMESTEPS_B:
                preds = model(
                    [xb, xb],
                    t=mx.array([tv, tv]),
                    context=ctx_cfg,
                    seq_len=seq_len,
                    cross_kv_caches=kv_b,
                    y=None,
                    rope_cos_sin=rcs_b,
                )
                pred_cond = preds[0]
                pred_uncond = preds[1]
                pred_cfg = pred_uncond + gs * (pred_cond - pred_uncond)
                mx.eval(pred_cond, pred_cfg)
                b_cond_list.append(np.array(pred_cond.astype(mx.float32)))
                b_cfg_list.append(np.array(pred_cfg.astype(mx.float32)))
                del preds, pred_cond, pred_uncond, pred_cfg
            del emb_b, ctx_cfg, kv_b
            mx.clear_cache()

        results_b_cond[tag] = b_cond_list
        results_b_cfg[tag] = b_cfg_list
        del model, rcs_b, uncond_mx
        gc.collect()
        mx.clear_cache()

    # --- Print Benchmark A Table ---
    ref_a = results_a["bf16"]
    print("\n=== Benchmark A: Exact parity_quant.py (t=500, 832x480x13f, B=1) ===")
    print(f"{'tier':>10} {'max_abs':>9} {'mse':>11} {'rel_rms':>9} {'ncc':>8}")
    stats_a = {}
    for tag in args.models:
        if tag == "bf16":
            continue
        m = metrics(results_a[tag], ref_a)
        stats_a[tag] = m
        print(
            f"{tag:>10} {m['max_abs']:9.4f} {m['mse']:11.6f} {m['rel_rms']:9.4f} {m['ncc']:8.4f}"
        )

    # --- Print Benchmark B Table ---
    ref_bc = results_b_cond["bf16"]
    ref_bg = results_b_cfg["bf16"]
    print("\n=== Benchmark B: Held-out Multi-Timestep CFG (2 prompts x 4 t=[900,600,300,100], gs=5.0) ===")
    print(
        f"{'tier':>10} {'cond_mse':>11} {'cond_rel':>9} {'cond_ncc':>9} "
        f"{'cfg_mse':>11} {'cfg_rel':>9} {'cfg_ncc':>9}"
    )
    stats_b = {}
    for tag in args.models:
        if tag == "bf16":
            continue
        mc = [metrics(p, r) for p, r in zip(results_b_cond[tag], ref_bc)]
        mg = [metrics(p, r) for p, r in zip(results_b_cfg[tag], ref_bg)]
        agg = {
            "cond_mse": float(np.mean([x["mse"] for x in mc])),
            "cond_rel": float(np.mean([x["rel_rms"] for x in mc])),
            "cond_ncc": float(np.mean([x["ncc"] for x in mc])),
            "cfg_mse": float(np.mean([x["mse"] for x in mg])),
            "cfg_rel": float(np.mean([x["rel_rms"] for x in mg])),
            "cfg_ncc": float(np.mean([x["ncc"] for x in mg])),
        }
        stats_b[tag] = agg
        print(
            f"{tag:>10} {agg['cond_mse']:11.6f} {agg['cond_rel']:9.4f} {agg['cond_ncc']:9.4f} "
            f"{agg['cfg_mse']:11.6f} {agg['cfg_rel']:9.4f} {agg['cfg_ncc']:9.4f}"
        )

    # --- Per-tier RTN vs AWQ-GPTQ vs Max vs Ultra Comparison ---
    print("\n=== Improvement Summary ===")
    for bits in ("8", "6", "4"):
        rtn_k = f"q{bits}"
        for alt_suf in ("awq", "max", "ultra"):
            alt_k = f"q{bits}-{alt_suf}"
            if rtn_k in stats_a and alt_k in stats_a:
                a_rel_drop = (1.0 - stats_a[alt_k]["rel_rms"] / stats_a[rtn_k]["rel_rms"]) * 100.0
                a_mse_drop = (1.0 - stats_a[alt_k]["mse"] / stats_a[rtn_k]["mse"]) * 100.0
                b_rel_drop = (1.0 - stats_b[alt_k]["cfg_rel"] / stats_b[rtn_k]["cfg_rel"]) * 100.0
                b_mse_drop = (1.0 - stats_b[alt_k]["cfg_mse"] / stats_b[rtn_k]["cfg_mse"]) * 100.0
                print(
                    f"  {alt_k:8s} vs {rtn_k}: BenchA rel_rms {stats_a[rtn_k]['rel_rms']:.4f}->{stats_a[alt_k]['rel_rms']:.4f} "
                    f"({a_rel_drop:+.1f}% rel, {a_mse_drop:+.1f}% MSE) | "
                    f"BenchB CFG rel_rms {stats_b[rtn_k]['cfg_rel']:.4f}->{stats_b[alt_k]['cfg_rel']:.4f} "
                    f"({b_rel_drop:+.1f}% rel, {b_mse_drop:+.1f}% MSE)"
                )
        awq_k, max_k, ultra_k = f"q{bits}-awq", f"q{bits}-max", f"q{bits}-ultra"
        if awq_k in stats_a and max_k in stats_a:
            a_mse_step = (1.0 - stats_a[max_k]["mse"] / stats_a[awq_k]["mse"]) * 100.0
            b_mse_step = (1.0 - stats_b[max_k]["cfg_mse"] / stats_b[awq_k]["cfg_mse"]) * 100.0
            print(f"  {max_k:8s} vs {awq_k}: BenchA {a_mse_step:+.1f}% MSE | BenchB CFG {b_mse_step:+.1f}% MSE")
        if max_k in stats_a and ultra_k in stats_a:
            a_mse_step = (1.0 - stats_a[ultra_k]["mse"] / stats_a[max_k]["mse"]) * 100.0
            b_mse_step = (1.0 - stats_b[ultra_k]["cfg_mse"] / stats_b[max_k]["cfg_mse"]) * 100.0
            print(f"  {ultra_k:8s} vs {max_k}: BenchA {a_mse_step:+.1f}% MSE | BenchB CFG {b_mse_step:+.1f}% MSE")


if __name__ == "__main__":
    main()

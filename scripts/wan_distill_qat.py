#!/usr/bin/env python3
"""End-to-end CFG-aware modulation & norm distillation for ultra-quant Wan 2.2 TI2V-5B DiT.

Safety architecture (battle-tested on 32 GiB Apple Silicon):
  1. Teacher-student decoupling: builds/caches bf16 DiT targets once (~28 MB),
     then frees the bf16 DiT completely before loading the quantized student.
  2. Strict freeze of all QuantizedLinear packed uint32 weights, scales, and biases.
     Only continuous float tensors (modulation, norms, biases, head, time/text MLPs,
     plus any unquantized bf16 linear weights) are unfrozen and trained in fp32.
  3. Held-out bfloat16-exact validation gating: every eval checkpoint casts
     trainable tensors to bfloat16, measures unseen cond + CFG MSE (gs=5.0), and
     only saves back to model.safetensors if unseen val improves strictly.
"""
import argparse
import gc
import json
import math
import shutil
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import mlx.utils
import numpy as np

# Completely disjoint from wan_max_quant.CALIB_PROMPTS and parity_awq.py prompts.
TRAIN_PROMPTS = [
    "A golden retriever running through shallow ocean waves at sunrise, water droplets glistening",
    "An origami crane unfolding on a dark slate desk under warm tungsten desk lamp light",
    "Steam rising from a ceramic matcha bowl in a quiet Kyoto tatami room, soft window light",
    "Bioluminescent jellyfish glowing deep blue in dark ocean currents, macro slow motion",
    "Autumn maple leaves swirling across an empty cobblestone courtyard in gentle wind",
    "Close-up of violin strings vibrating as a bow draws across them in a concert hall",
    "A lighthouse beam sweeping through dense coastal fog above crashing dark waves",
    "Sunlight filtering through stained glass windows onto dust motes in an old cathedral",
]
TRAIN_TIMESTEPS = [900.0, 700.0, 450.0, 200.0]

VAL_PROMPTS = [
    "A falcon perched on a weathered wooden fence post scanning a snowy meadow at dawn",
    "Molten bronze pouring from a crucible into a sand mold inside a dim foundry",
    "Ripples expanding across a mirror-still alpine lake reflecting pink twilight clouds",
    "A vintage brass pocket watch ticking open on green velvet, crisp macro focus",
]
VAL_TIMESTEPS = [800.0, 250.0]

LATENT_SHAPE = (48, 2, 30, 52)  # 832x480, 5f/2-latent -> seq_len=780
SEQ_LEN = 780
CFG_SCALE = 5.0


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


def build_or_load_teacher_cache(bf16_dir: Path, cache_path: Path, cfg) -> dict:
    meta_path = cache_path.with_suffix(".meta.json")
    if cache_path.exists() and meta_path.exists():
        print(f"[teacher] Loading cached bf16 DiT targets from {cache_path}...", flush=True)
        tensors = mx.load(str(cache_path))
        mx.eval(tensors)
        meta = json.loads(meta_path.read_text())
        return {"tensors": tensors, "meta": meta}

    from transformers import AutoTokenizer
    from mlx_video.models.wan_2.utils import encode_text, load_t5_encoder, load_wan_model

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print("[teacher] Encoding 8 train + 4 val + neg prompts with bf16 T5...", flush=True)
    tok = AutoTokenizer.from_pretrained("google/umt5-xxl")
    t5 = load_t5_encoder(bf16_dir / "t5_encoder.safetensors", cfg)
    train_emb = [encode_text(t5, tok, p, cfg.text_len).astype(mx.bfloat16) for p in TRAIN_PROMPTS]
    val_emb = [encode_text(t5, tok, p, cfg.text_len).astype(mx.bfloat16) for p in VAL_PROMPTS]
    neg_emb = encode_text(t5, tok, cfg.sample_neg_prompt, cfg.text_len).astype(mx.bfloat16)
    mx.eval(*train_emb, *val_emb, neg_emb)
    del t5, tok
    gc.collect()
    mx.clear_cache()

    print("[teacher] Loading bf16 DiT for forward target caching (seq_len=780)...", flush=True)
    model = load_wan_model(bf16_dir / "model.safetensors", cfg, None)
    f_grid = LATENT_SHAPE[1] // cfg.patch_size[0]
    h_grid = LATENT_SHAPE[2] // cfg.patch_size[1]
    w_grid = LATENT_SHAPE[3] // cfg.patch_size[2]
    rcs = model.prepare_rope([(f_grid, h_grid, w_grid), (f_grid, h_grid, w_grid)])
    mx.eval(rcs)

    tensors: dict[str, mx.array] = {"neg_emb": neg_emb}
    for idx, e in enumerate(train_emb):
        tensors[f"train_emb.{idx}"] = e
    for idx, e in enumerate(val_emb):
        tensors[f"val_emb.{idx}"] = e

    train_pairs = []
    pair_id = 0
    for p_idx, cond_e in enumerate(train_emb):
        ctx_cfg = model.embed_text([cond_e, neg_emb])
        kv_cfg = model.prepare_cross_kv(ctx_cfg)
        mx.eval(ctx_cfg, kv_cfg)
        for tv in TRAIN_TIMESTEPS:
            mx.random.seed(2000 + pair_id)
            xb = mx.random.normal(LATENT_SHAPE).astype(mx.bfloat16)
            preds = model(
                [xb, xb],
                t=mx.array([tv, tv]),
                context=ctx_cfg,
                seq_len=SEQ_LEN,
                cross_kv_caches=kv_cfg,
                y=None,
                rope_cos_sin=rcs,
            )
            tc = preds[0].astype(mx.bfloat16)
            tu = preds[1].astype(mx.bfloat16)
            mx.eval(xb, tc, tu)
            tensors[f"tr.x.{pair_id}"] = xb
            tensors[f"tr.tc.{pair_id}"] = tc
            tensors[f"tr.tu.{pair_id}"] = tu
            train_pairs.append({"pair_id": pair_id, "p_idx": p_idx, "t": tv})
            pair_id += 1
        del ctx_cfg, kv_cfg
        mx.clear_cache()

    val_pairs = []
    v_id = 0
    for p_idx, cond_e in enumerate(val_emb):
        ctx_cfg = model.embed_text([cond_e, neg_emb])
        kv_cfg = model.prepare_cross_kv(ctx_cfg)
        mx.eval(ctx_cfg, kv_cfg)
        for tv in VAL_TIMESTEPS:
            mx.random.seed(5000 + v_id)
            xb = mx.random.normal(LATENT_SHAPE).astype(mx.bfloat16)
            preds = model(
                [xb, xb],
                t=mx.array([tv, tv]),
                context=ctx_cfg,
                seq_len=SEQ_LEN,
                cross_kv_caches=kv_cfg,
                y=None,
                rope_cos_sin=rcs,
            )
            tc = preds[0].astype(mx.bfloat16)
            tu = preds[1].astype(mx.bfloat16)
            mx.eval(xb, tc, tu)
            tensors[f"va.x.{v_id}"] = xb
            tensors[f"va.tc.{v_id}"] = tc
            tensors[f"va.tu.{v_id}"] = tu
            val_pairs.append({"pair_id": v_id, "p_idx": p_idx, "t": tv})
            v_id += 1
        del ctx_cfg, kv_cfg
        mx.clear_cache()

    del model, rcs, train_emb, val_emb, neg_emb
    gc.collect()
    mx.clear_cache()

    meta = {"train_pairs": train_pairs, "val_pairs": val_pairs}
    mx.save_safetensors(str(cache_path), tensors)
    meta_path.write_text(json.dumps(meta, indent=2))
    print(
        f"[teacher] Cached {len(train_pairs)} train + {len(val_pairs)} val pairs "
        f"({cache_path.stat().st_size / (1024**2):.1f} MB) in {time.time() - t0:.1f}s",
        flush=True,
    )
    return {"tensors": tensors, "meta": meta}


def select_trainable_continuous(model) -> list[str]:
    """Freeze QuantizedLinear weights/scales/biases, front embeddings, and unquantized block weights.

    Unfreezes ONLY low-dimensional continuous modulation/norm/bias/head tensors (~3.0M params).
    """
    model.freeze(recurse=True)
    for name, mod in model.named_modules():
        if isinstance(mod, nn.QuantizedLinear):
            if hasattr(mod, "bias") and mod.bias is not None:
                mod.unfreeze(keys=["bias"], recurse=False)
        elif isinstance(mod, nn.Linear):
            if name.startswith("head"):
                mod.unfreeze(recurse=False)
            elif name.startswith("blocks.") and hasattr(mod, "bias") and mod.bias is not None:
                mod.unfreeze(keys=["bias"], recurse=False)
        elif name == "head":
            mod.unfreeze(keys=["modulation"], recurse=False)
        elif name.startswith("blocks."):
            tail = name.split(".", 2)[-1]
            if tail.isdigit() and hasattr(mod, "modulation"):
                mod.unfreeze(keys=["modulation"], recurse=False)
            elif name.endswith((".norm3", ".norm_q", ".norm_k")):
                mod.unfreeze(recurse=False)

    flat = mlx.utils.tree_flatten(model.trainable_parameters())
    total_params = sum(v.size for _, v in flat)
    assert len(flat) > 500, f"expected >500 trainable tensors, got {len(flat)}"
    assert total_params < 5_000_000, f"expected <5M trainable params, got {total_params}"
    assert not any(k.endswith((".scales", ".biases")) for k, _ in flat), "scales/biases leaked into trainable!"
    assert not any(
        k.startswith("blocks.")
        and k.endswith((".q.weight", ".k.weight", ".v.weight", ".o.weight", ".fc1.weight", ".fc2.weight"))
        for k, _ in flat
    ), "block linear weights leaked into trainable!"

    upcast = [(k, v.astype(mx.float32)) for k, v in flat]
    model.update(mlx.utils.tree_unflatten(upcast))
    mx.eval(model.trainable_parameters())
    return [k for k, _ in upcast]


def eval_heldout_bf16(model, tensors, val_pairs, trainable_keys, rcs) -> dict[str, float]:
    """Temporarily cast trainable tensors to bfloat16 and measure exact held-out cond + CFG error."""
    fp32_snap = mlx.utils.tree_flatten(model.trainable_parameters())
    bf16_snap = [(k, v.astype(mx.bfloat16)) for k, v in fp32_snap]
    model.update(mlx.utils.tree_unflatten(bf16_snap))
    mx.eval(model.trainable_parameters())

    neg_emb = tensors["neg_emb"]
    cond_mses, cfg_mses, cfg_rels = [], [], []
    try:
        for vp in val_pairs:
            vid = vp["pair_id"]
            p_idx = vp["p_idx"]
            tv = vp["t"]
            xb = tensors[f"va.x.{vid}"]
            tc = np.array(tensors[f"va.tc.{vid}"].astype(mx.float32), dtype=np.float64)
            tu = np.array(tensors[f"va.tu.{vid}"].astype(mx.float32), dtype=np.float64)
            tcfg = tu + CFG_SCALE * (tc - tu)

            cond_emb = tensors[f"val_emb.{p_idx}"]
            preds = model(
                [xb, xb],
                t=mx.array([tv, tv]),
                context=[cond_emb, neg_emb],
                seq_len=SEQ_LEN,
                cross_kv_caches=None,
                y=None,
                rope_cos_sin=rcs,
            )
            pc_mx, pu_mx = preds[0], preds[1]
            mx.eval(pc_mx, pu_mx)
            pc = np.array(pc_mx.astype(mx.float32), dtype=np.float64)
            pu = np.array(pu_mx.astype(mx.float32), dtype=np.float64)
            pcfg = pu + CFG_SCALE * (pc - pu)

            cond_mses.append(float(np.mean((pc - tc) ** 2)))
            cfg_mse = float(np.mean((pcfg - tcfg) ** 2))
            cfg_mses.append(cfg_mse)
            cfg_rels.append(float(math.sqrt(cfg_mse) / (tcfg.std() + 1e-12)))
            del preds, pc_mx, pu_mx
    finally:
        model.update(mlx.utils.tree_unflatten(fp32_snap))
        mx.eval(model.trainable_parameters())
        mx.clear_cache()

    return {
        "val_cond_mse": float(np.mean(cond_mses)),
        "val_cfg_mse": float(np.mean(cfg_mses)),
        "val_cfg_rel": float(np.mean(cfg_rels)),
    }


def main():
    mx.set_cache_limit(2 * 1024**3)
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument(
        "--bf16-dir",
        type=Path,
        default=Path("./models/Wan2.2-TI2V-5B-MLX-bf16"),
    )
    p.add_argument(
        "--teacher-cache",
        type=Path,
        default=Path("./cache/wan_dit_teacher_bf16.safetensors"),
    )
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--eval-every", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--backup-pre-qat", action="store_true")
    args = p.parse_args()

    cfg, quant = load_config(args.model_dir)
    cache = build_or_load_teacher_cache(args.bf16_dir, args.teacher_cache, cfg)
    tensors = cache["tensors"]
    train_pairs = cache["meta"]["train_pairs"]
    val_pairs = cache["meta"]["val_pairs"]

    from mlx_video.models.wan_2.utils import load_wan_model

    model_sf = args.model_dir / "model.safetensors"
    print(f"[distill] Loading student {args.model_dir.name}...", flush=True)
    model = load_wan_model(model_sf, cfg, quant)
    trainable_keys = select_trainable_continuous(model)
    n_trainable = sum(v.size for _, v in mlx.utils.tree_flatten(model.trainable_parameters()))
    print(
        f"[distill] Trainable continuous tensors={len(trainable_keys)} "
        f"({n_trainable / 1e6:.2f}M params, all QuantizedLinear frozen)",
        flush=True,
    )

    f_grid = LATENT_SHAPE[1] // cfg.patch_size[0]
    h_grid = LATENT_SHAPE[2] // cfg.patch_size[1]
    w_grid = LATENT_SHAPE[3] // cfg.patch_size[2]
    rcs = model.prepare_rope([(f_grid, h_grid, w_grid), (f_grid, h_grid, w_grid)])
    mx.eval(rcs)

    base_val = eval_heldout_bf16(model, tensors, val_pairs, trainable_keys, rcs)
    print(
        f"[step  0/{args.steps}] BASE val_cond_mse={base_val['val_cond_mse']:.6f} "
        f"val_cfg_mse={base_val['val_cfg_mse']:.6f} val_cfg_rel={base_val['val_cfg_rel']:.4f}",
        flush=True,
    )

    best_val_cfg = base_val["val_cfg_mse"]
    best_metrics = dict(base_val)
    best_step = 0
    best_bf16_state = None

    warmup = max(2, args.steps // 8)

    def get_lr(step_idx: int) -> float:
        if step_idx < warmup:
            return args.lr * float(step_idx + 1) / float(warmup)
        prog = float(step_idx - warmup) / float(max(1, args.steps - warmup))
        return args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    optimizer = optim.AdamW(learning_rate=args.lr, weight_decay=0.0)
    neg_emb = tensors["neg_emb"]

    def loss_fn(m, xb, tv, cond_emb, tc_f32, tu_f32):
        preds = m(
            [xb, xb],
            t=mx.array([tv, tv]),
            context=[cond_emb, neg_emb],
            seq_len=SEQ_LEN,
            cross_kv_caches=None,
            y=None,
            rope_cos_sin=rcs,
        )
        pc = preds[0].astype(mx.float32)
        pu = preds[1].astype(mx.float32)
        pcfg = pu + CFG_SCALE * (pc - pu)
        tcfg = tu_f32 + CFG_SCALE * (tc_f32 - tu_f32)
        norm_c = mx.maximum(mx.mean(tc_f32 * tc_f32), 1e-4)
        norm_u = mx.maximum(mx.mean(tu_f32 * tu_f32), 1e-4)
        norm_g = mx.maximum(mx.mean(tcfg * tcfg), 1e-4)
        lc = mx.mean((pc - tc_f32) ** 2) / norm_c
        lu = mx.mean((pu - tu_f32) ** 2) / norm_u
        lg = mx.mean((pcfg - tcfg) ** 2) / norm_g
        return 0.45 * lc + 0.15 * lu + 0.40 * lg

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    rng = np.random.default_rng(42)
    order: list[int] = []
    t_start = time.time()

    for step in range(1, args.steps + 1):
        optimizer.learning_rate = get_lr(step - 1)
        t_step = time.time()
        acc_grads = None
        acc_loss = 0.0
        for _ in range(args.grad_accum):
            if not order:
                order = rng.permutation(len(train_pairs)).tolist()
            tp = train_pairs[order.pop()]
            pid = tp["pair_id"]
            xb = tensors[f"tr.x.{pid}"]
            tc_f32 = tensors[f"tr.tc.{pid}"].astype(mx.float32)
            tu_f32 = tensors[f"tr.tu.{pid}"].astype(mx.float32)
            cond_emb = tensors[f"train_emb.{tp['p_idx']}"]
            tv = tp["t"]

            lv, grads = loss_and_grad(model, xb, tv, cond_emb, tc_f32, tu_f32)
            mx.eval(lv, grads)
            acc_loss += float(lv.item()) / float(args.grad_accum)
            if acc_grads is None:
                acc_grads = grads
            else:
                acc_grads = mlx.utils.tree_map(lambda a, b: a + b, acc_grads, grads)
                mx.eval(acc_grads)
            del lv, grads

        if args.grad_accum > 1:
            scale = 1.0 / float(args.grad_accum)
            acc_grads = mlx.utils.tree_map(lambda g: g * scale, acc_grads)
        acc_grads, grad_norm = optim.clip_grad_norm(acc_grads, max_norm=args.grad_clip)
        optimizer.update(model, acc_grads)
        mx.eval(grad_norm, model.trainable_parameters(), optimizer.state)
        del acc_grads

        if math.isnan(acc_loss) or math.isinf(acc_loss):
            print(f"[step {step}] NaN/Inf loss encountered, aborting update loop", flush=True)
            break

        if step == 1 or step % 4 == 0:
            peak_gb = mx.get_peak_memory() / (1024**3)
            print(
                f"  step {step:2d}/{args.steps}: loss={acc_loss:.5f} "
                f"gnorm={float(grad_norm.item()):.3f} lr={float(optimizer.learning_rate):.2e} "
                f"({time.time() - t_step:.1f}s/step, peak={peak_gb:.2f} GiB)",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            ev = eval_heldout_bf16(model, tensors, val_pairs, trainable_keys, rcs)
            improved = (
                ev["val_cfg_mse"] < best_val_cfg
                and ev["val_cond_mse"] <= base_val["val_cond_mse"] * 1.005
            )
            tag = "NEW_BEST" if improved else "no_gain"
            print(
                f"[eval {step:2d}/{args.steps}] val_cond_mse={ev['val_cond_mse']:.6f} "
                f"val_cfg_mse={ev['val_cfg_mse']:.6f} val_cfg_rel={ev['val_cfg_rel']:.4f} [{tag}]",
                flush=True,
            )
            if improved:
                best_val_cfg = ev["val_cfg_mse"]
                best_metrics = dict(ev)
                best_step = step
                best_bf16_state = {
                    k: v.astype(mx.bfloat16)
                    for k, v in mlx.utils.tree_flatten(model.trainable_parameters())
                }
                mx.eval(best_bf16_state)

    if best_step == 0 or best_bf16_state is None:
        print(
            f"KEPT PRE-QAT BASE for {args.model_dir.name}: no step beat unseen val_cfg_mse={base_val['val_cfg_mse']:.6f} "
            f"(elapsed {time.time() - t_start:.1f}s)",
            flush=True,
        )
        return

    raw_weights, raw_meta = mx.load(str(model_sf), return_metadata=True)
    mx.eval(raw_weights)
    if args.backup_pre_qat:
        bak = args.model_dir / "model_pre_qat.safetensors"
        if not bak.exists():
            shutil.copy2(model_sf, bak)

    updated = 0
    for k, v in best_bf16_state.items():
        if k in raw_weights:
            raw_weights[k] = v
            updated += 1
        elif k.endswith(".weight") and k in raw_weights:
            raw_weights[k] = v
            updated += 1
    assert updated == len(best_bf16_state), f"key mismatch: updated={updated} vs {len(best_bf16_state)}"
    mx.eval(raw_weights)

    new_meta = dict(raw_meta or {})
    new_meta["qat_distill"] = json.dumps(
        {
            "best_step": best_step,
            "base_val_cfg_mse": base_val["val_cfg_mse"],
            "best_val_cfg_mse": best_metrics["val_cfg_mse"],
            "base_val_cond_mse": base_val["val_cond_mse"],
            "best_val_cond_mse": best_metrics["val_cond_mse"],
        }
    )
    tmp_sf = args.model_dir / "model_distill_tmp.safetensors"
    mx.save_safetensors(str(tmp_sf), raw_weights, metadata=new_meta)
    tmp_sf.replace(model_sf)
    cond_drop = (1.0 - best_metrics["val_cond_mse"] / base_val["val_cond_mse"]) * 100.0
    cfg_drop = (1.0 - best_metrics["val_cfg_mse"] / base_val["val_cfg_mse"]) * 100.0
    print(
        f"SAVED QAT {args.model_dir.name} (step {best_step}, {updated} tensors): "
        f"val_cond_mse {cond_drop:+.2f}%, val_cfg_mse {cfg_drop:+.2f}% "
        f"({time.time() - t_start:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()

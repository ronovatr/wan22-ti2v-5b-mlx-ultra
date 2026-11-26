#!/usr/bin/env python3
"""End-to-end Teacher-Student EfficientQAT distillation for Wan 2.2 UMT5-XXL.

Freezes packed uint32 weights and token_embedding (preventing vocab overfitting
and keeping peak RAM ~6.5 GiB), upcasts scales/biases/norms/pos_embedding to
float32, and trains end-to-end through all 24 blocks against bf16 teacher
representations with exact bfloat16-verified held-out validation snapshotting.

Usage:
  1. Cache teacher once:
     python t5_distill_qat.py --cache-teacher /path/to/teacher.safetensors --bf16-dir /path/to/bf16
  2. Distill a quantized T5:
     python t5_distill_qat.py --teacher /path/to/teacher.safetensors --bf16-dir /path/to/bf16 \
       --in /path/to/base.safetensors --out /path/to/ultra.safetensors --lr 3e-5 --epochs 3
"""
import argparse
import gc
import json
import math
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import mlx.utils
import numpy as np


def build_teacher_prompts() -> tuple[list[str], list[str]]:
    """Build 320 diverse training prompts + 24 held-out val prompts (disjoint from bench_t5_max & PROMPTS16)."""
    subjects = [
        "A weathered alpine climber", "A young potter", "An antique brass pocket watch",
        "A snowy owl", "A sleek crimson hydrofoil ferry", "An origami paper crane",
        "A glassblower in leather gloves", "A herd of musk oxen", "A vintage steam ferry",
        "A solitary lighthouse keeper", "An octopus shifting camouflage", "A street calligrapher",
        "A flock of flamingos", "A copper espresso machine", "A moss-covered stone bridge",
        "A violinist on a rain-washed terrace", "A desert tortoise", "A bronze sundial",
        "A Japanese wooden temple", "A deep-sea ROV submersible",
    ]
    actions = [
        "moves deliberately across cracked basalt stones",
        "turns slowly beneath shifting shafts of afternoon sun",
        "glides silently over glassy ripples at blue hour",
        "emerges gradually from drifting pine-scented fog",
        "rotates steadily while fine mist sparkles overhead",
        "catches crisp windblown dust and amber leaves",
        "settles gently as cool shadows lengthen across the frame",
        "shimmers delicately under wavering water caustics",
        "pauses briefly while distant thunderclouds gather",
        "accelerates smoothly past blurred foreground foliage",
        "reflects vivid neon signage across wet cobblestones",
        "transforms texture quietly in rhythmic micro-motion",
        "arcs gracefully through tranquil high-altitude air",
        "ripples outward in concentric rings of light",
        "traces slow helical smoke trails toward dark rafters",
        "reveals intricate crystalline patina in sharp focus",
    ]
    settings = [
        "in a quiet fjord valley", "inside a shadowed Parisian conservatory",
        "along rugged Cornwall sea cliffs", "across windswept Atacama salt flats",
        "beneath towering Olympic cedar canopies", "inside a warm Kyoto paper workshop",
        "above terracotta rooftops at dusk", "beside a geothermal hot spring in Iceland",
        "along a cobblestone canal in Bruges", "across sunlit Moroccan limestone arches",
        "within a dim subterranean marble cavern", "beside rusted harbor pilings at low tide",
    ]
    cameras = [
        "35mm anamorphic medium shot, natural film grain, soft highlight rolloff",
        "macro probe lens close-up, razor-sharp detail, creamy out-of-focus bokeh",
        "slow stabilized gimbal push-in, 24fps natural motion cadence",
        "static locked-off tripod frame, rich shadow tonal separation",
        "overhead aerial drone drift, crisp atmospheric perspective",
        "handheld telephoto tracking shot, shallow depth of field, overcast realism",
        "low-key chiaroscuro studio lighting, subtle rim light, unclipped whites",
        "warm golden hour backlight with soft volumetric haze",
    ]

    train = []
    # Deterministic combinatorial mix giving short, medium, and rich multi-clause prompts
    rng = np.random.default_rng(20261126)
    for i in range(280):
        s = subjects[i % len(subjects)]
        a = actions[(i * 7 + (i // len(subjects))) % len(actions)]
        loc = settings[(i * 5 + 3) % len(settings)]
        cam = cameras[(i * 3 + 1) % len(cameras)]
        if i % 3 == 0:
            # Short (12-24 tokens)
            train.append(f"{s} {a} {loc}.")
        elif i % 3 == 1:
            # Medium (25-45 tokens)
            train.append(f"{s} {a} {loc}, {cam}.")
        else:
            # Multi-clause longer (50-110 tokens)
            s2 = subjects[(i * 11 + 5) % len(subjects)]
            a2 = actions[(i * 13 + 2) % len(actions)]
            train.append(
                f"{s} {a} {loc}, while in the background {s2.lower()} {a2}. Shot with {cam}."
            )

    # 40 multilingual & negative-prompt variations
    extra = [
        "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量。",
        "low quality, blurry compression artifacts, overexposed highlights, frozen static frame, distorted hands, watermark text",
        "清晨雾气弥漫在青山绿水之间，一叶小舟静静滑过平静的湖面，阳光透过云层洒下柔和金色光芒。",
        "夜雨中的繁华商业街，彩色霓虹灯倒映在积水路面上，行人撑伞走过，真实电影光影质感。",
        "夕暮れの静かな神社、木漏れ日が石段を照らし、落ち葉が風に乗ってゆっくりと舞い落ちる。",
        "雪が降り積もる北海道の鉄道駅、古い列車が白い蒸気を上げながらゆっくりと発車する。",
        "El sol de la tarde ilumina un patio andaluz de piedra caliza mientras el agua de la fuente brilla suavemente.",
        "Une barque ancienne glisse sans bruit sur un lac brumeux à l'aube entre les roseaux dorés.",
        "Deformed fingers, jerky flicker, oversaturated plastic skin, blown shadows, cropped head, static background.",
        "高对比度噪点，画面闪烁，人物肢体畸形，低分辨率压缩痕迹，文字水印叠加，死黑阴影。",
    ]
    for k in range(40):
        base = extra[k % len(extra)]
        if k >= len(extra):
            base = f"{base} {cameras[k % len(cameras)]}."
        train.append(base)

    # Shuffled order for training
    perm = rng.permutation(len(train))
    train = [train[j] for j in perm]

    # 24 held-out validation prompts (spanning short, medium, long, multilingual, negative)
    val = [
        "A bronze compass rests on damp cedar decking under pale fog, gentle boat sway.",
        "Sunlight glints off silver birch leaves beside a rushing alpine stream, crisp wide lens.",
        "An astronomer adjusts a brass telescope dome beneath crisp starlight in Chile.",
        "Warm lantern glow spreads across wet slate steps in a foggy cliffside village.",
        "A blacksmith cools glowing orange steel in water, dense white steam billowing upward.",
        "Slow tilt down a moss-covered waterfall plunging into turquoise limestone pools.",
        "Two cranes wade silently through golden reed marshes at sunrise mist, telephoto.",
        "Close-up of molten caramel folding over roasted hazelnuts under studio macro lights.",
        "High-speed raindrops splatter across a lotus leaf in soft overcast garden light.",
        "A vintage tram glides past wet autumn sycamore trees along a cobblestone avenue.",
        "Subtle candlelight dances across ancient parchment scrolls inside a quiet monastery.",
        "Desert sand ripples shift slowly under warm evening breeze, long shadows stretching.",
        "Aerial glide over patchwork emerald vineyards shrouded in cool morning river mist.",
        "A glass marble rolls cleanly across a sunlit oak tabletop, crisp caustic highlights.",
        "Soft winter snowfall drifts silently beneath warm amber streetlamps in a quiet square.",
        "An artisan carves delicate floral reliefs into pale walnut wood with steel gouges.",
        "Waves peel smoothly across dark volcanic pebbles in soft twilight blue hour light.",
        "Close-up portrait of an owl turning its head swiftly in crisp dim forest twilight.",
        "Mist curls around jagged Dolomite limestone spires illuminated by rosy alpine dawn.",
        "A paper boat drifts gently down a shallow stone gutter stream after summer rain.",
        "清晨薄雾笼罩着梯田水面，柔和日光映出层层金色波纹，航拍缓慢推进。",
        "静かな朝の港で漁船がゆっくりと出航し、穏やかな波紋が朝日を反射している。",
        "Blurry compression artifacts, static frozen motion, overexposed highlights, deformed hands.",
        "Un velero blanco navega lentamente por aguas turquesas bajo un cielo limpio de verano.",
    ]
    assert len(train) == 320 and len(val) == 24
    return train, val


def load_cfg(bf16_dir: Path):
    from mlx_video.models.wan_2.config import WanModelConfig

    d = json.load(open(bf16_dir / "config.json"))
    d.pop("quantization", None)
    for k in ("patch_size", "vae_stride", "window_size", "sample_guide_scale"):
        if k in d and isinstance(d[k], list):
            d[k] = tuple(d[k])
    return WanModelConfig(**{k: v for k, v in d.items() if k in WanModelConfig.__dataclass_fields__})


def build_and_save_teacher(bf16_dir: Path, out_cache: Path, text_len: int):
    from transformers import AutoTokenizer
    from mlx_video.models.wan_2.utils import _clean_text, load_t5_encoder

    out_cache.parent.mkdir(parents=True, exist_ok=True)
    cfg = load_cfg(bf16_dir)
    tok = AutoTokenizer.from_pretrained("google/umt5-xxl")
    t5 = load_t5_encoder(bf16_dir / "t5_encoder.safetensors", cfg)

    train_p, val_p = build_teacher_prompts()
    tensors = {}
    t0 = time.time()
    for split, plist in (("tr", train_p), ("va", val_p)):
        for i, pr in enumerate(plist):
            tk = tok(_clean_text(pr), max_length=text_len, padding=False, truncation=True, return_tensors="np")
            ids_mx = mx.array(tk["input_ids"], dtype=mx.int32)
            msk_mx = mx.array(tk["attention_mask"], dtype=mx.int32)
            out_mx = t5(ids_mx, mask=msk_mx)[0].astype(mx.bfloat16)
            mx.eval(ids_mx, out_mx)
            tensors[f"{split}_ids_{i}"] = ids_mx
            tensors[f"{split}_out_{i}"] = out_mx
        print(f"[teacher cache] encoded {len(plist)} {split} prompts ({time.time()-t0:.1f}s)", flush=True)

    meta = {"n_train": str(len(train_p)), "n_val": str(len(val_p))}
    mx.save_safetensors(str(out_cache), tensors, metadata=meta)
    print(f"[teacher cache] saved -> {out_cache} ({out_cache.stat().st_size / 2**20:.1f} MiB)", flush=True)


def tree_clip_grad_norm(grads, max_norm: float):
    flat = mlx.utils.tree_flatten(grads)
    sq = sum(mx.sum(g * g) for _, g in flat)
    norm = mx.sqrt(sq + 1e-12)
    scale = mx.minimum(mx.array(1.0, dtype=mx.float32), mx.array(max_norm, dtype=mx.float32) / norm)
    clipped = mlx.utils.tree_map(lambda g: g * scale, grads)
    return clipped, norm


def eval_bf16_val(enc, val_data: list[tuple[mx.array, mx.array, mx.array]], trainable_paths: list[str]):
    """Temporarily cast trainable fp32 tensors -> bfloat16, evaluate exact inference val_rel & val_ncc."""
    fp32_backup = {}
    flat = dict(mlx.utils.tree_flatten(enc.parameters()))
    bf16_updates = []
    for p in trainable_paths:
        arr = flat[p]
        fp32_backup[p] = arr
        bf16_updates.append((p, arr.astype(mx.bfloat16)))
    enc.update(mlx.utils.tree_unflatten(bf16_updates))
    mx.eval(enc.parameters())

    rels, nccs = [], []
    for ids_mx, msk_mx, tgt_bf in val_data:
        q = np.array(enc(ids_mx, mask=msk_mx)[0].astype(mx.float32))
        r = np.array(tgt_bf.astype(mx.float32))
        d = q - r
        rel = float(np.sqrt(np.mean(d * d)) / (r.std() + 1e-12))
        ncc = float(np.mean((q - q.mean()) * (r - r.mean())) / (q.std() * r.std() + 1e-12))
        rels.append(rel)
        nccs.append(ncc)

    # Capture bfloat16 snapshot cleanly BEFORE restoring fp32 master weights
    snapshot_bf16 = {p: u for p, u in bf16_updates}
    mx.eval(list(snapshot_bf16.values()))

    enc.update(mlx.utils.tree_unflatten([(p, fp32_backup[p]) for p in trainable_paths]))
    mx.eval(enc.parameters())
    return float(np.mean(rels)), float(np.mean(nccs)), snapshot_bf16


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bf16-dir", required=True)
    ap.add_argument("--cache-teacher", help="Only build teacher cache at this path and exit")
    ap.add_argument("--teacher", help="Existing teacher cache .safetensors path")
    ap.add_argument("--in", dest="in_path", help="Base quantized T5 .safetensors path")
    ap.add_argument("--out", help="Distilled output .safetensors path")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--val-every", type=int, default=4)
    ap.add_argument("--cos-weight", type=float, default=0.1)
    args = ap.parse_args()

    mx.set_cache_limit(2 * 1024**3)
    bf16_dir = Path(args.bf16_dir)
    cfg = load_cfg(bf16_dir)

    if args.cache_teacher:
        build_and_save_teacher(bf16_dir, Path(args.cache_teacher), cfg.text_len)
        return

    assert args.teacher and args.in_path and args.out
    in_path = Path(args.in_path)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Preserve exact safetensors metadata
    _, raw_meta = mx.load(str(in_path), return_metadata=True)
    tq_meta_str = raw_meta["t5_quantization"]

    print(f"=== Loading teacher cache {args.teacher} ===", flush=True)
    t_dict, t_meta = mx.load(args.teacher, return_metadata=True)
    n_tr = int(t_meta["n_train"])
    n_va = int(t_meta["n_val"])
    train_data = []
    for i in range(n_tr):
        ids_i = t_dict[f"tr_ids_{i}"]
        msk_i = mx.ones_like(ids_i)
        out_i = t_dict[f"tr_out_{i}"]
        train_data.append((ids_i, msk_i, out_i))
    val_data = []
    for i in range(n_va):
        ids_i = t_dict[f"va_ids_{i}"]
        msk_i = mx.ones_like(ids_i)
        out_i = t_dict[f"va_out_{i}"]
        val_data.append((ids_i, msk_i, out_i))
    del t_dict
    gc.collect()

    from mlx_video.models.wan_2.utils import load_t5_encoder

    print(f"=== Loading base T5 {in_path.name} (meta={tq_meta_str[:90]}...) ===", flush=True)
    enc = load_t5_encoder(in_path, cfg)

    # Freeze all quantized weights/scales/biases and token_embedding; unfreeze &
    # upcast only continuous modulation tensors (norms + pos_embedding, ~250K params).
    enc.freeze()
    for path, mod in enc.named_modules():
        if path == "token_embedding":
            continue
        if ("norm" in path or "pos_embedding" in path) and hasattr(mod, "weight"):
            mod.weight = mod.weight.astype(mx.float32)
            mod.unfreeze(keys=["weight"], recurse=False)
    mx.eval(enc.parameters())

    trainable_flat = mlx.utils.tree_flatten(enc.trainable_parameters())
    trainable_paths = [p for p, _ in trainable_flat]
    n_params = sum(v.size for _, v in trainable_flat)
    print(
        f"Trainable: {len(trainable_paths)} tensors ({n_params/1e6:.2f}M params) | "
        f"epochs={args.epochs} grad_accum={args.grad_accum} lr={args.lr:.1e}",
        flush=True,
    )

    def single_loss(model, ids_mx, msk_mx, tgt_bf):
        out = model(ids_mx, mask=msk_mx)[0].astype(mx.float32)
        t = tgt_bf.astype(mx.float32)
        t_var = mx.var(t) + 1e-6
        rel_mse = mx.mean((out - t) ** 2) / t_var
        if args.cos_weight > 0.0:
            out_n = out / (mx.linalg.norm(out, axis=-1, keepdims=True) + 1e-6)
            t_n = t / (mx.linalg.norm(t, axis=-1, keepdims=True) + 1e-6)
            cos_loss = 1.0 - mx.mean(mx.sum(out_n * t_n, axis=-1))
            return rel_mse + args.cos_weight * cos_loss
        return rel_mse

    val_and_grad_fn = nn.value_and_grad(enc, single_loss)

    steps_per_epoch = n_tr // args.grad_accum
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = min(4, max(1, total_steps // 10))
    lr_min = args.lr * 0.05

    def lr_at(step: int) -> float:
        if step < warmup_steps:
            return args.lr * float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return lr_min + 0.5 * (args.lr - lr_min) * (1.0 + math.cos(math.pi * progress))

    opt = optim.AdamW(learning_rate=lr_at(0), weight_decay=0.0)

    # Step 0 exact bfloat16 validation baseline
    base_rel, base_ncc, best_snap = eval_bf16_val(enc, val_data, trainable_paths)
    best_rel = base_rel
    best_step = 0
    print(f"[step   0/{total_steps}] bf16-verified val_rel={base_rel:.5f} val_ncc={base_ncc:.5f} (baseline)", flush=True)

    rng = np.random.default_rng(42)
    opt_step = 0
    t_start = time.time()
    inv_accum = 1.0 / float(args.grad_accum)

    for ep in range(args.epochs):
        order = rng.permutation(n_tr)
        for st_idx in range(steps_per_epoch):
            batch_ids = order[st_idx * args.grad_accum : (st_idx + 1) * args.grad_accum]
            accum_grads = None
            loss_sum = 0.0
            for idx_p in batch_ids:
                ids_i, msk_i, tgt_i = train_data[int(idx_p)]
                l_val, g_val = val_and_grad_fn(enc, ids_i, msk_i, tgt_i)
                g_scaled = mlx.utils.tree_map(lambda g: g * inv_accum, g_val)
                if accum_grads is None:
                    accum_grads = g_scaled
                else:
                    accum_grads = mlx.utils.tree_map(lambda a, b: a + b, accum_grads, g_scaled)
                mx.eval(l_val, accum_grads)
                loss_sum += float(l_val.item()) * inv_accum
                del g_val, g_scaled

            # Guard against NaN/Inf gradients
            bad = any(
                bool(mx.any(mx.isnan(g))) or bool(mx.any(mx.isinf(g)))
                for _, g in mlx.utils.tree_flatten(accum_grads)
            )
            if bad:
                print(f"[step {opt_step+1:3d}] SKIPPING non-finite gradient!", flush=True)
                del accum_grads
                mx.clear_cache()
                opt_step += 1
                continue

            clipped_grads, gnorm = tree_clip_grad_norm(accum_grads, 2.0)
            opt.learning_rate = mx.array(lr_at(opt_step), dtype=mx.float32)
            opt.update(enc, clipped_grads)
            mx.eval(enc.trainable_parameters(), opt.state, gnorm)
            gnorm_val = float(gnorm.item())
            del accum_grads, clipped_grads
            opt_step += 1

            if opt_step % args.val_every == 0 or opt_step == total_steps:
                v_rel, v_ncc, snap = eval_bf16_val(enc, val_data, trainable_paths)
                improved = v_rel < best_rel
                if improved:
                    best_rel = v_rel
                    best_step = opt_step
                    best_snap = snap
                else:
                    del snap
                mx.clear_cache()
                print(
                    f"[step {opt_step:3d}/{total_steps}] loss={loss_sum:.5f} gnorm={gnorm_val:.3f} lr={lr_at(opt_step-1):.2e} "
                    f"| val_rel={v_rel:.5f} val_ncc={v_ncc:.5f} {'*BEST*' if improved else ''} ({time.time()-t_start:.0f}s)",
                    flush=True,
                )

    # Restore best bfloat16-verified snapshot and save all weights
    enc.update(mlx.utils.tree_unflatten(list(best_snap.items())))
    mx.eval(enc.parameters())
    flat_save = dict(mlx.utils.tree_flatten(enc.parameters()))
    for k, v in flat_save.items():
        mx.eval(v)

    mx.save_safetensors(str(out_path), flat_save, metadata={"t5_quantization": tq_meta_str})
    mse_drop = 100.0 * (1.0 - (best_rel / base_rel) ** 2)
    print(
        f"DONE distilled {in_path.name} -> {out_path} ({out_path.stat().st_size/2**30:.2f} GiB) | "
        f"best step={best_step}: val_rel {base_rel:.5f} -> {best_rel:.5f} (MSE {mse_drop:+.1f}%) in {time.time()-t_start:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()

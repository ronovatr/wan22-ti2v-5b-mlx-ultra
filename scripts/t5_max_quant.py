#!/usr/bin/env python3
"""Full-rank max-fidelity & dynamic mixed-bit quantizer for Wan 2.2 UMT5-XXL T5.

Supports uniform bit widths (--preset uniform --bits {4,6,8}) as well as
knapsack sensitivity-allocated presets (--preset q4ultra, --preset q6ultra):
  1. Preserves 24 tiny T5RelativeEmbedding tables (96 KiB total) in bf16
     so head-wise relative biases are never corrupted by group sharing.
  2. Lossless AWQ channel smoothing across all 4 invariant boundaries per block:
       - norm1 -> attn.{q, k, v}
       - attn.v -> attn.o
       - norm2 -> ffn.{gate_proj, fc1}
       - ffn.fc1 -> ffn.fc2  (tames up to 481x GEGLU channel outliers)
  3. Full-rank per-group weighted Clip-GPTQ (group_size=32, damp=0.05,
     bit-width-tuned clip grids, signed-scale safe, RTN fallback guarantee)
     plus chunked GPU clip-search for token_embedding.
  4. Validation-gated 1D per-channel alignment on final norm.weight only.

Usage:
  python t5_max_quant.py --bf16-dir /path/to/bf16 --out /path/to/out.safetensors --preset q4ultra
"""
import argparse
import gc
import json
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import scipy.linalg

# Diverse multi-domain scene / camera / lighting / multilingual / negative clauses
# woven into 32 ~420-480 token training passages + 16 short prompts (100% disjoint from eval sets).
_SETTINGS = [
    "Along a wind-scoured Patagonian granite ridge under breaking dawn light, a solo alpinist in a frost-rimmed orange hardshell steps cautiously across wind-packed snow cornices above glacial valleys shrouded in blue mist.",
    "Inside a brass-lined Swiss horology workshop lit by an articulated tungsten bench lamp, gloved fingertips guide phosphor-bronze tweezers to seat a ruby pallet fork onto a microscopic ticking balance wheel.",
    "Over emerald terraced rice paddies in Ubud right after a tropical monsoon squall, low golden clouds reflect across flooded mirror basins while palm fronds drip rhythmic droplets into muddy footpaths.",
    "Deep within a basalt sea cave at low tide, ghostly cyan bioluminescent plankton pulse along gentle ripples beneath damp volcanic arches as distant Atlantic swells rumble outside the cavern mouth.",
    "Down a rain-slicked Shinjuku back alley after midnight, steam vents curl past red paper lanterns and vertical neon kanji signs, casting shattered crimson and chartreuse puddles across wet granite cobblestones.",
    "Across golden Kazakhstani steppe grassland in late October afternoon light, a wild herd of bay and dappled horses thunders rightward, trailing backlit amber dust plumes and rhythmic hoofbeat vibrations.",
    "High above a slate-gray Norwegian fjord dotted with moss-covered skerries, a vintage butter-yellow floatplane skims along mirror water until widening silver twin wakes fracture the mountain reflection.",
    "Inside an automated automotive assembly bay bathed in cool steel mercury vapor lamps, synchronized six-axis articulated robotic arms spray arcs of white-hot incandescent sparks along a brushed aluminum unibody.",
    "Beneath cathedral-tall spruce and cedar trunks in the Olympic Peninsula rainforest, shafts of humid morning mist slice through emerald sword ferns and velvety chartreuse moss drapery covering rotting nurse logs.",
    "Along rugged black rhyolite cliffs in northern Scotland during a winter gale, towering Atlantic swells detonate into churning white sea foam while fulmars tilt motionless in fierce updrafts.",
    "Inside a sunlit Venetian glassblowing furnace studio, a master artisan rotates a molten honey-orange gather on a heavy steel blowpipe while blackbody heat shimmers in front of brick kiln doors.",
    "Within a tranquil Kyoto bamboo grove at sunrise, pale amber light filters vertically between swaying jade stalks while gravel raked in concentric Zen ripples frames weathered stone lanterns.",
    "Over winding red Navajo sandstone slot canyons at solar noon, a razor-thin vertical beam drops two hundred feet onto rippled mineral dust, filling shadowed stratified alcoves with warm bounced ochre and violet.",
    "On the flooded floor of a salt flat in Uyuni at twilight, fading magenta clouds mirror seamlessly beneath ankle-deep brine while distant volcanic cones dissolve into crisp violet silhouette.",
    "Inside a medieval stone blacksmith forge thick with cedar woodsmoke, heavy sledgehammers flatten glowing cherry-red steel billets over a scarred iron anvil amidst cascading orange cinder trails.",
    "Across the dusty silver crater rim of an airless lunar mare, two space-suited astronauts lean over a magnetized titanium chessboard while the crescent blue Earth hovers starkly in starless blackness.",
]

_ACTIONS_AND_PHYSICS = [
    "Slow anamorphic pan left-to-right on a fluid dampened tripod head, preserving micro-contrast across billowing fabric folds, drifting moisture aerosols, and sharp foreground specular highlights with shallow f/2.0 optical bokeh.",
    "Smooth stabilized gimbal push-in at forty-eight frames per second slowed smoothly to twenty-four, tracking natural hair flutter, swirling thermal convection currents, and intricate fluid surface tension ripples.",
    "Macro probe-lens dolly glide centimeters above textured surfaces, revealing crystalline ice sublimation, viscous honey ribbon folding, fine suspended dust motes illuminated in crisp rim backlight, and realistic depth rolloff.",
    "Steadicam medium tracking shot weaving fluidly behind the main subject while foreground architectural columns wipe swiftly across the frame, maintaining organic handheld breathing and subtle natural motion blur.",
    "High-shutter tele-compression telephoto perspective from two hundred meters away, flattening atmospheric heat haze over shimmering metal roofs while flocks of starlings wheel simultaneously in tight silver murmurations.",
    "Static locked-off architectural composition on medium-format digital film aesthetic, capturing twenty seconds of subtle environmental evolution: creeping cloud shadows, rippling reflection caustics, and wind-bent tall grasses.",
    "Overhead top-down drone nadir orbit rising steadily through shifting cumulus layers, transitioning cleanly from intimate tactile surface detail to expansive geographic scale with rock-steady horizon stabilization.",
    "Intimate candlelit close-up profile catching subtle pupil dilation, rising wispy incense threads folding into helical vortices, and soft subsurface skin scattering against deep velvet shadows without artificial sharpening.",
]

_STYLE_AND_NEGATIVE = [
    "35mm Kodak Vision3 500T photochemical grain structure, naturalistic filmic highlight rolloff, accurate skin tones, cool teal shadow density balanced against warm tungsten practical sources, unclipped highlight latitude.",
    "Documentary observational cinema style, raw natural available overcast daylight, zero synthetic bloom, authentic surface imperfections, weathered patina, grounded physical weight, crisp acoustic-feeling motion cadence.",
    "Low-key chiaroscuro studio cinematography, negative fill sculpting sharp cheekbone geometry, soft overhead silk book-light key, subtle chromatic aberration near frame corners, restrained muted earth and slate palette.",
    "Vibrant natural National Geographic wildlife color rendition, crystal-clear polarized water transparency, fast micro-droplet freeze, clean feather vane resolution, unhurried contemplative editorial pacing.",
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合。",
    "薄明の霧に包まれた静かな港町、濡れた石畳に反射する暖色の街灯、木造の小舟が穏やかに揺れる水面、細部まで鮮明なフィルム撮影、自然な被写界深度、滑らかなカメラワーク。",
    "El viento del atardecer levanta polvo dorado sobre los adoquines antiguos de una plaza silenciosa mientras las sombras largas se deslizan lentamente por las fachadas de piedra caliza.",
    "Sous une pluie fine d'automne, les reflets dorés des réverbères tremblent sur le bitume sombre tandis qu'un cycliste traverse calmement le pont métallique enveloppé de brume matinale.",
    "Avoid blurry compression blocks, frozen motionless frames, distorted anatomy, harsh blown highlights, synthetic plastic textures, flickering frame jitter, muddy washed-out blacks, awkward cropping, watermark text artifacts.",
    "清晨漓江山水间薄雾缭绕，青绿喀斯特山峦倒映在如镜的江面上，竹筏缓缓划破平静水波，自然柔和日光，超高清晰度写实影视摄影质感。",
]

_SHORT_PROMPTS = [
    "A candle flame flickers softly in a dark library, warm amber bokeh, shallow depth of field.",
    "Neon reflections shimmer across rain-soaked city pavement at midnight, static wide shot.",
    "Mist drifts slowly over pine-covered mountain peaks at sunrise, peaceful golden light.",
    "Close-up of espresso crema swirling inside a glass cup, dramatic dark studio lighting.",
    "A fox steps carefully across fresh winter snow, crisp morning light, telephoto lens.",
    "Colorful koi fish swim lazily beneath lily pads in a clear stone garden pond.",
    "White linen curtains billow gently beside an open Mediterranean window, bright afternoon.",
    "Sparks fly off a blacksmith hammer inside a smoky medieval workshop, slow motion.",
    "A subway train rushes past a tiled underground platform with warm fluorescent light.",
    "Ocean spray rises into golden sunset mist above dark volcanic sea cliffs.",
    "Autumn maple leaves float down onto calm dark forest water, soft overcast light.",
    "A hummingbird hovers beside a crimson hibiscus flower, wings frozen at high shutter speed.",
    "雨夜街头霓虹倒映在水洼中，行人撑伞走过，电影质感。",
    "朝日差しが差し込む竹林の中を風が吹き抜ける、静かな映像。",
    "Overexposed blurry clouds, static frozen frame, plastic texture, distorted fingers.",
    "Clouds rush swiftly across a starry desert canyon sky in crisp night timelapse.",
]


def build_calib_prompts() -> tuple[list[str], list[str]]:
    """Build 32 dense passages + 16 short prompts for train (>=14k toks) and 4 val prompts."""
    train = []
    n_set = len(_SETTINGS)
    n_act = len(_ACTIONS_AND_PHYSICS)
    n_sty = len(_STYLE_AND_NEGATIVE)
    for i in range(32):
        parts = [
            _SETTINGS[i % n_set],
            _ACTIONS_AND_PHYSICS[(i * 3) % n_act],
            _STYLE_AND_NEGATIVE[(i * 5) % n_sty],
            _SETTINGS[(i + 5) % n_set],
            _ACTIONS_AND_PHYSICS[(i * 3 + 3) % n_act],
            _STYLE_AND_NEGATIVE[(i * 5 + 4) % n_sty],
            _SETTINGS[(i + 11) % n_set],
            _STYLE_AND_NEGATIVE[(i * 7 + 2) % n_sty],
        ]
        train.append(" ".join(parts))
    train.extend(_SHORT_PROMPTS)

    val = [
        "A vintage steam locomotive crossing a stone viaduct in autumn mist, plumes of white steam trailing across russet pine slopes, smooth aerial drone pan, natural overcast daylight.",
        "Soft studio chiaroscuro over a ceramic vase holding wilted white peonies on weathered oak, linen drapes stirring gently in an unseen breeze, medium format film look.",
        "High-speed close-up of dark ink blooming inside clear aquarium water like storm clouds, backlit porcelain white backdrop, silky fluid turbulence, razor-sharp edges.",
        "俯拍视角下，一叶木舟划破清晨静谧的漓江薄雾，远处喀斯特山峰层峦叠嶂，水面波纹缓缓散开，中国水墨意境与写实光影结合。",
    ]
    return train, val


ALPHAS_AWQ = (0.2, 0.35, 0.5, 0.65, 0.8)
TOP8_BLOCKS = {0, 1, 3, 7, 13, 14, 15, 18}
TOP10_BLOCKS = {0, 1, 3, 7, 8, 12, 13, 14, 15, 18}


def clip_alphas_for_bits(bits: int) -> tuple[float, ...]:
    if bits <= 4:
        return (0.96, 0.92, 0.86, 0.78)
    if bits <= 6:
        return (0.98, 0.96, 0.92)
    return (0.98, 0.96)


def build_layer_bits_map(preset: str, base_bits: int, n_blocks: int, incl_embed: bool) -> dict[str, int]:
    """Return {layer_path: bits} mapping for uniform or sensitivity-allocated ultra presets."""
    lb: dict[str, int] = {}
    if preset == "q4ultra":
        if incl_embed:
            lb["token_embedding"] = 6
        for b in range(n_blocks):
            pfx = f"blocks.{b}."
            lb[f"{pfx}attn.q"] = 6 if b in TOP8_BLOCKS else 4
            lb[f"{pfx}attn.k"] = 6 if b in TOP8_BLOCKS else 4
            lb[f"{pfx}attn.v"] = 6
            lb[f"{pfx}attn.o"] = 6
            lb[f"{pfx}ffn.gate_proj"] = 4
            lb[f"{pfx}ffn.fc1"] = 4
            lb[f"{pfx}ffn.fc2"] = 6
    elif preset == "q6ultra":
        if incl_embed:
            lb["token_embedding"] = 8
        for b in range(n_blocks):
            pfx = f"blocks.{b}."
            lb[f"{pfx}attn.q"] = 8
            lb[f"{pfx}attn.k"] = 8
            lb[f"{pfx}attn.v"] = 8
            lb[f"{pfx}attn.o"] = 8
            lb[f"{pfx}ffn.gate_proj"] = 6
            lb[f"{pfx}ffn.fc1"] = 6
            lb[f"{pfx}ffn.fc2"] = 8 if b in TOP10_BLOCKS else 6
    else:
        if incl_embed:
            lb["token_embedding"] = base_bits
        for b in range(n_blocks):
            pfx = f"blocks.{b}."
            for lname in ("attn.q", "attn.k", "attn.v", "attn.o", "ffn.gate_proj", "ffn.fc1", "ffn.fc2"):
                lb[f"{pfx}{lname}"] = base_bits
    return lb


def load_wan_config(model_dir: Path):
    from mlx_video.models.wan_2.config import WanModelConfig

    with open(model_dir / "config.json") as f:
        d = json.load(f)
    d.pop("quantization", None)
    for key in ("patch_size", "vae_stride", "window_size", "sample_guide_scale"):
        if key in d and isinstance(d[key], list):
            d[key] = tuple(d[key])
    return WanModelConfig(
        **{k: v for k, v in d.items() if k in WanModelConfig.__dataclass_fields__}
    )


def compute_hinv_u(H_f64: np.ndarray, damp_perc: float = 0.05) -> np.ndarray:
    """Fast upper-triangular Cholesky factor of (H + damp*I)^-1 via scipy dpotri."""
    dim = H_f64.shape[0]
    H = H_f64.astype(np.float64, copy=True)
    dead = np.diag(H) <= 0.0
    if np.any(dead):
        H[dead, dead] = 1.0
    mean_diag = float(np.mean(np.diag(H)))
    if mean_diag <= 0.0:
        mean_diag = 1.0

    idx = np.arange(dim)
    iu = np.triu_indices(dim, 1)
    for mult in (1.0, 5.0, 10.0, 25.0, 100.0):
        H_try = H.copy()
        H_try[idx, idx] += damp_perc * mult * mean_diag
        try:
            c, _ = scipy.linalg.cho_factor(H_try, lower=True, check_finite=False)
            Hinv, info = scipy.linalg.lapack.dpotri(c, lower=1)
            if info != 0:
                continue
            Hinv[iu] = Hinv.T[iu]
            try:
                return np.linalg.cholesky(Hinv).T.astype(np.float32)
            except np.linalg.LinAlgError:
                Hinv[idx, idx] += 1e-6 * max(float(np.mean(np.diag(Hinv))), 1e-12)
                return np.linalg.cholesky(Hinv).T.astype(np.float32)
        except (scipy.linalg.LinAlgError, np.linalg.LinAlgError):
            continue
    raise RuntimeError(f"Cholesky/dpotri failed for dim={dim}")


def quad_loss(dW: np.ndarray, H_f64: np.ndarray) -> float:
    dW64 = dW.astype(np.float64)
    return float(np.sum((dW64 @ H_f64) * dW64))


def rtn_quant_dequant(W_np: np.ndarray, bits: int, gs: int):
    w_bf = mx.array(W_np.astype(np.float32)).astype(mx.bfloat16)
    q, s, b = mx.quantize(w_bf, group_size=gs, bits=bits)
    dq = mx.dequantize(q, s, b, group_size=gs, bits=bits, dtype=mx.float32)
    mx.eval(q, s, b, dq)
    return q, s, b, np.array(dq, dtype=np.float32)


def best_clip_group(W1_np: np.ndarray, sal_grp: np.ndarray, bits: int, gs: int):
    """Per-group weighted clip search on MLX GPU for one gs-column slice."""
    clip_alphas = clip_alphas_for_bits(bits)
    w_f32 = mx.array(W1_np, dtype=mx.float32)
    s_w = mx.array(sal_grp, dtype=mx.float32)[None, :]
    mn = mx.min(w_f32, axis=-1, keepdims=True)
    mx_ = mx.max(w_f32, axis=-1, keepdims=True)
    c = mx.mean(w_f32, axis=-1, keepdims=True)
    d_lo = c - mn
    d_hi = mx_ - c

    best_lo = mn
    best_hi = mx_
    q0, sc0, bi0 = mx.quantize(w_f32.astype(mx.bfloat16), group_size=gs, bits=bits)
    dq0 = mx.dequantize(q0, sc0, bi0, group_size=gs, bits=bits, dtype=mx.float32)
    best_err = mx.sum(((w_f32 - dq0) ** 2) * s_w, axis=-1, keepdims=True)

    for a in clip_alphas:
        lo = c - a * d_lo
        hi = c + a * d_hi
        wc = mx.clip(w_f32, lo, hi).astype(mx.bfloat16)
        q, sc, bi = mx.quantize(wc, group_size=gs, bits=bits)
        dq = mx.dequantize(q, sc, bi, group_size=gs, bits=bits, dtype=mx.float32)
        err = mx.sum(((w_f32 - dq) ** 2) * s_w, axis=-1, keepdims=True)
        take = err < best_err
        best_err = mx.where(take, err, best_err)
        best_lo = mx.where(take, lo, best_lo)
        best_hi = mx.where(take, hi, best_hi)

    wc_best = mx.clip(w_f32, best_lo, best_hi).astype(mx.bfloat16)
    _, sc_b, bi_b = mx.quantize(wc_best, group_size=gs, bits=bits)
    mx.eval(sc_b, bi_b)
    return (
        np.array(sc_b.astype(mx.float32))[:, 0],
        np.array(bi_b.astype(mx.float32))[:, 0],
    )


def clip_gptq_mlx(
    W_np: np.ndarray,
    Hinv_u: np.ndarray,
    H_f64: np.ndarray,
    bits: int,
    gs: int,
):
    """Clip-GPTQ with MLX signed-scale support and RTN fallback guarantee."""
    q_rtn, s_rtn, b_rtn, dq_rtn = rtn_quant_dequant(W_np, bits=bits, gs=gs)
    loss_rtn = quad_loss(dq_rtn - W_np, H_f64)

    W = W_np.astype(np.float32, copy=True)
    in_dim = W.shape[1]
    assert in_dim % gs == 0
    diag_h = np.maximum(np.diag(H_f64), 1e-12).astype(np.float32)
    Q = np.zeros_like(W)
    maxq = float((1 << bits) - 1)

    for i1 in range(0, in_dim, gs):
        i2 = i1 + gs
        W1 = W[:, i1:i2].copy()
        Q1 = np.zeros_like(W1)
        Err1 = np.zeros_like(W1)
        Hinv1 = Hinv_u[i1:i2, i1:i2]

        scale, bias = best_clip_group(W1, diag_h[i1:i2], bits=bits, gs=gs)
        nz = np.abs(scale) > 0.0
        safe_s = np.where(nz, scale, 1.0)

        for j in range(gs):
            wc = W1[:, j]
            q_int = np.clip(np.rint((wc - bias) / safe_s), 0.0, maxq)
            qc = np.where(nz, q_int * scale + bias, bias)
            Q1[:, j] = qc
            err = (wc - qc) / Hinv1[j, j]
            W1[:, j:] -= np.outer(err, Hinv1[j, j:])
            Err1[:, j] = err

        Q[:, i1:i2] = Q1
        if i2 < in_dim:
            W[:, i2:] -= Err1 @ Hinv_u[i1:i2, i2:]

    q_u32, s_mx, b_mx, dq_gptq = rtn_quant_dequant(Q, bits=bits, gs=gs)
    loss_gptq = quad_loss(dq_gptq - W_np, H_f64)
    if loss_gptq < loss_rtn:
        return q_u32, s_mx, b_mx, loss_rtn, loss_gptq
    return q_rtn, s_rtn, b_rtn, loss_rtn, loss_rtn


def quantize_embedding_clipped(emb_bf16: mx.array, bits: int, gs: int, chunk_rows: int = 4096):
    """Chunked vectorized per-group clip search on Metal GPU for token_embedding."""
    clip_alphas = clip_alphas_for_bits(bits)
    n_rows, dim = emb_bf16.shape
    assert dim % gs == 0
    n_groups = dim // gs

    q_parts, s_parts, b_parts = [], [], []
    rtn_mse_sum = 0.0
    opt_mse_sum = 0.0

    for i0 in range(0, n_rows, chunk_rows):
        i1 = min(i0 + chunk_rows, n_rows)
        rows = i1 - i0
        w_f32 = emb_bf16[i0:i1].astype(mx.float32).reshape(rows * n_groups, gs)
        mn = mx.min(w_f32, axis=-1, keepdims=True)
        mx_ = mx.max(w_f32, axis=-1, keepdims=True)
        c = mx.mean(w_f32, axis=-1, keepdims=True)
        d_lo = c - mn
        d_hi = mx_ - c

        best_lo = mn
        best_hi = mx_
        q0, sc0, bi0 = mx.quantize(w_f32.astype(mx.bfloat16), group_size=gs, bits=bits)
        dq0 = mx.dequantize(q0, sc0, bi0, group_size=gs, bits=bits, dtype=mx.float32)
        best_err = mx.sum((w_f32 - dq0) ** 2, axis=-1, keepdims=True)
        rtn_err_sum = mx.sum(best_err)

        for a in clip_alphas:
            lo = c - a * d_lo
            hi = c + a * d_hi
            wc = mx.clip(w_f32, lo, hi).astype(mx.bfloat16)
            q, sc, bi = mx.quantize(wc, group_size=gs, bits=bits)
            dq = mx.dequantize(q, sc, bi, group_size=gs, bits=bits, dtype=mx.float32)
            err = mx.sum((w_f32 - dq) ** 2, axis=-1, keepdims=True)
            take = err < best_err
            best_err = mx.where(take, err, best_err)
            best_lo = mx.where(take, lo, best_lo)
            best_hi = mx.where(take, hi, best_hi)

        wc_best = mx.clip(w_f32, best_lo, best_hi).astype(mx.bfloat16).reshape(rows, dim)
        q_b, sc_b, bi_b = mx.quantize(wc_best, group_size=gs, bits=bits)
        opt_err_sum = mx.sum(best_err)
        mx.eval(q_b, sc_b, bi_b, rtn_err_sum, opt_err_sum)
        rtn_mse_sum += float(rtn_err_sum.item())
        opt_mse_sum += float(opt_err_sum.item())
        q_parts.append(q_b)
        s_parts.append(sc_b)
        b_parts.append(bi_b)

    q_all = mx.concatenate(q_parts, axis=0)
    s_all = mx.concatenate(s_parts, axis=0)
    b_all = mx.concatenate(b_parts, axis=0)
    mx.eval(q_all, s_all, b_all)
    gain = 100.0 * (1.0 - opt_mse_sum / max(rtn_mse_sum, 1e-12))
    print(f"[stage 0] token_embedding q{bits} g{gs}: elem_sq_err {rtn_mse_sum:.2f} -> {opt_mse_sum:.2f} (-{gain:.1f}%)", flush=True)
    return q_all, s_all, b_all


def accum_gram(
    x_list: list[mx.array],
    train_idx: list[int],
    col_slice: slice | None = None,
) -> np.ndarray:
    """Compute E[x^T x] in float64 across unpadded [1, L_p, D] train sequences."""
    sample = x_list[0]
    dim = sample.shape[-1] if col_slice is None else (col_slice.stop - col_slice.start)
    H = np.zeros((dim, dim), dtype=np.float64)
    n_tok = 0
    for idx in train_idx:
        x = x_list[idx][0]
        if col_slice is not None:
            x = x[:, col_slice]
        x = x.astype(mx.float32)
        hh = mx.matmul(x.T, x)
        mx.eval(hh)
        H += np.array(hh, dtype=np.float64)
        n_tok += x.shape[0]
    return H / float(n_tok)


def accum_diag_gram(x_list: list[mx.array], train_idx: list[int]) -> np.ndarray:
    """Compute E[x^2] per channel in float64 over unpadded [1, L_p, D] train sequences."""
    dim = x_list[0].shape[-1]
    acc = np.zeros((dim,), dtype=np.float64)
    n_tok = 0
    for idx in train_idx:
        x = x_list[idx][0].astype(mx.float32)
        s2 = mx.sum(x * x, axis=0)
        mx.eval(s2)
        acc += np.array(s2, dtype=np.float64)
        n_tok += x.shape[0]
    return acc / float(n_tok)


def select_norm_awq_scale(
    W_list: list[np.ndarray],
    bits_list: list[int],
    H_f64: np.ndarray,
    norm_w_np: np.ndarray,
    gs: int,
    min_gain_frac: float = 0.02,
):
    """Select shared AWQ smoothing vector sc for norm -> mixed-bit multi-linear fanout."""
    base_loss = 0.0
    for W, bw in zip(W_list, bits_list):
        _, _, _, dq0 = rtn_quant_dequant(W, bits=bw, gs=gs)
        base_loss += quad_loss(dq0 - W, H_f64)

    s_x = np.sqrt(np.maximum(np.diag(H_f64), 1e-12))
    s_w = np.zeros((H_f64.shape[0],), dtype=np.float64)
    for W in W_list:
        s_w = np.maximum(s_w, np.max(np.abs(W), axis=0))
    s_w += 1e-6

    best_loss = base_loss * (1.0 - min_gain_frac)
    best_s = None
    norm_abs = np.abs(norm_w_np)

    for alpha in ALPHAS_AWQ:
        sc = (s_x ** alpha) / (s_w ** (1.0 - alpha))
        sc = sc / np.exp(np.mean(np.log(np.maximum(sc, 1e-12))))
        sc = np.clip(sc, 0.05, 20.0).astype(np.float32)
        nw_new = norm_abs / sc
        if np.any((norm_abs > 0) & (nw_new < 1e-5)) or np.any(nw_new > 1e4):
            continue

        H_sc = (H_f64 / sc[:, None]) / sc[None, :]
        loss = 0.0
        for W, bw in zip(W_list, bits_list):
            W_sc = W * sc[None, :]
            _, _, _, dq_sc = rtn_quant_dequant(W_sc, bits=bw, gs=gs)
            loss += quad_loss(dq_sc - W_sc, H_sc)
        if loss < best_loss:
            best_loss = loss
            best_s = sc
    return best_s, base_loss, best_loss


def select_downstream_awq_scale(
    W_down: np.ndarray,
    diag_down: np.ndarray,
    bits: int,
    gs: int,
    min_gain_frac: float = 0.05,
):
    """Select smoothing vector sc for v->o or fc1->fc2 using diagonal Hessian."""
    def diag_loss(W_cur: np.ndarray, d_h: np.ndarray) -> float:
        _, _, _, dq = rtn_quant_dequant(W_cur, bits=bits, gs=gs)
        diff = (dq - W_cur).astype(np.float64)
        return float(np.sum((diff * diff) * d_h[None, :]))

    base_loss = diag_loss(W_down, diag_down)
    s_x = np.sqrt(np.maximum(diag_down, 1e-12))
    s_w = np.max(np.abs(W_down), axis=0).astype(np.float64) + 1e-6

    best_loss = base_loss * (1.0 - min_gain_frac)
    best_s = None
    for alpha in ALPHAS_AWQ:
        sc = (s_x ** alpha) / (s_w ** (1.0 - alpha))
        sc = sc / np.exp(np.mean(np.log(np.maximum(sc, 1e-12))))
        sc = np.clip(sc, 0.05, 20.0).astype(np.float32)
        W_sc = W_down * sc[None, :]
        d_sc = diag_down / (sc.astype(np.float64) ** 2)
        loss = diag_loss(W_sc, d_sc)
        if loss < best_loss:
            best_loss = loss
            best_s = sc
    return best_s, base_loss, best_loss


def qlinear_from_packed(
    q: mx.array,
    s: mx.array,
    b: mx.array,
    bits: int,
    gs: int,
    in_dim: int,
    out_dim: int,
) -> nn.QuantizedLinear:
    ql = nn.QuantizedLinear(in_dim, out_dim, bias=False, group_size=gs, bits=bits)
    ql.weight = q
    ql.scales = s
    ql.biases = b
    mx.eval(ql.parameters())
    return ql


def run_attention(
    x_in_list: list[mx.array],
    pos_bias_max: mx.array,
    q_proj,
    k_proj,
    v_proj,
    num_heads: int = 64,
    head_dim: int = 64,
) -> list[mx.array]:
    """Run T5 unpadded unscaled float32-softmax attention across all prompts."""
    out = []
    for x_in in x_in_list:
        b, L, _ = x_in.shape
        q = q_proj(x_in).reshape(b, L, num_heads, head_dim).transpose(0, 2, 1, 3)
        k = k_proj(x_in).reshape(b, L, num_heads, head_dim).transpose(0, 2, 1, 3)
        v = v_proj(x_in).reshape(b, L, num_heads, head_dim).transpose(0, 2, 1, 3)
        attn = (
            q.astype(mx.float32) @ k.astype(mx.float32).transpose(0, 1, 3, 2)
            + pos_bias_max[:, :, :L, :L]
        )
        attn = mx.softmax(attn, axis=-1).astype(q.dtype)
        v_out = (attn @ v).transpose(0, 2, 1, 3).reshape(b, L, num_heads * head_dim)
        mx.eval(v_out)
        out.append(v_out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bf16-dir", required=True, help="Directory with bf16 t5_encoder.safetensors and config.json")
    ap.add_argument("--out", required=True, help="Output quantized .safetensors path")
    ap.add_argument("--preset", default="uniform", choices=["uniform", "q4ultra", "q6ultra"])
    ap.add_argument("--bits", type=int, default=4, choices=[4, 6, 8], help="Used when --preset uniform")
    ap.add_argument("--group-size", type=int, default=32)
    ap.add_argument("--damp", type=float, default=0.05)
    ap.add_argument("--keep-embedding", action="store_true", help="Keep token_embedding in exact bf16")
    args = ap.parse_args()

    t_start = time.time()
    mx.set_cache_limit(2 * 1024**3)
    bf16_dir = Path(args.bf16_dir)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    gs = args.group_size
    incl_embed = not args.keep_embedding

    from transformers import AutoTokenizer
    from mlx_video.models.wan_2.text_encoder import T5RelativeEmbedding
    from mlx_video.models.wan_2.utils import _clean_text

    cfg = load_wan_config(bf16_dir)
    dim = cfg.t5_dim
    dim_attn = cfg.t5_dim_attn
    dim_ffn = cfg.t5_dim_ffn
    num_heads = cfg.t5_num_heads
    head_dim = dim_attn // num_heads
    n_blocks = cfg.t5_num_layers
    n_buckets = cfg.t5_num_buckets
    text_len = cfg.text_len

    default_bits = 4 if args.preset == "q4ultra" else (6 if args.preset == "q6ultra" else args.bits)
    layer_bits = build_layer_bits_map(args.preset, args.bits, n_blocks, incl_embed)

    train_prompts, val_prompts = build_calib_prompts()
    all_prompts = train_prompts + val_prompts
    n_train = len(train_prompts)
    n_prompts = len(all_prompts)
    train_idx = list(range(n_train))
    val_idx = list(range(n_train, n_prompts))

    tok = AutoTokenizer.from_pretrained("google/umt5-xxl")
    ids_list, seq_lens = [], []
    for pr in all_prompts:
        toks = tok(
            _clean_text(pr),
            max_length=text_len,
            padding=False,
            truncation=True,
            return_tensors="np",
        )
        ids_mx = mx.array(toks["input_ids"])
        mx.eval(ids_mx)
        ids_list.append(ids_mx)
        seq_lens.append(int(ids_mx.shape[1]))

    total_tr_tok = sum(seq_lens[i] for i in train_idx)
    total_va_tok = sum(seq_lens[i] for i in val_idx)
    max_L = max(seq_lens)
    print(
        f"=== t5_max_quant (full-rank): preset={args.preset} gs={gs} damp={args.damp} incl_embed={incl_embed} "
        f"| {n_train} train ({total_tr_tok} toks, max_L={max_L}) / {len(val_idx)} val ({total_va_tok} toks) ===",
        flush=True,
    )
    assert total_tr_tok >= 12000, f"Expected >=12000 train tokens for full-rank Hessians, got {total_tr_tok}"

    bf16_raw = mx.load(str(bf16_dir / "t5_encoder.safetensors"))
    out_tensors: dict[str, mx.array] = {}

    # Stage 0: Token embedding
    tok_emb_bf = bf16_raw.pop("token_embedding.weight")
    x_bf = []
    for p_idx in range(n_prompts):
        xb = tok_emb_bf[ids_list[p_idx]]
        mx.eval(xb)
        x_bf.append(xb)

    if incl_embed:
        emb_bits = layer_bits["token_embedding"]
        tq_w, tq_s, tq_b = quantize_embedding_clipped(tok_emb_bf, bits=emb_bits, gs=gs)
        out_tensors["token_embedding.weight"] = tq_w
        out_tensors["token_embedding.scales"] = tq_s
        out_tensors["token_embedding.biases"] = tq_b
        x_q = []
        for p_idx in range(n_prompts):
            idx_1d = ids_list[p_idx][0]
            rows_bf = mx.dequantize(
                tq_w[idx_1d],
                tq_s[idx_1d],
                tq_b[idx_1d],
                group_size=gs,
                bits=emb_bits,
                dtype=mx.bfloat16,
            )[None, :, :]
            mx.eval(rows_bf)
            x_q.append(rows_bf)
        del tq_w, tq_s, tq_b
    else:
        out_tensors["token_embedding.weight"] = tok_emb_bf
        x_q = [x for x in x_bf]
        print("[stage 0] token_embedding kept in bfloat16", flush=True)

    del tok_emb_bf, ids_list
    gc.collect()
    mx.clear_cache()

    gelu_act = nn.GELU(approx="tanh")
    smooth_counts = {"norm1": 0, "attn_vo": 0, "norm2": 0, "ffn_gate_fc2": 0}
    cum_rtn = 0.0
    cum_opt = 0.0

    def make_bf_linear(w: mx.array, in_d: int, out_d: int) -> nn.Linear:
        lin = nn.Linear(in_d, out_d, bias=False)
        lin.weight = w
        mx.eval(lin.weight)
        return lin

    for b in range(n_blocks):
        tb = time.time()
        pfx = f"blocks.{b}."

        pos_w = bf16_raw.pop(f"{pfx}pos_embedding.embedding.weight")
        # Always preserve the 96 KiB pos_embedding table in exact bf16.
        out_tensors[f"{pfx}pos_embedding.embedding.weight"] = pos_w
        pos_mod = T5RelativeEmbedding(n_buckets, num_heads, bidirectional=True)
        pos_mod.embedding.weight = pos_w
        pos_bias_max = pos_mod(max_L, max_L).astype(mx.float32)
        mx.eval(pos_bias_max)
        del pos_mod, pos_w

        norm1_w_bf = bf16_raw.pop(f"{pfx}norm1.weight")
        norm2_w_bf = bf16_raw.pop(f"{pfx}norm2.weight")
        w_q_mx = bf16_raw.pop(f"{pfx}attn.q.weight")
        w_k_mx = bf16_raw.pop(f"{pfx}attn.k.weight")
        w_v_mx = bf16_raw.pop(f"{pfx}attn.v.weight")
        w_o_mx = bf16_raw.pop(f"{pfx}attn.o.weight")
        w_g_mx = bf16_raw.pop(f"{pfx}ffn.gate_proj.weight")
        w_fc1_mx = bf16_raw.pop(f"{pfx}ffn.fc1.weight")
        w_fc2_mx = bf16_raw.pop(f"{pfx}ffn.fc2.weight")

        bq = layer_bits[f"{pfx}attn.q"]
        bk = layer_bits[f"{pfx}attn.k"]
        bv = layer_bits[f"{pfx}attn.v"]
        bo = layer_bits[f"{pfx}attn.o"]
        bg = layer_bits[f"{pfx}ffn.gate_proj"]
        bf1 = layer_bits[f"{pfx}ffn.fc1"]
        bf2 = layer_bits[f"{pfx}ffn.fc2"]

        # 1. Capture exact bf16 block reference trajectory + diagonal AWQ stats
        n1_bf = []
        for p_idx in range(n_prompts):
            t = mx.fast.rms_norm(x_bf[p_idx], norm1_w_bf, 1e-6)
            mx.eval(t)
            n1_bf.append(t)

        lin_q_bf = make_bf_linear(w_q_mx, dim, dim_attn)
        lin_k_bf = make_bf_linear(w_k_mx, dim, dim_attn)
        lin_v_bf = make_bf_linear(w_v_mx, dim, dim_attn)
        lin_o_bf = make_bf_linear(w_o_mx, dim_attn, dim)

        vout_bf = run_attention(
            n1_bf, pos_bias_max, lin_q_bf, lin_k_bf, lin_v_bf, num_heads, head_dim
        )
        del n1_bf, lin_q_bf, lin_k_bf, lin_v_bf
        diag_vout_bf = accum_diag_gram(vout_bf, train_idx)

        x_mid_bf = []
        for p_idx in range(n_prompts):
            t = x_bf[p_idx] + lin_o_bf(vout_bf[p_idx])
            mx.eval(t)
            x_mid_bf.append(t)
        del vout_bf, lin_o_bf, x_bf

        n2_bf = []
        for p_idx in range(n_prompts):
            t = mx.fast.rms_norm(x_mid_bf[p_idx], norm2_w_bf, 1e-6)
            mx.eval(t)
            n2_bf.append(t)

        lin_g_bf = make_bf_linear(w_g_mx, dim, dim_ffn)
        lin_fc1_bf = make_bf_linear(w_fc1_mx, dim, dim_ffn)
        lin_fc2_bf = make_bf_linear(w_fc2_mx, dim_ffn, dim)

        ffn_mid_bf = []
        x_next_bf = []
        for p_idx in range(n_prompts):
            fm = lin_fc1_bf(n2_bf[p_idx]) * gelu_act(lin_g_bf(n2_bf[p_idx]))
            xn = x_mid_bf[p_idx] + lin_fc2_bf(fm)
            mx.eval(fm, xn)
            ffn_mid_bf.append(fm)
            x_next_bf.append(xn)
        diag_ffn_bf = accum_diag_gram(ffn_mid_bf, train_idx)
        del n2_bf, x_mid_bf, ffn_mid_bf, lin_g_bf, lin_fc1_bf, lin_fc2_bf
        mx.clear_cache()

        # 2. Attention stage on x_q
        norm1_w_q = norm1_w_bf
        n1_q = []
        for p_idx in range(n_prompts):
            t = mx.fast.rms_norm(x_q[p_idx], norm1_w_q, 1e-6)
            mx.eval(t)
            n1_q.append(t)
        H_n1_q = accum_gram(n1_q, train_idx)

        W_q = np.array(w_q_mx.astype(mx.float32), dtype=np.float32)
        W_k = np.array(w_k_mx.astype(mx.float32), dtype=np.float32)
        W_v = np.array(w_v_mx.astype(mx.float32), dtype=np.float32)
        del w_q_mx, w_k_mx, w_v_mx

        # AWQ Smoothing #1: norm1 -> attn.{q, k, v}
        norm1_np = np.array(norm1_w_bf.astype(mx.float32), dtype=np.float32)
        s_n1, _, _ = select_norm_awq_scale([W_q, W_k, W_v], [bq, bk, bv], H_n1_q, norm1_np, gs)
        if s_n1 is not None:
            smooth_counts["norm1"] += 1
            norm1_w_q = mx.array(norm1_np / s_n1).astype(mx.bfloat16)
            mx.eval(norm1_w_q)
            W_q = W_q * s_n1[None, :]
            W_k = W_k * s_n1[None, :]
            W_v = W_v * s_n1[None, :]
            n1_q = []
            for p_idx in range(n_prompts):
                t = mx.fast.rms_norm(x_q[p_idx], norm1_w_q, 1e-6)
                mx.eval(t)
                n1_q.append(t)
            H_n1_q = accum_gram(n1_q, train_idx)
        out_tensors[f"{pfx}norm1.weight"] = norm1_w_q
        del norm1_w_bf, norm1_w_q

        # AWQ Smoothing #2: attn.v -> attn.o
        W_o = np.array(w_o_mx.astype(mx.float32), dtype=np.float32)
        del w_o_mx
        s_vo, _, _ = select_downstream_awq_scale(W_o, diag_vout_bf, bo, gs)
        if s_vo is not None:
            smooth_counts["attn_vo"] += 1
            W_v = W_v / s_vo[:, None]
            W_o = W_o * s_vo[None, :]
        del diag_vout_bf

        Hinv_n1 = compute_hinv_u(H_n1_q, damp_perc=args.damp)
        ql_qkv = {}
        for lname, W_tgt, bw in (("q", W_q, bq), ("k", W_k, bk), ("v", W_v, bv)):
            q_u, sc_m, bi_m, lr, lo = clip_gptq_mlx(W_tgt, Hinv_n1, H_n1_q, bw, gs)
            cum_rtn += lr
            cum_opt += lo
            out_tensors[f"{pfx}attn.{lname}.weight"] = q_u
            out_tensors[f"{pfx}attn.{lname}.scales"] = sc_m
            out_tensors[f"{pfx}attn.{lname}.biases"] = bi_m
            ql_qkv[lname] = qlinear_from_packed(q_u, sc_m, bi_m, bw, gs, dim, dim_attn)
        del H_n1_q, Hinv_n1, W_q, W_k, W_v

        vout_q = run_attention(
            n1_q, pos_bias_max, ql_qkv["q"], ql_qkv["k"], ql_qkv["v"], num_heads, head_dim
        )
        del n1_q, ql_qkv, pos_bias_max

        H_vo_q = accum_gram(vout_q, train_idx)
        Hinv_vo = compute_hinv_u(H_vo_q, damp_perc=args.damp)
        qo_u, so_m, bo_m, lro, loo = clip_gptq_mlx(W_o, Hinv_vo, H_vo_q, bo, gs)
        cum_rtn += lro
        cum_opt += loo
        out_tensors[f"{pfx}attn.o.weight"] = qo_u
        out_tensors[f"{pfx}attn.o.scales"] = so_m
        out_tensors[f"{pfx}attn.o.biases"] = bo_m
        ql_o = qlinear_from_packed(qo_u, so_m, bo_m, bo, gs, dim_attn, dim)
        del H_vo_q, Hinv_vo, W_o

        x_mid_q = []
        for p_idx in range(n_prompts):
            xq_m = x_q[p_idx] + ql_o(vout_q[p_idx])
            mx.eval(xq_m)
            x_mid_q.append(xq_m)
        del vout_q, ql_o, x_q
        mx.clear_cache()

        # 3. FFN stage on x_mid_q
        norm2_w_q = norm2_w_bf
        n2_q = []
        for p_idx in range(n_prompts):
            t = mx.fast.rms_norm(x_mid_q[p_idx], norm2_w_q, 1e-6)
            mx.eval(t)
            n2_q.append(t)
        H_n2_q = accum_gram(n2_q, train_idx)

        W_g = np.array(w_g_mx.astype(mx.float32), dtype=np.float32)
        W_fc1 = np.array(w_fc1_mx.astype(mx.float32), dtype=np.float32)
        del w_g_mx, w_fc1_mx

        # AWQ Smoothing #3: norm2 -> ffn.{gate_proj, fc1}
        norm2_np = np.array(norm2_w_bf.astype(mx.float32), dtype=np.float32)
        s_n2, _, _ = select_norm_awq_scale([W_g, W_fc1], [bg, bf1], H_n2_q, norm2_np, gs)
        if s_n2 is not None:
            smooth_counts["norm2"] += 1
            norm2_w_q = mx.array(norm2_np / s_n2).astype(mx.bfloat16)
            mx.eval(norm2_w_q)
            W_g = W_g * s_n2[None, :]
            W_fc1 = W_fc1 * s_n2[None, :]
            n2_q = []
            for p_idx in range(n_prompts):
                t = mx.fast.rms_norm(x_mid_q[p_idx], norm2_w_q, 1e-6)
                mx.eval(t)
                n2_q.append(t)
            H_n2_q = accum_gram(n2_q, train_idx)
        out_tensors[f"{pfx}norm2.weight"] = norm2_w_q
        del norm2_w_bf, norm2_w_q

        # AWQ Smoothing #4: ffn.fc1 -> ffn.fc2 (handles 481x outliers)
        W_fc2 = np.array(w_fc2_mx.astype(mx.float32), dtype=np.float32)
        del w_fc2_mx
        s_ffn, _, _ = select_downstream_awq_scale(W_fc2, diag_ffn_bf, bf2, gs)
        if s_ffn is not None:
            smooth_counts["ffn_gate_fc2"] += 1
            W_fc1 = W_fc1 / s_ffn[:, None]
            W_fc2 = W_fc2 * s_ffn[None, :]
        del diag_ffn_bf

        Hinv_n2 = compute_hinv_u(H_n2_q, damp_perc=args.damp)
        qg_u, sg_m, bg_m, lrg, log = clip_gptq_mlx(W_g, Hinv_n2, H_n2_q, bg, gs)
        cum_rtn += lrg
        cum_opt += log
        out_tensors[f"{pfx}ffn.gate_proj.weight"] = qg_u
        out_tensors[f"{pfx}ffn.gate_proj.scales"] = sg_m
        out_tensors[f"{pfx}ffn.gate_proj.biases"] = bg_m
        ql_g = qlinear_from_packed(qg_u, sg_m, bg_m, bg, gs, dim, dim_ffn)

        qf1_u, sf1_m, bf1_m, lrf1, lof1 = clip_gptq_mlx(W_fc1, Hinv_n2, H_n2_q, bf1, gs)
        cum_rtn += lrf1
        cum_opt += lof1
        out_tensors[f"{pfx}ffn.fc1.weight"] = qf1_u
        out_tensors[f"{pfx}ffn.fc1.scales"] = sf1_m
        out_tensors[f"{pfx}ffn.fc1.biases"] = bf1_m
        ql_fc1 = qlinear_from_packed(qf1_u, sf1_m, bf1_m, bf1, gs, dim, dim_ffn)
        del H_n2_q, Hinv_n2, W_g, W_fc1

        ffn_mid_q = []
        for p_idx in range(n_prompts):
            fm_q = ql_fc1(n2_q[p_idx]) * gelu_act(ql_g(n2_q[p_idx]))
            mx.eval(fm_q)
            ffn_mid_q.append(fm_q)
        del n2_q, ql_g, ql_fc1

        # 4x2560 block-diagonal Clip-GPTQ for ffn.fc2 (10240 -> 4096)
        n_slices = 4
        slice_w = dim_ffn // n_slices
        assert dim_ffn % n_slices == 0 and slice_w % gs == 0
        q_fc2_parts, s_fc2_parts, b_fc2_parts = [], [], []
        for sl_idx in range(n_slices):
            sl = slice(sl_idx * slice_w, (sl_idx + 1) * slice_w)
            H_blk = accum_gram(ffn_mid_q, train_idx, col_slice=sl)
            Hinv_blk = compute_hinv_u(H_blk, damp_perc=args.damp)
            q_sl, s_sl, b_sl, lr_sl, lo_sl = clip_gptq_mlx(W_fc2[:, sl], Hinv_blk, H_blk, bf2, gs)
            cum_rtn += lr_sl
            cum_opt += lo_sl
            q_fc2_parts.append(q_sl)
            s_fc2_parts.append(s_sl)
            b_fc2_parts.append(b_sl)
            del H_blk, Hinv_blk

        del W_fc2
        qf2_u = mx.concatenate(q_fc2_parts, axis=1)
        sf2_m = mx.concatenate(s_fc2_parts, axis=1)
        bf2_m = mx.concatenate(b_fc2_parts, axis=1)
        mx.eval(qf2_u, sf2_m, bf2_m)
        out_tensors[f"{pfx}ffn.fc2.weight"] = qf2_u
        out_tensors[f"{pfx}ffn.fc2.scales"] = sf2_m
        out_tensors[f"{pfx}ffn.fc2.biases"] = bf2_m
        ql_fc2 = qlinear_from_packed(qf2_u, sf2_m, bf2_m, bf2, gs, dim_ffn, dim)
        del q_fc2_parts, s_fc2_parts, b_fc2_parts

        x_q_next = []
        for p_idx in range(n_prompts):
            xq_out = x_mid_q[p_idx] + ql_fc2(ffn_mid_q[p_idx])
            mx.eval(xq_out)
            x_q_next.append(xq_out)
        x_q = x_q_next
        x_bf = x_next_bf
        del x_mid_q, x_next_bf, ffn_mid_q, ql_fc2

        va_d2 = 0.0
        va_r2 = 0.0
        for p_idx in val_idx:
            vb = x_bf[p_idx][0].astype(mx.float32)
            vq = x_q[p_idx][0].astype(mx.float32)
            diff = vq - vb
            va_d2 += float(mx.mean(diff * diff).item())
            va_r2 += float(mx.var(vb).item())
        val_rel = float(np.sqrt(va_d2 / max(va_r2, 1e-12)))
        q_gain = 100.0 * (1.0 - cum_opt / max(cum_rtn, 1e-12))
        print(
            f"[blk {b:2d}/23] val_rel={val_rel:.4f} | q_gain=-{q_gain:.1f}% "
            f"| awq={dict(smooth_counts)} | {time.time()-tb:.1f}s",
            flush=True,
        )
        gc.collect()
        mx.clear_cache()

    # Final norm alignment (1D per-channel Ridge on unpadded tokens)
    final_norm_w = bf16_raw.pop("norm.weight")
    del bf16_raw

    def collect_norm(xs):
        out_r = []
        for p_idx in range(n_prompts):
            y = mx.fast.rms_norm(xs[p_idx], final_norm_w, 1e-6)[0]
            mx.eval(y)
            out_r.append(y)
        return out_r

    out_bf_r = collect_norm(x_bf)
    out_q_r = collect_norm(x_q)
    del x_bf, x_q

    nq_tr = np.concatenate([np.array(out_q_r[i].astype(mx.float32), dtype=np.float64) for i in train_idx], axis=0)
    nb_tr = np.concatenate([np.array(out_bf_r[i].astype(mx.float32), dtype=np.float64) for i in train_idx], axis=0)
    nq_va = np.concatenate([np.array(out_q_r[i].astype(mx.float32), dtype=np.float64) for i in val_idx], axis=0)
    nb_va = np.concatenate([np.array(out_bf_r[i].astype(mx.float32), dtype=np.float64) for i in val_idx], axis=0)
    del out_bf_r, out_q_r

    num = np.sum(nq_tr * nb_tr, axis=0)
    den = np.sum(nq_tr * nq_tr, axis=0)
    base_va = float(np.mean((nq_va - nb_va) ** 2))
    best_va = base_va * 0.995
    best_c = None
    best_lam = None
    n_tok_tr = float(nq_tr.shape[0])

    for lam in (1e-2, 1e-1, 1.0, 10.0, 100.0):
        reg = lam * n_tok_tr
        c = np.clip((num + reg) / (den + reg), 0.5, 2.0)
        va = float(np.mean((nq_va * c[None, :] - nb_va) ** 2))
        if va < best_va:
            best_va = va
            best_c = c
            best_lam = lam

    if best_c is not None:
        nw_np = np.array(final_norm_w.astype(mx.float32), dtype=np.float32)
        final_norm_w = mx.array(nw_np * best_c.astype(np.float32)).astype(mx.bfloat16)
        mx.eval(final_norm_w)
        print(
            f"[final norm] aligned (lam={best_lam}): val_mse {base_va:.5f} -> {best_va:.5f} "
            f"(-{100*(1-best_va/base_va):.1f}%)",
            flush=True,
        )
    else:
        print(f"[final norm] kept bf16 unchanged (val_mse={base_va:.5f})", flush=True)
    out_tensors["norm.weight"] = final_norm_w

    for k, v in out_tensors.items():
        mx.eval(v)

    meta_dict = {
        "bits": default_bits,
        "group_size": gs,
        "include_embedding": incl_embed,
        "keep_pos_embedding": True,
    }
    if args.preset != "uniform":
        meta_dict["preset"] = args.preset
        meta_dict["layer_bits"] = layer_bits
    meta = {"t5_quantization": json.dumps(meta_dict)}
    mx.save_safetensors(str(out_path), out_tensors, metadata=meta)
    size_gib = out_path.stat().st_size / 2**30
    n_q = sum(1 for k in out_tensors if k.endswith(".scales"))
    print(
        f"DONE saved {len(out_tensors)} tensors ({n_q} quantized layers) -> {out_path} "
        f"({size_gib:.2f} GiB) in {time.time()-t_start:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()

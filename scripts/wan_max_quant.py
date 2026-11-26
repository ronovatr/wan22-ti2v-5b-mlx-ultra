#!/usr/bin/env python3
"""Max-fidelity drop-in quantizer for Wan 2.2 TI2V-5B DiT (stock mlx-video compatible).

Combines four complementary techniques inside standard MLX QuantizedLinear weights
(group_size=32, zero custom kernels or loader changes):
  1. Lossless AWQ channel smoothing (norm3 -> cross_attn.q and v -> o)
  2. Per-group weighted clip search inside GPTQ (Clip-GPTQ, signed-scale safe)
  3. Topological Error-Compensating Ridge (W* = W @ M) aligning drifted quantized
     inputs back to exact bf16 sub-stage activations, validated per layer on a
     held-out prompt trajectory (never worsens validation MSE)
  4. 2x7168 block-diagonal Hessian for ffn.fc2 (14336) via fast LAPACK dpotri

Saves each tier (default: q6-max, q4-max, q8-max) immediately upon completion
with relative symlinks to bf16 T5/VAE.
"""
import argparse
import gc
import json
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.utils
import numpy as np
import scipy.linalg

# 7 train prompts + 1 held-out validation prompt (index 7);
# all disjoint from parity_awq.py Benchmark A & Benchmark B prompts.
CALIB_PROMPTS = [
    "A red apple on a wooden table, the camera slowly orbits around it, studio lighting",
    "Waves crash against a rocky shore at sunset, golden light, slow motion, 4k",
    "A cat walks across a sunlit room, dust motes floating, handheld camera feel",
    "Neon city street at night, rain reflections, cyberpunk aesthetic, tracking shot",
    "Timelapse of clouds rolling over green mountains, soft morning light",
    "Two astronauts playing chess on the moon, dramatic lighting, wide angle",
    "Raindrops falling onto a calm lotus pond, macro shallow focus, soft overcast daylight",
    # Held-out validation prompt (index 7):
    "A vintage steam locomotive crossing a stone viaduct in autumn mist, aerial drone shot",
]
VAL_PROMPT_IDX = 7

ALPHAS_NORM3 = (0.3, 0.5, 0.65, 0.8)
ALPHAS_VO = (0.25, 0.4, 0.55, 0.7)
CLIP_ALPHAS_Q4 = (0.96, 0.92, 0.86, 0.78)
CLIP_ALPHAS_Q6 = (0.98, 0.96, 0.92)
CLIP_ALPHAS_HIGH = (0.98, 0.96)
RIDGE_LAMBDAS = (0.05, 0.15, 0.4, 1.0, 3.0)


def load_wan_config(model_dir: Path):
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


def compute_hinv_u(H_f64: np.ndarray, damp_perc: float = 0.01) -> np.ndarray:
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
    clip_alphas = (
        CLIP_ALPHAS_Q4
        if bits <= 4
        else (CLIP_ALPHAS_Q6 if bits <= 6 else CLIP_ALPHAS_HIGH)
    )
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


def select_awq_scale(
    W_np: np.ndarray,
    H_f64: np.ndarray,
    bits: int,
    gs: int,
    alphas: tuple[float, ...],
    min_gain_frac: float = 0.05,
):
    _, _, _, dq0 = rtn_quant_dequant(W_np, bits=bits, gs=gs)
    base_loss = quad_loss(dq0 - W_np, H_f64)

    s_x = np.sqrt(np.maximum(np.diag(H_f64), 1e-12))
    s_w = np.max(np.abs(W_np), axis=0) + 1e-6

    best_loss = base_loss * (1.0 - min_gain_frac)
    best_s = None
    for alpha in alphas:
        sc = (s_x**alpha) / (s_w ** (1.0 - alpha))
        sc = sc / np.exp(np.mean(np.log(np.maximum(sc, 1e-12))))
        sc = np.clip(sc, 1e-2, 1e2).astype(np.float32)

        W_sc = W_np * sc[None, :]
        H_sc = (H_f64 / sc[:, None]) / sc[None, :]
        _, _, _, dq_sc = rtn_quant_dequant(W_sc, bits=bits, gs=gs)
        loss = quad_loss(dq_sc - W_sc, H_sc)
        if loss < best_loss:
            best_loss = loss
            best_s = sc
    return best_s, base_loss


def fit_validated_ridge(
    H_q_tr: np.ndarray,
    C_q_bf_tr: np.ndarray,
    X_q_va: mx.array,
    X_bf_va: mx.array,
):
    """Fit M s.t. X_q @ M.T ~= X_bf on train, accept only if val MSE drops >= 1%."""
    diff_va = X_q_va.astype(mx.float32) - X_bf_va.astype(mx.float32)
    base_va = float(mx.mean(diff_va * diff_va).item())
    if base_va < 1e-10:
        return None, base_va, base_va

    dim = H_q_tr.shape[0]
    mean_diag = max(float(np.mean(np.diag(H_q_tr))), 1e-12)
    idx = np.arange(dim)

    best_M = None
    best_va = base_va * 0.99  # require >=1% held-out val reduction

    for lam in RIDGE_LAMBDAS:
        reg = lam * mean_diag
        A = H_q_tr.copy()
        A[idx, idx] += reg
        B = C_q_bf_tr.copy()
        B[idx, idx] += reg
        c = M_T = pred_va = err_va = None
        try:
            c, lower = scipy.linalg.cho_factor(A, lower=True, check_finite=False)
            M_T = scipy.linalg.cho_solve((c, lower), B, check_finite=False).astype(np.float32)
            pred_va = mx.matmul(X_q_va.astype(mx.float32), mx.array(M_T))
            err_va = pred_va - X_bf_va.astype(mx.float32)
            va_mse = float(mx.mean(err_va * err_va).item())
            if va_mse < best_va:
                best_va = va_mse
                best_M = M_T.T.copy()
        except (scipy.linalg.LinAlgError, np.linalg.LinAlgError):
            pass
        finally:
            del A, B, c, M_T, pred_va, err_va
            mx.clear_cache()

    if best_M is None:
        return None, base_va, base_va
    return best_M, base_va, best_va


def replace_quantized_linear(
    lin: nn.Linear,
    q: mx.array,
    s: mx.array,
    b: mx.array,
    bias_mx: mx.array | None,
    bits: int,
    gs: int,
) -> nn.QuantizedLinear:
    ql = lin.to_quantized(group_size=gs, bits=bits)
    ql.weight = q
    ql.scales = s
    ql.biases = b
    if bias_mx is not None:
        ql.bias = bias_mx
    mx.eval(ql.parameters())
    return ql


def accum_gram_and_cross(
    x_q_list: list[mx.array],
    x_bf_list: list[mx.array],
    train_idx: list[int],
    val_idx: list[int],
    col_slice: slice | None = None,
):
    """Compute train (H_q, C_q_bf) in float64 and stacked val tensors on GPU."""
    # Determine dim
    sample = x_q_list[0]
    dim = sample.shape[-1] if col_slice is None else (col_slice.stop - col_slice.start)
    H_q = np.zeros((dim, dim), dtype=np.float64)
    C_qb = np.zeros((dim, dim), dtype=np.float64)
    n_tok = 0

    for idx in train_idx:
        xq = x_q_list[idx].reshape(-1, x_q_list[idx].shape[-1])
        xb = x_bf_list[idx].reshape(-1, x_bf_list[idx].shape[-1])
        if col_slice is not None:
            xq = xq[:, col_slice]
            xb = xb[:, col_slice]
        xq = xq.astype(mx.float32)
        xb = xb.astype(mx.float32)
        hh = mx.matmul(xq.T, xq)
        cc = mx.matmul(xq.T, xb)
        mx.eval(hh, cc)
        H_q += np.array(hh, dtype=np.float64)
        C_qb += np.array(cc, dtype=np.float64)
        n_tok += xq.shape[0]

    H_q /= float(n_tok)
    C_qb /= float(n_tok)

    va_q_parts = []
    va_b_parts = []
    for idx in val_idx:
        xq = x_q_list[idx].reshape(-1, x_q_list[idx].shape[-1])
        xb = x_bf_list[idx].reshape(-1, x_bf_list[idx].shape[-1])
        if col_slice is not None:
            xq = xq[:, col_slice]
            xb = xb[:, col_slice]
        va_q_parts.append(xq)
        va_b_parts.append(xb)
    X_q_va = mx.concatenate(va_q_parts, axis=0)
    X_bf_va = mx.concatenate(va_b_parts, axis=0)
    mx.eval(X_q_va, X_bf_va)
    return H_q, C_qb, X_q_va, X_bf_va


def collect_stage2(bf16_dir: Path, cfg, damp: float):
    """Run T5 + bf16 DiT trajectories to capture 72 Block-0 states and shared H_ctx."""
    from transformers import AutoTokenizer
    from mlx_video.models.wan_2.scheduler import FlowUniPCScheduler
    from mlx_video.models.wan_2.transformer import WanAttentionBlock
    from mlx_video.models.wan_2.utils import encode_text, load_t5_encoder, load_wan_model
    from mlx_video.models.wan_2.wan_2 import Head

    t0 = time.time()
    print("[stage 1] Encoding 8 prompts (7 train + 1 val) + neg prompt with bf16 T5...", flush=True)
    tok = AutoTokenizer.from_pretrained("google/umt5-xxl")
    t5 = load_t5_encoder(bf16_dir / "t5_encoder.safetensors", cfg)
    cond_ctx_np = []
    for pr in CALIB_PROMPTS:
        c = encode_text(t5, tok, pr, cfg.text_len)
        mx.eval(c)
        cond_ctx_np.append(np.array(c.astype(mx.float32)))
    uncond_c = encode_text(t5, tok, cfg.sample_neg_prompt, cfg.text_len)
    mx.eval(uncond_c)
    uncond_ctx_np = np.array(uncond_c.astype(mx.float32))
    del t5, tok, uncond_c
    gc.collect()
    mx.clear_cache()
    print(f"[stage 1] T5 freed in {time.time() - t0:.1f}s", flush=True)

    t1 = time.time()
    print("[stage 2] Loading bf16 DiT & collecting 72 Block-0 states [t=999..157]...", flush=True)
    model = load_wan_model(bf16_dir / "model.safetensors", cfg, None)

    non_block = {}
    for k, v in mlx.utils.tree_flatten(model.parameters()):
        if k == "freqs" or k.startswith("blocks."):
            continue
        mx.eval(v)
        non_block[k] = v

    t_latent, h_latent, w_latent = 4, 16, 24
    f_grid = t_latent // cfg.patch_size[0]
    h_grid = h_latent // cfg.patch_size[1]
    w_grid = w_latent // cfg.patch_size[2]
    seq_len = f_grid * h_grid * w_grid
    grid_sizes = [(f_grid, h_grid, w_grid), (f_grid, h_grid, w_grid)]
    seq_lens = [seq_len, seq_len]

    rope_cos_sin = model.prepare_rope(grid_sizes)
    freqs = model.freqs
    mx.eval(rope_cos_sin, freqs)

    uncond_mx = mx.array(uncond_ctx_np)
    ctx_cfg_list = []
    for cond_np in cond_ctx_np:
        emb = model.embed_text([mx.array(cond_np), uncond_mx])
        mx.eval(emb)
        ctx_cfg_list.append(mx.concatenate([emb[0:1], emb[1:2]], axis=0))
        mx.eval(ctx_cfg_list[-1])
        del emb
    del uncond_mx, cond_ctx_np, uncond_ctx_np

    dim = cfg.dim
    H_ctx = np.zeros((dim, dim), dtype=np.float64)
    n_ctx_tok = 0
    for ctx_cfg in ctx_cfg_list:
        c2d = ctx_cfg.reshape(-1, dim).astype(mx.float32)
        xxt = mx.matmul(c2d.T, c2d)
        mx.eval(xxt)
        H_ctx += np.array(xxt, dtype=np.float64)
        n_ctx_tok += c2d.shape[0]
    H_ctx /= float(n_ctx_tok)
    Hinv_u_ctx = compute_hinv_u(H_ctx, damp_perc=damp)

    x0_states: list[mx.array] = []
    e0_states: list[mx.array] = []
    e_head_states: list[mx.array] = []
    p_indices: list[int] = []
    block0_id = id(model.blocks[0])
    head_id = id(model.head)
    orig_block_call = WanAttentionBlock.__call__
    orig_head_call = Head.__call__
    capture_ctx = {"prompt_idx": 0}

    def hook_block0(self, x, e, *a, **kw):
        if id(self) == block0_id:
            mx.eval(x, e)
            x0_states.append(x)
            e0_states.append(e)
            p_indices.append(capture_ctx["prompt_idx"])
        return orig_block_call(self, x, e, *a, **kw)

    def hook_head(self, x, e, *a, **kw):
        if id(self) == head_id:
            mx.eval(e)
            e_head_states.append(e)
        return orig_head_call(self, x, e, *a, **kw)

    sched = FlowUniPCScheduler(num_train_timesteps=cfg.num_train_timesteps)
    gs_cfg = (
        float(cfg.sample_guide_scale[0])
        if isinstance(cfg.sample_guide_scale, (list, tuple))
        else float(cfg.sample_guide_scale)
    )

    WanAttentionBlock.__call__ = hook_block0
    Head.__call__ = hook_head
    try:
        for p_idx, ctx_cfg in enumerate(ctx_cfg_list):
            capture_ctx["prompt_idx"] = p_idx
            cross_kv = model.prepare_cross_kv(ctx_cfg)
            mx.eval(cross_kv)
            sched.set_timesteps(9, shift=1.5)
            mx.random.seed(100 + p_idx)
            latents = mx.random.normal((cfg.vae_z_dim, t_latent, h_latent, w_latent))
            mx.eval(latents)

            for tv in sched.timesteps.tolist():
                preds = model(
                    [latents, latents],
                    t=mx.array([tv, tv]),
                    context=ctx_cfg,
                    seq_len=seq_len,
                    cross_kv_caches=cross_kv,
                    y=None,
                    rope_cos_sin=rope_cos_sin,
                )
                noise_pred = preds[1] + gs_cfg * (preds[0] - preds[1])
                latents = sched.step(noise_pred[None], tv, latents[None]).squeeze(0)
                mx.eval(latents)
                del preds, noise_pred
            del cross_kv, latents
            mx.clear_cache()
    finally:
        WanAttentionBlock.__call__ = orig_block_call
        Head.__call__ = orig_head_call

    assert len(x0_states) == 72 and len(e_head_states) == 72
    del model
    gc.collect()
    mx.clear_cache()
    print(f"[stage 2] Captured {len(x0_states)} Block-0 states in {time.time() - t1:.1f}s", flush=True)

    return {
        "non_block": non_block,
        "x0_states": x0_states,
        "e0_states": e0_states,
        "e_head_states": e_head_states,
        "p_indices": p_indices,
        "ctx_cfg_list": ctx_cfg_list,
        "rope_cos_sin": rope_cos_sin,
        "freqs": freqs,
        "grid_sizes": grid_sizes,
        "seq_lens": seq_lens,
        "H_ctx": H_ctx,
        "Hinv_u_ctx": Hinv_u_ctx,
    }


BLOCK_LINEAR_NAMES = (
    "self_attn.q",
    "self_attn.k",
    "self_attn.v",
    "self_attn.o",
    "cross_attn.q",
    "cross_attn.k",
    "cross_attn.v",
    "cross_attn.o",
    "ffn.fc1",
    "ffn.fc2",
)
Q6_ULTRA_FFN_FC2_8BIT = {12, 14, 19, 20, 21, 25}
PRESET_DEFAULT_BITS = {
    "q4-ultra": 4,
    "q6-ultra": 6,
    "q8-ultra": 8,
}


def build_layer_bits_map(preset: str, num_layers: int, uniform_bits: int) -> dict[str, int | None]:
    """Return {layer_path: bits_or_None_for_bf16} for all 300 DiT linear layers."""
    last_blk = num_layers - 1
    out: dict[str, int | None] = {}
    for blk_idx in range(num_layers):
        for lname in BLOCK_LINEAR_NAMES:
            key = f"blocks.{blk_idx}.{lname}"
            if preset == "uniform":
                out[key] = uniform_bits
            elif preset == "q4-ultra":
                if blk_idx == last_blk:
                    out[key] = None if lname == "self_attn.k" else 8
                elif lname == "self_attn.k":
                    out[key] = 8
                elif lname.startswith(("self_attn.", "cross_attn.")):
                    out[key] = 6
                else:
                    out[key] = 4
            elif preset == "q6-ultra":
                if blk_idx == last_blk:
                    out[key] = None if lname == "self_attn.k" else 8
                elif lname.startswith(("self_attn.", "cross_attn.")):
                    out[key] = 8
                elif lname == "ffn.fc2" and blk_idx in Q6_ULTRA_FFN_FC2_8BIT:
                    out[key] = 8
                else:
                    out[key] = 6
            elif preset == "q8-ultra":
                out[key] = None if blk_idx == last_blk else 8
            else:
                raise ValueError(f"Unknown preset: {preset}")
    return out


def apply_layer_quant(
    out_weights: dict,
    mod,
    attr: str,
    prefix: str,
    lname: str,
    W_tgt: np.ndarray,
    Hinv_u: np.ndarray,
    H_f64: np.ndarray,
    bias_mx: mx.array | None,
    layer_bits: int | None,
    gs: int,
) -> tuple[float, float]:
    """Quantize a linear layer with Clip-GPTQ, or keep exact aligned bf16 when layer_bits is None."""
    if layer_bits is None:
        w_bf = mx.array(W_tgt).astype(mx.bfloat16)
        mx.eval(w_bf)
        out_weights[f"{prefix}{lname}.weight"] = w_bf
        sub = getattr(mod, attr)
        sub.weight = w_bf
        if bias_mx is not None:
            sub.bias = bias_mx
        mx.eval(sub.parameters())
        return 0.0, 0.0
    q, s, b, lr, lo = clip_gptq_mlx(W_tgt, Hinv_u, H_f64, layer_bits, gs)
    out_weights[f"{prefix}{lname}.weight"] = q
    out_weights[f"{prefix}{lname}.scales"] = s
    out_weights[f"{prefix}{lname}.biases"] = b
    setattr(
        mod,
        attr,
        replace_quantized_linear(getattr(mod, attr), q, s, b, bias_mx, layer_bits, gs),
    )
    return lr, lo


def build_one_tier(
    bf16_dir: Path,
    out_base: Path,
    cfg,
    base_cfg_json: dict,
    shared: dict,
    bits: int,
    gs: int,
    damp: float,
    suffix: str,
    preset: str = "uniform",
):
    from mlx_video.models.wan_2.attention import _linear_dtype
    from mlx_video.models.wan_2.transformer import WanAttentionBlock
    from mlx_video.models.wan_2.wan_2 import Head

    t_tier = time.time()
    tier_tag = f"q{bits}-{suffix}" if preset == "uniform" else preset
    layer_bits_map = build_layer_bits_map(preset, cfg.num_layers, bits)
    n_bf16_layers = sum(1 for v in layer_bits_map.values() if v is None)
    print(
        f"\n[stage 3] Building {tier_tag} (preset={preset}, group_size={gs}, "
        f"quantized={len(layer_bits_map) - n_bf16_layers}/300, bf16={n_bf16_layers})...",
        flush=True,
    )

    bf16_raw = mx.load(str(bf16_dir / "model.safetensors"))
    out_weights = {k: v for k, v in shared["non_block"].items()}

    x_bf = list(shared["x0_states"])
    x_q = list(shared["x0_states"])
    e0_states = shared["e0_states"]
    p_indices = shared["p_indices"]
    ctx_cfg_list = shared["ctx_cfg_list"]
    rope_cos_sin = shared["rope_cos_sin"]
    freqs = shared["freqs"]
    grid_sizes = shared["grid_sizes"]
    seq_lens = shared["seq_lens"]
    H_ctx = shared["H_ctx"]
    Hinv_u_ctx = shared["Hinv_u_ctx"]

    train_idx = [i for i, pi in enumerate(p_indices) if pi < VAL_PROMPT_IDX]
    val_idx = [i for i, pi in enumerate(p_indices) if pi == VAL_PROMPT_IDX]
    n_states = len(x_bf)
    dim = cfg.dim
    quarter_ffn = cfg.ffn_dim // 4
    assert quarter_ffn * 4 == cfg.ffn_dim and quarter_ffn % gs == 0

    cum_rtn = 0.0
    cum_opt = 0.0
    ridge_accepts = 0
    ridge_total = 0
    smooth_counts = {"norm3": 0, "sa_vo": 0, "ca_vo": 0}
    orig_linear_call = nn.Linear.__call__

    for blk_idx in range(cfg.num_layers):
        tb = time.time()
        prefix = f"blocks.{blk_idx}."
        b_items = [
            (k[len(prefix) :], bf16_raw.pop(k))
            for k in list(bf16_raw.keys())
            if k.startswith(prefix)
        ]

        blk_bf = WanAttentionBlock(
            cfg.dim, cfg.ffn_dim, cfg.num_heads, cfg.window_size, cfg.qk_norm, cfg.cross_attn_norm, cfg.eps
        )
        blk_bf.load_weights(b_items, strict=True)
        blk_q = WanAttentionBlock(
            cfg.dim, cfg.ffn_dim, cfg.num_heads, cfg.window_size, cfg.qk_norm, cfg.cross_attn_norm, cfg.eps
        )
        blk_q.load_weights(b_items, strict=True)
        mx.eval(blk_bf.parameters(), blk_q.parameters())

        # Copy untouched non-quantized params (norms, modulation, biases)
        b_dict = dict(b_items)
        for sub_k, sub_v in b_dict.items():
            if sub_k.endswith(".weight") and sub_k[:-7] in (
                "self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o",
                "cross_attn.q", "cross_attn.k", "cross_attn.v", "cross_attn.o",
                "ffn.fc1", "ffn.fc2",
            ):
                continue
            mx.eval(sub_v)
            out_weights[prefix + sub_k] = sub_v

        # Precompute modulation slices per state
        e_tuples = []
        for s_idx in range(n_states):
            mod = blk_bf.modulation + e0_states[s_idx]
            e_tuples.append(
                (mod[:, :, 0, :], mod[:, :, 1, :], mod[:, :, 2, :],
                 mod[:, :, 3, :], mod[:, :, 4, :], mod[:, :, 5, :])
            )

        # ---- Sub-stage 1: Self-Attention ----
        xm1_bf, xm1_q = [], []
        w_dtype_sa = _linear_dtype(blk_bf.self_attn.q)
        for s_idx in range(n_states):
            e0, e1 = e_tuples[s_idx][0], e_tuples[s_idx][1]
            mb = (blk_bf.norm1(x_bf[s_idx]) * (1 + e1) + e0).astype(w_dtype_sa)
            mq = (blk_q.norm1(x_q[s_idx]) * (1 + e1) + e0).astype(w_dtype_sa)
            mx.eval(mb, mq)
            xm1_bf.append(mb)
            xm1_q.append(mq)

        H_sa_qkv, C_sa_qkv, Xq_va, Xb_va = accum_gram_and_cross(xm1_q, xm1_bf, train_idx, val_idx)
        M_sa_qkv, _, _ = fit_validated_ridge(H_sa_qkv, C_sa_qkv, Xq_va, Xb_va)
        ridge_total += 1
        if M_sa_qkv is not None:
            ridge_accepts += 1
        del Xq_va, Xb_va, C_sa_qkv
        Hinv_u_sa_qkv = compute_hinv_u(H_sa_qkv, damp_perc=damp)

        # Capture bf16 self_attn.o input & y_sa_bf
        sa_o_bf_in = []
        y_sa_bf = []
        sa_o_bf_id = id(blk_bf.self_attn.o)

        def hook_sa_bf(self, x, *a, **kw):
            if id(self) == sa_o_bf_id:
                mx.eval(x)
                sa_o_bf_in.append(x)
            return orig_linear_call(self, x, *a, **kw)

        nn.Linear.__call__ = hook_sa_bf
        try:
            for s_idx in range(n_states):
                y = blk_bf.self_attn(xm1_bf[s_idx], seq_lens, grid_sizes, freqs, rope_cos_sin=rope_cos_sin)
                mx.eval(y)
                y_sa_bf.append(y)
        finally:
            nn.Linear.__call__ = orig_linear_call

        # Compute H_sa_o_bf for v->o smoothing selection
        H_sa_o_bf = np.zeros((dim, dim), dtype=np.float64)
        n_sao = 0
        for idx in train_idx:
            x2 = sa_o_bf_in[idx].reshape(-1, dim).astype(mx.float32)
            xxt = mx.matmul(x2.T, x2)
            mx.eval(xxt)
            H_sa_o_bf += np.array(xxt, dtype=np.float64)
            n_sao += x2.shape[0]
        H_sa_o_bf /= float(n_sao)

        W_sa_o = np.array(b_dict["self_attn.o.weight"].astype(mx.float32), dtype=np.float32)
        b_sao = layer_bits_map[f"{prefix}self_attn.o"]
        if b_sao is not None:
            s_vo_sa, _ = select_awq_scale(W_sa_o, H_sa_o_bf, b_sao, gs, ALPHAS_VO, min_gain_frac=0.05)
        else:
            s_vo_sa = None
        del H_sa_o_bf

        # Quantize (or preserve bf16) self_attn.{q, k, v}
        for lname in ("self_attn.q", "self_attn.k", "self_attn.v"):
            W = np.array(b_dict[f"{lname}.weight"].astype(mx.float32), dtype=np.float32)
            W_tgt = (W @ M_sa_qkv) if M_sa_qkv is not None else W
            bias_mx = b_dict[f"{lname}.bias"]
            if lname == "self_attn.v" and s_vo_sa is not None:
                smooth_counts["sa_vo"] += 1
                W_tgt = W_tgt / s_vo_sa[:, None]
                vb = np.array(bias_mx.astype(mx.float32)) / s_vo_sa
                bias_mx = mx.array(vb).astype(mx.bfloat16)
                mx.eval(bias_mx)
                out_weights[f"{prefix}{lname}.bias"] = bias_mx

            attr = lname.split(".")[1]
            lr, lo = apply_layer_quant(
                out_weights,
                blk_q.self_attn,
                attr,
                prefix,
                lname,
                W_tgt,
                Hinv_u_sa_qkv,
                H_sa_qkv,
                bias_mx,
                layer_bits_map[f"{prefix}{lname}"],
                gs,
            )
            cum_rtn += lr
            cum_opt += lo
        del H_sa_qkv, Hinv_u_sa_qkv, xm1_bf

        # Run blk_q.self_attn to capture input to self_attn.o
        sa_o_q_in = []
        sa_o_q_id = id(blk_q.self_attn.o)

        def hook_sa_q(self, x, *a, **kw):
            if id(self) == sa_o_q_id:
                mx.eval(x)
                sa_o_q_in.append(x)
            return orig_linear_call(self, x, *a, **kw)

        nn.Linear.__call__ = hook_sa_q
        try:
            for s_idx in range(n_states):
                _ = blk_q.self_attn(xm1_q[s_idx], seq_lens, grid_sizes, freqs, rope_cos_sin=rope_cos_sin)
        finally:
            nn.Linear.__call__ = orig_linear_call
        del xm1_q

        if s_vo_sa is not None:
            s_vo_sa_mx = mx.array(s_vo_sa, dtype=mx.float32)
            sa_o_bf_tgt = [(t.astype(mx.float32) / s_vo_sa_mx) for t in sa_o_bf_in]
            W_sa_o_sc = W_sa_o * s_vo_sa[None, :]
        else:
            sa_o_bf_tgt = sa_o_bf_in
            W_sa_o_sc = W_sa_o

        H_sa_o_q, C_sa_o, Xq_va, Xb_va = accum_gram_and_cross(sa_o_q_in, sa_o_bf_tgt, train_idx, val_idx)
        M_sa_o, _, _ = fit_validated_ridge(H_sa_o_q, C_sa_o, Xq_va, Xb_va)
        ridge_total += 1
        if M_sa_o is not None:
            ridge_accepts += 1
        del Xq_va, Xb_va, C_sa_o, sa_o_bf_in, sa_o_bf_tgt
        Hinv_u_sao = compute_hinv_u(H_sa_o_q, damp_perc=damp)
        W_sa_o_tgt = (W_sa_o_sc @ M_sa_o) if M_sa_o is not None else W_sa_o_sc
        lro, loo = apply_layer_quant(
            out_weights,
            blk_q.self_attn,
            "o",
            prefix,
            "self_attn.o",
            W_sa_o_tgt,
            Hinv_u_sao,
            H_sa_o_q,
            b_dict["self_attn.o.bias"],
            b_sao,
            gs,
        )
        cum_rtn += lro
        cum_opt += loo
        del H_sa_o_q, Hinv_u_sao

        for s_idx in range(n_states):
            e2 = e_tuples[s_idx][2]
            x_bf[s_idx] = x_bf[s_idx] + y_sa_bf[s_idx] * e2
            yq = blk_q.self_attn.o(sa_o_q_in[s_idx])
            x_q[s_idx] = x_q[s_idx] + yq * e2
            mx.eval(x_bf[s_idx], x_q[s_idx])
        del sa_o_q_in, y_sa_bf

        # ---- Sub-stage 2: Cross-Attention ----
        kv_bf = [blk_bf.cross_attn.prepare_kv(c) for c in ctx_cfg_list]
        mx.eval(kv_bf)

        xc_bf, xc_q = [], []
        w_dtype_ca = _linear_dtype(blk_bf.cross_attn.q)
        for s_idx in range(n_states):
            cb = blk_bf.norm3(x_bf[s_idx]).astype(w_dtype_ca)
            cq = blk_q.norm3(x_q[s_idx]).astype(w_dtype_ca)
            mx.eval(cb, cq)
            xc_bf.append(cb)
            xc_q.append(cq)

        H_ca_q, C_ca_q, Xq_va, Xb_va = accum_gram_and_cross(xc_q, xc_bf, train_idx, val_idx)
        M_ca_q, _, _ = fit_validated_ridge(H_ca_q, C_ca_q, Xq_va, Xb_va)
        ridge_total += 1
        if M_ca_q is not None:
            ridge_accepts += 1
        del Xq_va, Xb_va, C_ca_q

        W_ca_q = np.array(b_dict["cross_attn.q.weight"].astype(mx.float32), dtype=np.float32)
        W_ca_q_tgt = (W_ca_q @ M_ca_q) if M_ca_q is not None else W_ca_q
        b_caq = layer_bits_map[f"{prefix}cross_attn.q"]
        if b_caq is not None:
            s_n3, lr_caq_base = select_awq_scale(W_ca_q_tgt, H_ca_q, b_caq, gs, ALPHAS_NORM3, min_gain_frac=0.05)
        else:
            s_n3, lr_caq_base = None, 0.0
        if s_n3 is not None:
            smooth_counts["norm3"] += 1
            n3w = mx.array(np.array(b_dict["norm3.weight"].astype(mx.float32)) / s_n3).astype(mx.bfloat16)
            n3b = mx.array(np.array(b_dict["norm3.bias"].astype(mx.float32)) / s_n3).astype(mx.bfloat16)
            mx.eval(n3w, n3b)
            out_weights[f"{prefix}norm3.weight"] = n3w
            out_weights[f"{prefix}norm3.bias"] = n3b
            blk_q.norm3.weight = n3w
            blk_q.norm3.bias = n3b
            W_ca_q_eff = W_ca_q_tgt * s_n3[None, :]
            H_ca_q_eff = (H_ca_q / s_n3[:, None]) / s_n3[None, :]
            # Re-compute xc_q after norm3 rescale!
            xc_q = []
            for s_idx in range(n_states):
                cq = blk_q.norm3(x_q[s_idx]).astype(w_dtype_ca)
                mx.eval(cq)
                xc_q.append(cq)
        else:
            W_ca_q_eff = W_ca_q_tgt
            H_ca_q_eff = H_ca_q

        Hinv_u_caq = compute_hinv_u(H_ca_q_eff, damp_perc=damp)
        _, locq = apply_layer_quant(
            out_weights,
            blk_q.cross_attn,
            "q",
            prefix,
            "cross_attn.q",
            W_ca_q_eff,
            Hinv_u_caq,
            H_ca_q_eff,
            b_dict["cross_attn.q.bias"],
            b_caq,
            gs,
        )
        cum_rtn += lr_caq_base
        cum_opt += locq
        del H_ca_q, H_ca_q_eff, Hinv_u_caq, xc_bf

        # Run blk_bf.cross_attn to get ca_o_bf_in & y_ca_bf
        ca_o_bf_in = []
        y_ca_bf = []
        ca_o_bf_id = id(blk_bf.cross_attn.o)

        def hook_ca_bf(self, x, *a, **kw):
            if id(self) == ca_o_bf_id:
                mx.eval(x)
                ca_o_bf_in.append(x)
            return orig_linear_call(self, x, *a, **kw)

        nn.Linear.__call__ = hook_ca_bf
        try:
            for s_idx in range(n_states):
                p_idx = p_indices[s_idx]
                y = blk_bf.cross_attn(
                    blk_bf.norm3(x_bf[s_idx]), ctx_cfg_list[p_idx], None, kv_cache=kv_bf[p_idx]
                )
                mx.eval(y)
                y_ca_bf.append(y)
        finally:
            nn.Linear.__call__ = orig_linear_call
        del kv_bf

        H_ca_o_bf = np.zeros((dim, dim), dtype=np.float64)
        n_cao = 0
        for idx in train_idx:
            x2 = ca_o_bf_in[idx].reshape(-1, dim).astype(mx.float32)
            xxt = mx.matmul(x2.T, x2)
            mx.eval(xxt)
            H_ca_o_bf += np.array(xxt, dtype=np.float64)
            n_cao += x2.shape[0]
        H_ca_o_bf /= float(n_cao)

        W_ca_o = np.array(b_dict["cross_attn.o.weight"].astype(mx.float32), dtype=np.float32)
        b_cao = layer_bits_map[f"{prefix}cross_attn.o"]
        if b_cao is not None:
            s_vo_ca, _ = select_awq_scale(W_ca_o, H_ca_o_bf, b_cao, gs, ALPHAS_VO, min_gain_frac=0.05)
        else:
            s_vo_ca = None
        del H_ca_o_bf

        # Quantize (or preserve bf16) cross_attn.{k, v} using shared H_ctx
        for lname in ("cross_attn.k", "cross_attn.v"):
            W = np.array(b_dict[f"{lname}.weight"].astype(mx.float32), dtype=np.float32)
            bias_mx = b_dict[f"{lname}.bias"]
            if lname == "cross_attn.v" and s_vo_ca is not None:
                smooth_counts["ca_vo"] += 1
                W = W / s_vo_ca[:, None]
                vb = np.array(bias_mx.astype(mx.float32)) / s_vo_ca
                bias_mx = mx.array(vb).astype(mx.bfloat16)
                mx.eval(bias_mx)
                out_weights[f"{prefix}{lname}.bias"] = bias_mx

            attr = lname.split(".")[1]
            lr, lo = apply_layer_quant(
                out_weights,
                blk_q.cross_attn,
                attr,
                prefix,
                lname,
                W,
                Hinv_u_ctx,
                H_ctx,
                bias_mx,
                layer_bits_map[f"{prefix}{lname}"],
                gs,
            )
            cum_rtn += lr
            cum_opt += lo

        kv_q = [blk_q.cross_attn.prepare_kv(c) for c in ctx_cfg_list]
        mx.eval(kv_q)

        ca_o_q_in = []
        ca_o_q_id = id(blk_q.cross_attn.o)

        def hook_ca_q(self, x, *a, **kw):
            if id(self) == ca_o_q_id:
                mx.eval(x)
                ca_o_q_in.append(x)
            return orig_linear_call(self, x, *a, **kw)

        nn.Linear.__call__ = hook_ca_q
        try:
            for s_idx in range(n_states):
                p_idx = p_indices[s_idx]
                _ = blk_q.cross_attn(
                    xc_q[s_idx], ctx_cfg_list[p_idx], None, kv_cache=kv_q[p_idx]
                )
        finally:
            nn.Linear.__call__ = orig_linear_call
        del kv_q, xc_q

        if s_vo_ca is not None:
            s_vo_ca_mx = mx.array(s_vo_ca, dtype=mx.float32)
            ca_o_bf_tgt = [(t.astype(mx.float32) / s_vo_ca_mx) for t in ca_o_bf_in]
            W_ca_o_sc = W_ca_o * s_vo_ca[None, :]
        else:
            ca_o_bf_tgt = ca_o_bf_in
            W_ca_o_sc = W_ca_o

        H_ca_o_q, C_ca_o, Xq_va, Xb_va = accum_gram_and_cross(ca_o_q_in, ca_o_bf_tgt, train_idx, val_idx)
        M_ca_o, _, _ = fit_validated_ridge(H_ca_o_q, C_ca_o, Xq_va, Xb_va)
        ridge_total += 1
        if M_ca_o is not None:
            ridge_accepts += 1
        del Xq_va, Xb_va, C_ca_o, ca_o_bf_in, ca_o_bf_tgt
        Hinv_u_cao = compute_hinv_u(H_ca_o_q, damp_perc=damp)
        W_ca_o_tgt = (W_ca_o_sc @ M_ca_o) if M_ca_o is not None else W_ca_o_sc
        lrco, loco = apply_layer_quant(
            out_weights,
            blk_q.cross_attn,
            "o",
            prefix,
            "cross_attn.o",
            W_ca_o_tgt,
            Hinv_u_cao,
            H_ca_o_q,
            b_dict["cross_attn.o.bias"],
            b_cao,
            gs,
        )
        cum_rtn += lrco
        cum_opt += loco
        del H_ca_o_q, Hinv_u_cao

        for s_idx in range(n_states):
            x_bf[s_idx] = x_bf[s_idx] + y_ca_bf[s_idx]
            yq = blk_q.cross_attn.o(ca_o_q_in[s_idx])
            x_q[s_idx] = x_q[s_idx] + yq
            mx.eval(x_bf[s_idx], x_q[s_idx])
        del ca_o_q_in, y_ca_bf

        # ---- Sub-stage 3: FFN (fc1 -> GELU -> fc2 with 2x7168 blocks) ----
        xm2_bf, xm2_q = [], []
        w_dtype_ffn = _linear_dtype(blk_bf.ffn.fc1)
        for s_idx in range(n_states):
            e3, e4 = e_tuples[s_idx][3], e_tuples[s_idx][4]
            mb = (blk_bf.norm2(x_bf[s_idx]) * (1 + e4) + e3).astype(w_dtype_ffn)
            mq = (blk_q.norm2(x_q[s_idx]) * (1 + e4) + e3).astype(w_dtype_ffn)
            mx.eval(mb, mq)
            xm2_bf.append(mb)
            xm2_q.append(mq)

        H_fc1, C_fc1, Xq_va, Xb_va = accum_gram_and_cross(xm2_q, xm2_bf, train_idx, val_idx)
        M_fc1, _, _ = fit_validated_ridge(H_fc1, C_fc1, Xq_va, Xb_va)
        ridge_total += 1
        if M_fc1 is not None:
            ridge_accepts += 1
        del Xq_va, Xb_va, C_fc1
        Hinv_u_fc1 = compute_hinv_u(H_fc1, damp_perc=damp)
        W_fc1 = np.array(b_dict["ffn.fc1.weight"].astype(mx.float32), dtype=np.float32)
        W_fc1_tgt = (W_fc1 @ M_fc1) if M_fc1 is not None else W_fc1
        lrf1, lof1 = apply_layer_quant(
            out_weights,
            blk_q.ffn,
            "fc1",
            prefix,
            "ffn.fc1",
            W_fc1_tgt,
            Hinv_u_fc1,
            H_fc1,
            b_dict["ffn.fc1.bias"],
            layer_bits_map[f"{prefix}ffn.fc1"],
            gs,
        )
        cum_rtn += lrf1
        cum_opt += lof1
        del H_fc1, Hinv_u_fc1

        act_bf, act_q = [], []
        for s_idx in range(n_states):
            ab = blk_bf.ffn.act(blk_bf.ffn.fc1(xm2_bf[s_idx]))
            aq = blk_q.ffn.act(blk_q.ffn.fc1(xm2_q[s_idx]))
            mx.eval(ab, aq)
            act_bf.append(ab)
            act_q.append(aq)
        del xm2_bf, xm2_q

        # Compute x_bf update & pre-extract 4x3584 fc2 stats so act_bf (~800 MB) is freed immediately
        for s_idx in range(n_states):
            e5 = e_tuples[s_idx][5]
            x_bf[s_idx] = x_bf[s_idx] + blk_bf.ffn.fc2(act_bf[s_idx]) * e5
            mx.eval(x_bf[s_idx])

        fc2_slices = []
        for bi in range(4):
            c0, c1 = bi * quarter_ffn, (bi + 1) * quarter_ffn
            fc2_slices.append(
                accum_gram_and_cross(act_q, act_bf, train_idx, val_idx, col_slice=slice(c0, c1))
            )
        del act_bf, blk_bf
        gc.collect()
        mx.clear_cache()

        W_fc2 = np.array(b_dict["ffn.fc2.weight"].astype(mx.float32), dtype=np.float32)
        b_fc2 = layer_bits_map[f"{prefix}ffn.fc2"]
        if b_fc2 is None:
            w2_parts = []
            for bi in range(4):
                c0, c1 = bi * quarter_ffn, (bi + 1) * quarter_ffn
                H_b, C_b, Xq_va, Xb_va = fc2_slices[bi]
                fc2_slices[bi] = None
                M_b, _, _ = fit_validated_ridge(H_b, C_b, Xq_va, Xb_va)
                ridge_total += 1
                if M_b is not None:
                    ridge_accepts += 1
                W_sl = W_fc2[:, c0:c1]
                W_sl_tgt = (W_sl @ M_b) if M_b is not None else W_sl
                w2_parts.append(mx.array(W_sl_tgt).astype(mx.bfloat16))
                del Xq_va, Xb_va, C_b, H_b, M_b, W_sl_tgt
            wf2 = mx.concatenate(w2_parts, axis=1)
            mx.eval(wf2)
            out_weights[f"{prefix}ffn.fc2.weight"] = wf2
            blk_q.ffn.fc2.weight = wf2
            mx.eval(blk_q.ffn.fc2.parameters())
        else:
            q2_parts, s2_parts, b2_parts = [], [], []
            for bi in range(4):
                c0, c1 = bi * quarter_ffn, (bi + 1) * quarter_ffn
                H_b, C_b, Xq_va, Xb_va = fc2_slices[bi]
                fc2_slices[bi] = None
                M_b, _, _ = fit_validated_ridge(H_b, C_b, Xq_va, Xb_va)
                ridge_total += 1
                if M_b is not None:
                    ridge_accepts += 1
                del Xq_va, Xb_va, C_b
                Hinv_u_b = compute_hinv_u(H_b, damp_perc=damp)
                W_sl = W_fc2[:, c0:c1]
                W_sl_tgt = (W_sl @ M_b) if M_b is not None else W_sl
                qb, sb, bb, lrb, lob = clip_gptq_mlx(W_sl_tgt, Hinv_u_b, H_b, b_fc2, gs)
                cum_rtn += lrb
                cum_opt += lob
                q2_parts.append(qb)
                s2_parts.append(sb)
                b2_parts.append(bb)
                del H_b, Hinv_u_b, M_b, W_sl_tgt

            qf2 = mx.concatenate(q2_parts, axis=1)
            sf2 = mx.concatenate(s2_parts, axis=1)
            bf2 = mx.concatenate(b2_parts, axis=1)
            mx.eval(qf2, sf2, bf2)
            out_weights[f"{prefix}ffn.fc2.weight"] = qf2
            out_weights[f"{prefix}ffn.fc2.scales"] = sf2
            out_weights[f"{prefix}ffn.fc2.biases"] = bf2
            blk_q.ffn.fc2 = replace_quantized_linear(
                blk_q.ffn.fc2, qf2, sf2, bf2, b_dict["ffn.fc2.bias"], b_fc2, gs
            )

        for s_idx in range(n_states):
            e5 = e_tuples[s_idx][5]
            x_q[s_idx] = x_q[s_idx] + blk_q.ffn.fc2(act_q[s_idx]) * e5
            mx.eval(x_q[s_idx])

        del act_q, fc2_slices, blk_q, b_items, b_dict, e_tuples
        gc.collect()
        mx.clear_cache()

        if blk_idx in (0, 4, 9, 14, 19, 24, 29):
            va_q = mx.concatenate([x_q[i].astype(mx.float32) for i in val_idx], axis=0)
            va_b = mx.concatenate([x_bf[i].astype(mx.float32) for i in val_idx], axis=0)
            d = va_q - va_b
            rel = float(mx.sqrt(mx.mean(d * d)) / (mx.std(va_b) + 1e-12))
            hw = (1.0 - cum_opt / max(cum_rtn, 1e-12)) * 100.0
            print(
                f"  {tier_tag} blk {blk_idx:2d}/29 ({time.time() - tb:.1f}s): "
                f"val_hid_rel={rel:.4f} | H-wMSE -{hw:.1f}% | ridge={ridge_accepts}/{ridge_total}",
                flush=True,
            )

    # ---- Final unquantized Head input alignment ----
    head_mod = Head(dim, cfg.out_dim, cfg.patch_size, cfg.eps)
    head_items = [(k[len("head.") :], bf16_raw[k]) for k in bf16_raw if k.startswith("head.")]
    head_mod.load_weights(head_items, strict=True)
    mx.eval(head_mod.parameters())
    e_head_states = shared["e_head_states"]
    h_bf_in, h_q_in = [], []
    for s_idx in range(n_states):
        eh = e_head_states[s_idx]
        if eh.ndim == 2:
            eh = eh[:, None, :]
        mod = head_mod.modulation[:, None, :, :] + eh[:, :, None, :]
        eh0, eh1 = mod[:, :, 0, :], mod[:, :, 1, :]
        hb = head_mod.norm(x_bf[s_idx]) * (1 + eh1) + eh0
        hq = head_mod.norm(x_q[s_idx]) * (1 + eh1) + eh0
        mx.eval(hb, hq)
        h_bf_in.append(hb)
        h_q_in.append(hq)
    H_hd, C_hd, Xq_va, Xb_va = accum_gram_and_cross(h_q_in, h_bf_in, train_idx, val_idx)
    M_hd, va0, va1 = fit_validated_ridge(H_hd, C_hd, Xq_va, Xb_va)
    ridge_total += 1
    if M_hd is not None:
        ridge_accepts += 1
        W_hd = np.array(bf16_raw["head.head.weight"].astype(mx.float32), dtype=np.float32)
        out_weights["head.head.weight"] = mx.array(W_hd @ M_hd).astype(mx.bfloat16)
        mx.eval(out_weights["head.head.weight"])
        print(f"  q{bits} head aligned: val_mse {va0:.5f} -> {va1:.5f}", flush=True)

    del bf16_raw, x_bf, x_q, h_bf_in, h_q_in, head_mod, H_hd, C_hd, Xq_va, Xb_va
    gc.collect()
    mx.clear_cache()

    # ---- Validate & Save ----
    n_quant = len(layer_bits_map) - n_bf16_layers
    assert len(out_weights) == 825 + 2 * n_quant, (
        f"{tier_tag}: expected {825 + 2 * n_quant} tensors, got {len(out_weights)}"
    )
    assert sum(1 for k in out_weights if k.endswith(".scales")) == n_quant
    assert sum(1 for k in out_weights if k.endswith(".biases")) == n_quant
    bad = [
        k
        for k, v in out_weights.items()
        if v.dtype != mx.uint32
        and (mx.any(mx.isnan(v)).item() or mx.any(mx.isinf(v)).item())
    ]
    if bad:
        raise RuntimeError(f"{tier_tag}: NaN/Inf in {bad[:5]}")

    out_dir = out_base / f"Wan2.2-TI2V-5B-MLX-{tier_tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_out = out_dir / "model.safetensors"
    meta = {
        "quantization_method": "awq-smooth-clip-gptq-ecridge",
        "bits": str(bits),
        "group_size": str(gs),
        "preset": preset,
    }
    mx.save_safetensors(str(model_out), out_weights, metadata=meta)

    cfg_out = dict(base_cfg_json)
    if preset == "uniform":
        cfg_out["quantization"] = {"group_size": gs, "bits": bits}
    else:
        cfg_out["quantization"] = {
            "group_size": gs,
            "bits": bits,
            "preset": preset,
            "layer_bits": {k: v for k, v in layer_bits_map.items() if v is not None},
        }
    with open(out_dir / "config.json", "w") as f:
        json.dump(cfg_out, f, indent=2)

    for asset in ("t5_encoder.safetensors", "vae.safetensors"):
        lp = out_dir / asset
        if lp.exists() or lp.is_symlink():
            lp.unlink()
        lp.symlink_to(f"../{bf16_dir.name}/{asset}")

    pct = (1.0 - cum_opt / max(cum_rtn, 1e-12)) * 100.0
    size_gb = model_out.stat().st_size / (1024**3)
    print(
        f"DONE {tier_tag}: {size_gb:.2f} GiB | H-wMSE -{pct:.2f}% | "
        f"ridge={ridge_accepts}/{ridge_total} | smoothed norm3={smooth_counts['norm3']}/30 "
        f"sa_vo={smooth_counts['sa_vo']}/30 ca_vo={smooth_counts['ca_vo']}/30 "
        f"({time.time() - t_tier:.1f}s)",
        flush=True,
    )
    del out_weights
    gc.collect()
    mx.clear_cache()


def save_stage2_cache(shared: dict, cache_prefix: Path):
    tensors = {}
    for k, v in shared["non_block"].items():
        tensors[f"non_block.{k}"] = v
    for i, t in enumerate(shared["x0_states"]):
        tensors[f"x0.{i}"] = t
    for i, t in enumerate(shared["e0_states"]):
        tensors[f"e0.{i}"] = t
    for i, t in enumerate(shared["e_head_states"]):
        tensors[f"eh.{i}"] = t
    for i, t in enumerate(shared["ctx_cfg_list"]):
        tensors[f"ctx.{i}"] = t
    tensors["rope_cos"] = shared["rope_cos_sin"][0]
    tensors["rope_sin"] = shared["rope_cos_sin"][1]
    tensors["freqs"] = shared["freqs"]
    for v in tensors.values():
        mx.eval(v)
    mx.save_safetensors(str(cache_prefix) + ".safetensors", tensors)
    np.savez(
        str(cache_prefix) + "_meta.npz",
        p_indices=np.array(shared["p_indices"], dtype=np.int32),
        grid_sizes=np.array(shared["grid_sizes"], dtype=np.int32),
        seq_lens=np.array(shared["seq_lens"], dtype=np.int32),
        H_ctx=shared["H_ctx"],
        Hinv_u_ctx=shared["Hinv_u_ctx"],
    )
    print(f"[stage 2] Saved cache to {cache_prefix}.safetensors (+ _meta.npz)", flush=True)


def load_stage2_cache(cache_prefix: Path) -> dict:
    tensors = mx.load(str(cache_prefix) + ".safetensors")
    meta = np.load(str(cache_prefix) + "_meta.npz")
    non_block = {
        k[len("non_block.") :]: v for k, v in tensors.items() if k.startswith("non_block.")
    }
    x0_states = [tensors[f"x0.{i}"] for i in range(72)]
    e0_states = [tensors[f"e0.{i}"] for i in range(72)]
    e_head_states = [tensors[f"eh.{i}"] for i in range(72)]
    ctx_cfg_list = [tensors[f"ctx.{i}"] for i in range(len(CALIB_PROMPTS))]
    for v in tensors.values():
        mx.eval(v)
    return {
        "non_block": non_block,
        "x0_states": x0_states,
        "e0_states": e0_states,
        "e_head_states": e_head_states,
        "p_indices": [int(x) for x in meta["p_indices"].tolist()],
        "ctx_cfg_list": ctx_cfg_list,
        "rope_cos_sin": (tensors["rope_cos"], tensors["rope_sin"]),
        "freqs": tensors["freqs"],
        "grid_sizes": [tuple(int(x) for x in row) for row in meta["grid_sizes"].tolist()],
        "seq_lens": [int(x) for x in meta["seq_lens"].tolist()],
        "H_ctx": meta["H_ctx"],
        "Hinv_u_ctx": meta["Hinv_u_ctx"],
    }


def main():
    mx.set_cache_limit(2 * 1024**3)
    p = argparse.ArgumentParser(description="Max-fidelity drop-in quantizer for Wan 2.2 TI2V-5B")
    p.add_argument(
        "--bf16-dir",
        type=Path,
        default=Path("./models/Wan2.2-TI2V-5B-MLX-bf16"),
    )
    p.add_argument("--out-base", type=Path, default=Path("./models"))
    p.add_argument("--tiers", type=int, nargs="+", default=[6, 4, 8])
    p.add_argument(
        "--preset",
        type=str,
        default="uniform",
        choices=["uniform", "q4-ultra", "q6-ultra", "q8-ultra"],
        help="Quantization bit-allocation preset",
    )
    p.add_argument("--group-size", type=int, default=32)
    p.add_argument("--damp", type=float, default=0.01)
    p.add_argument("--suffix", type=str, default="max")
    p.add_argument(
        "--stage2-cache",
        type=Path,
        default=Path("./cache/wan_max_stage2"),
    )
    args = p.parse_args()

    t_all = time.time()
    cfg, _ = load_wan_config(args.bf16_dir)
    with open(args.bf16_dir / "config.json") as f:
        base_cfg_json = json.load(f)

    st_sf = Path(str(args.stage2_cache) + ".safetensors")
    st_npz = Path(str(args.stage2_cache) + "_meta.npz")
    if st_sf.exists() and st_npz.exists():
        print(f"[stage 2] Loading cached states from {st_sf}...", flush=True)
        shared = load_stage2_cache(args.stage2_cache)
    else:
        shared = collect_stage2(args.bf16_dir, cfg, args.damp)
        save_stage2_cache(shared, args.stage2_cache)

    if args.preset == "uniform":
        for bits in args.tiers:
            build_one_tier(
                bf16_dir=args.bf16_dir,
                out_base=args.out_base,
                cfg=cfg,
                base_cfg_json=base_cfg_json,
                shared=shared,
                bits=bits,
                gs=args.group_size,
                damp=args.damp,
                suffix=args.suffix,
                preset="uniform",
            )
    else:
        build_one_tier(
            bf16_dir=args.bf16_dir,
            out_base=args.out_base,
            cfg=cfg,
            base_cfg_json=base_cfg_json,
            shared=shared,
            bits=PRESET_DEFAULT_BITS[args.preset],
            gs=args.group_size,
            damp=args.damp,
            suffix=args.suffix,
            preset=args.preset,
        )

    print(f"\nALL_DONE in {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()

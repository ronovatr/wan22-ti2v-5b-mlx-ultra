# Wan 2.2 TI2V-5B MLX-Ultra

Mixed-bit quantization scripts, parity benchmarks, and 32 GB Mac fixes for Wan 2.2 TI2V-5B and UMT5-XXL on Apple Silicon (MLX), paired with [ronovatr/mlx-video-ultra](https://github.com/ronovatr/mlx-video-ultra) (an MIT fork of [Blaizzy/mlx-video](https://github.com/Blaizzy/mlx-video)). Pre-quantized weights: [ronovatr/Wan2.2-TI2V-5B-MLX-Ultra](https://huggingface.co/ronovatr/Wan2.2-TI2V-5B-MLX-Ultra).

The mixed-bit recipes (`q4-ultra`, `q6-ultra`, `q8-ultra`, `group_size=32`) use AWQ channel smoothing, Clip-GPTQ, and validation-gated Error-Compensating Ridge (EC-Ridge) alignment. On a 32 GB Mac mini, the recommended `q6-ultra` DiT (4.79 GiB) + `q8max` T5 (5.95 GiB) stack totals 10.74 GiB vs 19.90 GiB for bf16, matches bf16 at 24.92 dB PSNR / 0.9369 SSIM on 40-step same-noise T2V, and renders native 1280x704x81 with 0 swapouts.

## Install

These weights use per-layer `layer_bits` in `config.json` and `t5_quantization` metadata in the T5 safetensors header, so they will not load on unpatched upstream `mlx-video`.

Install the patched fork (includes all loader and runtime fixes):

```bash
pip install git+https://github.com/ronovatr/mlx-video-ultra.git
```

Or patch an existing `Blaizzy/mlx-video` checkout with [patches/mlx-video-ultra-support.patch](patches/mlx-video-ultra-support.patch), or run the idempotent patchers against your installed site-packages:

```bash
python scripts/patch_mlxvideo_32gb.py
python scripts/patch_t5_loader.py
python scripts/patch_wan_loader.py
```

## Usage

For 720p / 81 frames on a 32 GB Mac (26.8 GB Metal wired limit), run sampling and VAE decode in separate processes so the fp32 VAE does not share an allocator high-water mark with T5 and the DiT:

```bash
python -m mlx_video.models.wan_2.generate \
  --model-dir ./models/Wan2.2-TI2V-5B-MLX-q6-ultra \
  --prompt "Cinematic aerial tracking shot gliding over a misty emerald mountain fjord at sunrise..." \
  --width 1280 --height 704 --num-frames 81 --steps 40 --guide-scale 5.0 --shift 5.0 --seed 42 \
  --save-latents ./latents_720p.npz

python scripts/vae_decode.py \
  --model-dir ./models/Wan2.2-TI2V-5B-MLX-q6-ultra \
  --latents ./latents_720p.npz \
  --output ./showcase_720p.mp4 \
  --tiling aggressive
```

## What is patched in `mlx-video`

- Re-seed before initial noise sampling (`generate.py`): upstream called `mx.random.seed(seed)` before `load_t5_encoder()` and `load_wan_model()`. Because `nn.quantize()` consumes global MLX PRNG draws proportional to the number of quantized layers (0 in bf16, 300 in uniform q4/q6, 299 in q4/q6-ultra, 290 in q8-ultra), bf16 and quantized runs with the same `--seed` were silently sampling different initial noise tensors. Calling `mx.random.seed(seed)` right before `mx.random.normal(target_shape)` fixes cross-tier reproducibility.
- Mixed-bit `layer_bits` dispatch (`utils.py`): `load_wan_model` and `load_t5_encoder` read per-layer bit maps so sensitive layers can stay at 6-bit, 8-bit, or bf16 while bulk FFN layers drop to 4-bit or 6-bit. Uniform configs remain backward compatible.
- Preserve UMT5 `pos_embedding` in bf16 (`utils.py`): quantizing every `nn.Embedding` packed all 24 `(32, 64)` relative attention bias tables (96 KiB total) across 64 heads into a single `group_size=64` group, causing noticeable color and semantic drift. Setting `"keep_pos_embedding": true` skips those 96 KiB tables.
- Unpadded `encode_text` (`utils.py`): upstream padded every prompt to 512 tokens across all 24 T5 blocks and sliced at the end. Tokenizing with `padding=False` gives the same embeddings and cuts 6-prompt encode time from ~2.58-2.75 s down to 0.45-0.52 s (4.5-5.9x faster).
- 32 GB Mac memory fixes (`utils.py`, `generate.py`): keep bf16 T5 weights native instead of upcasting to fp32 at load (avoids a ~34 GB peak), and add `--save-latents` for separate-process decoding via `scripts/vae_decode.py`.

## Quantization notes

Profiling held-out CFG error per GiB on Wan 2.2 TI2V-5B showed large layer skew:
- `self_attn.k` has 3.6118 CFG MSE/GiB, about 27x higher than FFN projections (0.134-0.138).
- `blocks.29` alone accounts for 0.2215 CFG MSE, about 10x any earlier block.

Presets built by `scripts/wan_max_quant.py` (`group_size=32`):
- `q4-ultra` (3.69 GiB): `blocks.29.self_attn.k` in bf16, rest of `blocks.29` and all `self_attn.k` at 8-bit, other attention linears at 6-bit, `blocks.0..28` FFNs at 4-bit.
- `q6-ultra` (4.79 GiB): `blocks.29.self_attn.k` in bf16, rest of `blocks.29`, all attention linears, and top-6 `ffn.fc2` blocks at 8-bit, remaining FFNs at 6-bit.
- `q8-ultra` (5.45 GiB): all 10 linears in `blocks.29` kept in bf16, `blocks.0..28` at 8-bit.

On UMT5-XXL, a 20-prompt unseen sweep (10 short, 10 long) showed that 4-bit and 6-bit T5 can still hit occasional late-block (`blocks.18, 22, 23`) unscaled-`QK^T` softmax flips on spatially dense prompts (`q6ultra` had 1/20 >20% spike; `q4ultra` had 6/20). `q8max` (5.95 GiB) had 0/20 spikes >20% and 2.99% median error, so `q8max` is the default T5 recommendation for `q6-ultra` and `q8-ultra`. `q6ultra` (5.35 GiB) and `q4ultra` (4.04 GiB) remain available when RAM is tighter.

## Benchmarks

### 1. Same-noise 40-step T2V (832x480x25f, seed 42)

Prompt: *"Static medium shot of a red fox sitting on a snow-covered mossy boulder in a sunlit pine forest at golden hour, warm sunbeams filtering through tall trees, drifting snow flurries, crisp 35mm film photography"*

All 7 runs used two-phase `--save-latents` + `vae_decode.py --tiling aggressive` after the PRNG seed fix (`swapouts_delta=0` across all 14 phases on a 32 GB Mac mini):

| Stack | DiT + T5 size | T5 encode | Denoise (40 steps) | Mean PSNR (f24) | SSIM | NCC | dRGB vs bf16 | std |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| bf16 reference | 19.90 GiB | 15.4 s | 177.4 s | ref | 1.0000 | 1.0000 | (0.00, 0.00, 0.00) | 90.62 |
| Stock q4 RTN + bf16 T5 | 13.28 GiB (2.70G DiT) | 15.4 s | 166.1 s | 17.06 dB (16.61) | 0.7163 | 0.9211 | (-3.44, -4.17, -3.37) | 88.04 |
| q4-ultra + bf16 T5 | 14.27 GiB (3.69G DiT) | 15.3 s | 170.9 s | 18.40 dB (18.78) | 0.8121 | 0.9426 | (+0.19, +0.31, -1.80) | 90.31 |
| Stock q6 RTN + bf16 T5 | 14.54 GiB (3.96G DiT) | 15.6 s | 177.7 s | 23.45 dB (23.44) | 0.9140 | 0.9821 | (-0.52, -0.71, -0.17) | 90.65 |
| q6-ultra + bf16 T5 | 15.37 GiB (4.79G DiT) | 15.2 s | 181.4 s | 23.57 dB (24.42) | 0.9176 | 0.9826 | (+0.25, +0.04, -0.20) | 90.64 |
| q8-ultra + bf16 T5 | 16.03 GiB (5.45G DiT) | 16.5 s | 187.6 s | 25.05 dB (25.54) | 0.9353 | 0.9876 | (+0.01, +0.07, -0.10) | 90.35 |
| q6-ultra + q8max T5 (recommended) | 10.74 GiB | 8.9 s | 181.6 s | 24.92 dB (25.82) | 0.9369 | 0.9872 | (+0.23, +0.23, +0.01) | 90.42 |

### 2. DiT forward-pass parity (`scripts/parity_awq.py`, vs bf16)

| Tier | Size | Bench A (t=500) rel_rms | Bench A ncc | Held-out CFG (gs=5.0) rel_rms | Held-out CFG ncc | CFG MSE vs RTN |
|---|---:|---:|---:|---:|---:|---:|
| q8 (RTN gs64) | ~5.00 GiB | 2.78% | 0.9996 | 10.78% | 0.9941 | - |
| q8-max (gs32) | 5.31 GiB | 2.35% | 0.9997 | 9.64% | 0.9953 | -21.8% |
| q8-ultra (gs32+bf16) | 5.45 GiB | 2.14% | 0.9998 | 9.17% | 0.9957 | -29.0% |
| q6 (RTN gs64) | 3.96 GiB | 7.47% | 0.9972 | 19.24% | 0.9813 | - |
| q6-max (gs32) | 4.17 GiB | 4.15% | 0.9991 | 12.69% | 0.9918 | -55.2% |
| q6-ultra (gs32+mix) | 4.79 GiB | 3.07% | 0.9995 | 10.30% | 0.9946 | -71.0% |
| q4 (RTN gs64) | ~2.70 GiB | 28.86% | 0.9598 | 45.41% | 0.9011 | - |
| q4-max (gs32) | 3.03 GiB | 15.28% | 0.9884 | 32.02% | 0.9485 | -48.9% |
| q4-ultra (gs32+mix) | 3.69 GiB | 8.97% | 0.9960 | 18.69% | 0.9801 | -79.3% |

`q4-ultra` (3.69 GiB) beats stock `q6` RTN (3.96 GiB) on held-out CFG; `q6-ultra` (4.79 GiB) beats stock `q8` RTN (~5.00 GiB).

### 3. UMT5-XXL encoder parity (`scripts/bench_t5_max.py` + 20-prompt sweep, bf16 = 10.58 GiB)

| Variant | Size | Cold load | Encode (6p) | 6p rel_rms | 20p mean / med | 20p spikes (>0.20) | DiT drift rel | CFG drift rel |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| q4embed (legacy gs64) | 2.98 GiB | 3.94 s | 0.44 s | 50.69% | - | - | 3.54% | 20.38% |
| q4max (gs32) | 3.31 GiB | 3.98 s | 0.45 s | 23.04% | 24.50% / 21.07% | 11/20 | 2.43% | 14.87% |
| q4ultra (mix + QAT) | 4.04 GiB | 4.82 s | 0.46 s | 13.77% | 15.85% / 11.95% | 6/20 | 2.19% | 13.36% |
| q6max (gs32) | 4.63 GiB | 5.55 s | 0.49 s | 14.24% | 9.46% / 5.63% | 3/20 | 2.21% | 13.14% |
| q6ultra (mix + QAT) | 5.35 GiB | 6.36 s | 0.49 s | 5.13% | 6.19% / 3.95% | 1/20 | 1.98% | 12.59% |
| q8linear (bf16 emb) | 6.54 GiB | 8.41 s | 0.52 s | 7.80% | - | - | 2.03% | 12.90% |
| q8max (gs32, default) | 5.95 GiB | 7.09 s | 0.51 s | 4.02% | 4.08% / 2.99% | 0/20 | 1.90% | 11.75% |

### 4. 720p / 81f timing on 32 GB Mac mini (`q6-ultra`, 1280x704x81, 40 steps)

Not fast on a base Mac mini (compute-bound at 1280x704), but fits cleanly without touching swap:
- Phase 1 (T5 + 40-step denoise): T5 8.1 s, model load 5.7 s, denoise 2029.4 s (50.73 s/it), `swapouts_delta=0`.
- Phase 2 (`vae_decode.py --tiling aggressive`): 712 s (~12 min), `swapouts_delta=0`.

## Re-quantizing from bf16

Pre-quantized weights are hosted at [ronovatr/Wan2.2-TI2V-5B-MLX-Ultra](https://huggingface.co/ronovatr/Wan2.2-TI2V-5B-MLX-Ultra). To reproduce from a bf16 checkpoint locally:

```bash
python scripts/wan_max_quant.py --bf16-dir ./models/Wan2.2-TI2V-5B-MLX-bf16 --out-base ./models --preset q4-ultra
python scripts/wan_max_quant.py --bf16-dir ./models/Wan2.2-TI2V-5B-MLX-bf16 --out-base ./models --preset q6-ultra
python scripts/wan_max_quant.py --bf16-dir ./models/Wan2.2-TI2V-5B-MLX-bf16 --out-base ./models --preset q8-ultra

python scripts/t5_max_quant.py --preset q8max --bf16 ./models/Wan2.2-TI2V-5B-MLX-bf16/t5_encoder.safetensors --out ./models/t5_encoder_q8max.safetensors
python scripts/t5_max_quant.py --preset q4ultra --bf16 ./models/Wan2.2-TI2V-5B-MLX-bf16/t5_encoder.safetensors --out ./models/t5_encoder_q4ultra.safetensors
python scripts/t5_distill_qat.py --student ./models/t5_encoder_q4ultra.safetensors --out ./models/t5_encoder_q4ultra.safetensors
```

## Repo layout

- `patches/mlx-video-ultra-support.patch`: unified diff against `Blaizzy/mlx-video`
- `scripts/wan_max_quant.py`: Wan 2.2 DiT mixed-bit quantizer (AWQ-Smooth + Clip-GPTQ + EC-Ridge)
- `scripts/t5_max_quant.py`, `scripts/t5_distill_qat.py`: UMT5-XXL AWQ/Clip-GPTQ quantizer and norms/pos distillation
- `scripts/wan_distill_qat.py`: held-out bf16-gated CFG modulation distillation
- `scripts/parity_awq.py`, `scripts/bench_t5_max.py`, `scripts/audit_wan.py`: parity benchmarks and NaN/zero-scale audit
- `scripts/vae_decode.py`, `scripts/guard.sh`: separate-process VAE decoder and `vm_stat` swapout guard
- `scripts/patch_mlxvideo_32gb.py`, `scripts/patch_t5_loader.py`, `scripts/patch_wan_loader.py`: idempotent site-packages patchers

## Credits & License

Base model weights: Alibaba Wan Team (`Wan-AI/Wan2.2-TI2V-5B`) and Google (`google/umt5-xxl`), Apache-2.0.
MLX runtime: upstream `Blaizzy/mlx-video` (MIT; upstream copyright notice preserved in the fork).
Scripts and patches in this repo: MITNC-1.0 (`LICENSE`, `LicenseRef-MITNC-1.0` — MIT + No Claude,
source-available, not OSI open source; excludes Anthropic, PBC, its affiliates and systems from any rights).

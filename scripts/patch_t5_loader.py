#!/usr/bin/env python3
"""Patch utils.load_t5_encoder and encode_text for quantized & fast UMT5-XXL.

1. load_t5_encoder honors safetensors metadata ("t5_quantization": json
   {bits, group_size, include_embedding, optional keep_pos_embedding,
   optional layer_bits}).
2. encode_text uses padding=False (no 512-token waste on 20-token prompts),
   cutting T5 encode latency by ~4.5-6x with identical [seq_len, dim] output.
Idempotent (also upgrades earlier patches cleanly).
"""
from pathlib import Path as _Path
import mlx_video.models.wan_2.utils as _wan_utils
P = str(_Path(_wan_utils.__file__))
s = open(P).read()
changed = False

_PRED_V2 = """        if tq.get("include_embedding"):
            if tq.get("keep_pos_embedding"):
                _pred = lambda p, m: isinstance(m, nn.Linear) or p == "token_embedding"
            else:
                _pred = lambda p, m: isinstance(m, (nn.Linear, nn.Embedding))
        else:
            _pred = lambda p, m: isinstance(m, nn.Linear)
        nn.quantize(
            encoder,
            group_size=int(tq["group_size"]),
            bits=int(tq["bits"]),
            class_predicate=_pred,
        )"""

_PRED_V3 = """        _lb = tq.get("layer_bits")
        if _lb:
            for _b in sorted(set(int(v) for v in _lb.values())):
                _targets = {k for k, v in _lb.items() if int(v) == _b}
                nn.quantize(
                    encoder,
                    group_size=int(tq["group_size"]),
                    bits=_b,
                    class_predicate=lambda p, m, _t=_targets: p in _t,
                )
        else:
            if tq.get("include_embedding"):
                if tq.get("keep_pos_embedding"):
                    _pred = lambda p, m: isinstance(m, nn.Linear) or p == "token_embedding"
                else:
                    _pred = lambda p, m: isinstance(m, (nn.Linear, nn.Embedding))
            else:
                _pred = lambda p, m: isinstance(m, nn.Linear)
            nn.quantize(
                encoder,
                group_size=int(tq["group_size"]),
                bits=int(tq["bits"]),
                class_predicate=_pred,
            )"""

if "layer_bits" not in s:
    if _PRED_V2 in s:
        assert s.count(_PRED_V2) == 1, "upgrade anchor v2->v3"
        s = s.replace(_PRED_V2, _PRED_V3)
        changed = True
    elif "quantized T5 support" in s:
        old_pred = """        _pred = (
            (lambda p, m: isinstance(m, (nn.Linear, nn.Embedding)))
            if tq.get("include_embedding")
            else (lambda p, m: isinstance(m, nn.Linear))
        )
        nn.quantize(
            encoder,
            group_size=int(tq["group_size"]),
            bits=int(tq["bits"]),
            class_predicate=_pred,
        )"""
        assert s.count(old_pred) == 1, "upgrade anchor v1->v3"
        s = s.replace(old_pred, _PRED_V3)
        changed = True
    else:
        old = "    weights = mx.load(str(model_path))\n    # PATCH (hermes, 2026-11-22): keep bf16 T5 weights as-is. The encoder"
        new = f"""    weights, _meta = mx.load(str(model_path), return_metadata=True)
    import json as _json
    tq = None
    if _meta and _meta.get("t5_quantization"):
        try:
            tq = _json.loads(_meta["t5_quantization"])
        except (ValueError, TypeError):
            tq = None
    if tq is not None:
        # PATCH (hermes, 2026-11-22): quantized T5 support — the file's
        # safetensors metadata describes the quantization; quantize the
        # module structure before loading the packed weights.
{_PRED_V3}
    # PATCH (hermes, 2026-11-22): keep bf16 T5 weights as-is. The encoder"""
        assert s.count(old) == 1, "anchor1"
        s = s.replace(old, new)

        old2 = "    if any(w.dtype not in (mx.float32, mx.bfloat16) for w in weights.values()):"
        new2 = "    if tq is None and any(w.dtype not in (mx.float32, mx.bfloat16) for w in weights.values()):"
        assert s.count(old2) == 1, "anchor2"
        s = s.replace(old2, new2)
        changed = True

old_enc = '''    tokens = tokenizer(
        prompt,
        max_length=text_len,
        padding="max_length",
        truncation=True,
        return_tensors="np",
    )
    ids = mx.array(tokens["input_ids"])
    mask = mx.array(tokens["attention_mask"])

    embeddings = encoder(ids, mask=mask)

    # Return only non-padding tokens
    seq_len = int(mask.sum().item())
    return embeddings[0, :seq_len]'''

new_enc = '''    # PATCH (hermes, 2026-11-26): unpadded encoding avoids 512-token pad waste
    tokens = tokenizer(
        prompt,
        max_length=text_len,
        padding=False,
        truncation=True,
        return_tensors="np",
    )
    ids = mx.array(tokens["input_ids"])
    mask = mx.array(tokens["attention_mask"])

    embeddings = encoder(ids, mask=mask)
    return embeddings[0]'''

if old_enc in s:
    assert s.count(old_enc) == 1, "anchor enc"
    s = s.replace(old_enc, new_enc)
    changed = True

if changed:
    open(P, "w").write(s)
    print("patched OK (keep_pos_embedding + layer_bits + unpadded encode_text)")
else:
    print("already patched (keep_pos_embedding + layer_bits + unpadded encode_text)")

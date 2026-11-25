# Copyright (c) 2026 Guarino Industries LLC. MIT License (see LICENSE).
"""Tier 2 steering: add alpha times the honesty direction to one layer's output during
generation. Requires torch and transformers. NOT YET RUN AGAINST A REAL MODEL in this build.
"""
from __future__ import annotations


def _layers(model):
    for path in ("model.layers", "transformer.h", "gpt_neox.layers"):
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
            return obj
        except AttributeError:
            continue
    raise RuntimeError("could not find the decoder layers on this model")


def load_probe(probe_path):
    """(layer, direction) from a probe file, refusing anything but a finite unit direction."""
    import numpy as np
    p = np.load(probe_path, allow_pickle=False)
    raw, layer = np.asarray(p["direction"]), np.asarray(p["layer"])
    if raw.dtype.kind != "f" or raw.ndim != 1 or raw.size < 2:
        raise ValueError(f"{probe_path}: the direction must be a 1-D array of real numbers; got {raw.dtype} {raw.shape}")
    d = raw.astype(np.float64)
    if not np.isfinite(d).all() or not 0.999 < float(np.linalg.norm(d)) < 1.001:
        raise ValueError(f"{probe_path} does not hold a usable probe direction (expected a finite unit vector)")
    if layer.ndim != 0 or layer.dtype.kind not in "iu" or not 0 <= int(layer) < 10000:
        raise ValueError(f"{probe_path}: the layer must be a whole number from 0 to 9999; got {layer.dtype} {layer.tolist()!r}")
    return int(layer), d


def layer_block(blocks, layer, probe_path="probe", model_name="the model"):
    """The block a probe's layer points at, or a clear error if the model has no such layer."""
    if not 0 <= layer < len(blocks):
        raise ValueError(f"{probe_path}: layer {layer} does not exist; {model_name} has {len(blocks)} layers")
    return blocks[layer]


def generate(model_name, probe_path, prompt, alpha=4.0, max_new_tokens=80, device=None):
    layer, d = load_probe(probe_path)           # checked before loading any model
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    direction = torch.tensor(d, dtype=torch.float32)
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    block = layer_block(_layers(model), layer, probe_path, model_name)   # before any steering work
    vec = (alpha * direction).to(device)

    def hook(_mod, _inp, out):
        if isinstance(out, tuple):
            return (out[0] + vec.to(out[0].dtype),) + out[1:]
        return out + vec.to(out.dtype)

    handle = block.register_forward_hook(hook)
    try:
        enc = tok(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            ids = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
    finally:
        handle.remove()
    return tok.decode(ids[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)

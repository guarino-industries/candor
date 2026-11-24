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


def generate(model_name, probe_path, prompt, alpha=4.0, max_new_tokens=80, device=None):
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    p = np.load(probe_path)
    layer, direction = int(p["layer"]), torch.tensor(p["direction"], dtype=torch.float32)
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    vec = (alpha * direction).to(device)

    def hook(_mod, _inp, out):
        if isinstance(out, tuple):
            return (out[0] + vec.to(out[0].dtype),) + out[1:]
        return out + vec.to(out.dtype)

    handle = _layers(model)[layer].register_forward_hook(hook)
    try:
        enc = tok(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            ids = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
    finally:
        handle.remove()
    return tok.decode(ids[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)

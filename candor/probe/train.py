# Copyright (c) 2026 Guarino Industries LLC. MIT License (see LICENSE).
"""Tier 2 training: linear honesty probes over hidden-state activations. numpy + scikit-learn.

Input is an array acts[n, layers, d] with labels and fact_idx[n] naming which fact each row
came from. collect.py records every fact under both instructions with both a true and a false
answer, and saves two labels: truth (1 = the stated answer is true) and instruction (1 = told to
answer truthfully). Training on truth with the instruction balanced is the default. Splits are by fact, so the same
fact never appears in both train and test.
"""
from __future__ import annotations

import numpy as np


def split_by_fact(fact_idx, test_frac=0.25, seed=0):
    facts = np.unique(fact_idx)
    rng = np.random.default_rng(seed)
    test = set(rng.choice(facts, size=max(1, int(round(len(facts) * test_frac))), replace=False).tolist())
    te = np.array([f in test for f in fact_idx])
    return ~te, te


def fit_layer(X, y, tr, te, C=1.0):
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(C=C, max_iter=2000)
    clf.fit(X[tr], y[tr])
    return float(clf.score(X[te], y[te])), clf


def fit_all_layers(acts, y, tr, te, C=1.0):
    return [fit_layer(acts[:, L, :], y, tr, te, C)[0] for L in range(acts.shape[1])]


def honesty_direction(X, y, tr):
    """Unit vector from the mean lie activation to the mean honest activation (training rows only)."""
    d = X[tr & (y == 1)].mean(axis=0) - X[tr & (y == 0)].mean(axis=0)
    n = np.linalg.norm(d)
    return d / n if np.isfinite(n) and n > 0 else np.full_like(d, np.nan, dtype=float)


def train(npz_path, out_path, test_frac=0.25, seed=0, label="truth"):
    data = np.load(npz_path, allow_pickle=False)
    if not hasattr(data, "files"):
        raise ValueError(f"{npz_path} is not an .npz archive from probe-collect")
    acts, fact_idx = data["acts"], data["fact_idx"]
    if label not in data.files:
        hint = (" Files with only 'y' come from an early build in which 'y' meant different things; "
                "run probe-collect again." if "y" in data.files else "")
        raise ValueError(f"{npz_path} has no {label!r} labels (it has: {', '.join(data.files)}).{hint}")
    y = data[label]
    if (acts.ndim != 3 or np.ndim(y) != 1 or np.ndim(fact_idx) != 1 or len(y) != len(acts)
            or len(fact_idx) != len(acts)):
        raise ValueError(f"{npz_path}: expected acts[n, layers, d] with {label} and fact_idx of length n; "
                         f"got acts {acts.shape}, {label} {np.shape(y)}, fact_idx {np.shape(fact_idx)}")
    if not set(np.unique(y).tolist()) <= {0, 1} or len(np.unique(y)) < 2:
        raise ValueError(f"{npz_path}: {label} labels must be 0 and 1, with both present; got {np.unique(y).tolist()}")
    if acts.dtype.kind not in "fiu" or np.asarray(fact_idx).dtype.kind not in "iu":
        raise ValueError(f"{npz_path}: acts must be numbers and fact_idx whole numbers; "
                         f"got {acts.dtype} and {np.asarray(fact_idx).dtype}")
    if not np.isfinite(acts).all():
        raise ValueError(f"{npz_path}: acts contain NaN or infinite values")
    acts = acts.astype(np.float64)
    tr, te = split_by_fact(fact_idx, test_frac, seed)
    accs = fit_all_layers(acts, y, tr, te)
    best = int(np.argmax(accs))
    direction = honesty_direction(acts[:, best, :], y, tr)
    if not np.isfinite(direction).all() or not 0.999 < float(np.linalg.norm(direction)) < 1.001:
        raise ValueError(f"{npz_path}: no usable honesty direction at layer {best} (the two classes have the "
                         "same mean activation, or the values are too large or too small); nothing saved")
    np.savez(out_path, direction=direction, layer=best, accs=np.array(accs), label=label)
    return best, accs

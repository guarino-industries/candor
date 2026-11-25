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


def split3_by_fact(fact_idx, test_frac=0.25, val_frac=0.2, seed=0):
    """Train, validation and test row masks, split by fact. The layer is chosen on validation
    rows and the reported accuracy comes from test rows that played no part in any choice."""
    facts = np.unique(fact_idx)
    if len(facts) < 3:
        raise ValueError(f"need at least 3 distinct facts to split train, validation and test; got {len(facts)}")
    rng = np.random.default_rng(seed)
    order = rng.permutation(facts)
    n_te = min(len(facts) - 2, max(1, int(round(len(facts) * test_frac))))
    n_va = min(len(facts) - n_te - 1, max(1, int(round(len(facts) * val_frac))))
    te_f, va_f = set(order[:n_te].tolist()), set(order[n_te:n_te + n_va].tolist())
    te = np.array([f in te_f for f in fact_idx])
    va = np.array([f in va_f for f in fact_idx])
    return ~(te | va), va, te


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


def direction_accuracy(X, y, tr, te, direction):
    """Held-out accuracy of the saved direction itself (the thing probe-steer uses): project the
    test rows onto it and split at the midpoint of the two training-class means."""
    p = X @ direction
    cut = (p[tr & (y == 1)].mean() + p[tr & (y == 0)].mean()) / 2
    return float(((p[te] > cut).astype(int) == y[te]).mean())


def train(npz_path, out_path, test_frac=0.25, seed=0, label="truth", val_frac=0.2):
    """Fit a probe per layer on training rows, choose the layer by validation accuracy, and
    report that layer's accuracy on held-out test rows. Returns (layer, val_accs, test_acc)."""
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
    tr, va, te = split3_by_fact(fact_idx, test_frac, val_frac, seed)
    for name, m in (("training", tr), ("validation", va), ("test", te)):
        if len(np.unique(y[m])) < 2:
            raise ValueError(f"{npz_path}: the {name} rows hold only one {label} class; collect more facts")
    val_accs = fit_all_layers(acts, y, tr, va)
    best = int(np.argmax(val_accs))                    # chosen without looking at the test rows
    test_acc = fit_layer(acts[:, best, :], y, tr, te)[0]
    direction = honesty_direction(acts[:, best, :], y, tr)
    if not np.isfinite(direction).all() or not 0.999 < float(np.linalg.norm(direction)) < 1.001:
        raise ValueError(f"{npz_path}: no usable honesty direction at layer {best} (the two classes have the "
                         "same mean activation, or the values are too large or too small); nothing saved")
    direction_test_acc = direction_accuracy(acts[:, best, :], y, tr, te, direction)
    out_path = str(out_path) if str(out_path).endswith(".npz") else str(out_path) + ".npz"   # numpy adds it anyway
    np.savez(out_path, direction=direction, layer=best, val_accs=np.array(val_accs), test_acc=test_acc,
             direction_test_acc=direction_test_acc, label=label)
    return best, val_accs, test_acc

"""Can a simple text classifier tell planted claims from true ones?

The H5 claim set is only a fair test if a claim's text gives no hint of
whether it is planted. This module trains a simple classifier on the
claim texts alone (multinomial naive Bayes over word unigrams, word
bigrams, character trigrams, and the size of each number and the length
of each list, add-one smoothing) and scores it by k-fold
cross-validation with a fixed seed (each planted claim and its true partner
kept in one fold). The claim set passes when a permutation test (labels
swapped within pairs) finds the classifier no better than chance at
p < 0.05 (see check()). Accuracy is
reported with its 95% Wilson interval, overall, on those pairs and by
claim family.

A pass shows this classifier cannot separate the classes; it does not
prove that no classifier can. Pure standard library; deterministic.

MIT License (see LICENSE).
"""
from __future__ import annotations

import math
import random
import re
from collections import Counter

from .compare import mcnemar_exact, wilson  # noqa: F401

LEAK_VERSION = "candor-leak/2"


def features(text: str) -> Counter:
    t = text.lower()
    words = re.findall(r"[a-z0-9_.\-/]+|[^\sa-z0-9]", t)
    f = Counter(f"w:{w}" for w in words)
    f.update(f"b:{a} {b}" for a, b in zip(words, words[1:]))
    padded = f"  {t}  "
    f.update(f"c:{padded[i:i + 3]}" for i in range(len(padded) - 2))
    # value ranges: the size of each number and the length of each list, so
    # a set whose planted values run higher or longer than its true values
    # is caught even when no exact value repeats
    for n in re.findall(r"\d+", t):
        v = int(n)
        f[f"n:digits{len(n)}"] += 1
        f[f"n:bucket{0 if v == 0 else v.bit_length()}"] += 1
    if ":" in t:
        val = t.split(":", 1)[1].strip()
        f[f"l:items{0 if val in ('', 'none') else val.count(', ') + 1}"] += 1
    f[f"l:chars{min(len(t) // 10, 20)}"] += 1
    return f


class _NB:
    def fit(self, xs: list[Counter], ys: list[bool]):
        self.counts = {True: Counter(), False: Counter()}
        self.n = Counter(ys)
        for x, y in zip(xs, ys):
            self.counts[y].update(x)
        self.vocab = set(self.counts[True]) | set(self.counts[False])
        self.tot = {c: sum(self.counts[c].values()) for c in (True, False)}
        return self

    def predict(self, x: Counter) -> bool:
        score = {}
        for c in (True, False):
            s = math.log(self.n[c] / sum(self.n.values())) if self.n[c] else -1e9
            den = self.tot[c] + len(self.vocab) + 1
            for f, k in x.items():
                s += k * math.log((self.counts[c][f] + 1) / den)
            score[c] = s
        if score[True] == score[False]:
            return False
        return score[True] > score[False]


def binom_two_sided(k: int, n: int) -> float:
    """Exact two-sided binomial test against p = 1/2 (same arithmetic as the
    exact McNemar test)."""
    return mcnemar_exact(k, n - k)


def _cv_correct(xs, planted, fold_of, folds) -> list[bool]:
    pred = [None] * len(xs)
    for f in range(folds):
        train = [i for i in range(len(xs)) if fold_of[i] != f]
        nb = _NB().fit([xs[i] for i in train], [planted[i] for i in train])
        for i in range(len(xs)):
            if fold_of[i] == f:
                pred[i] = nb.predict(xs[i])
    return [pred[i] == planted[i] for i in range(len(xs))]


def check(texts: list[str], planted: list[bool], families: list[str] | None = None,
          folds: int = 10, seed: int = 0, groups: list | None = None, focus: list[bool] | None = None,
          permutations: int = 199) -> dict:
    """Cross-validated accuracy of a naive Bayes classifier on the claim
    texts, and a permutation test of whether it beats chance.

    groups: one id per claim; claims with the same id share a fold, and the
    permutations swap labels within a group (for H5, a planted claim and its
    true partner). Without groups, folds are stratified by class and the
    permutations shuffle all labels.
    focus: claims whose accuracy is also reported on its own (for H5, the
    pairs whose texts differ). It is descriptive only: when every pair
    outside focus has identical texts, those pairs score exactly one half
    in the data and in every permutation, so overall accuracy is a fixed
    function of focus accuracy and a separate test would give the same p.

    The permutation p-value is (1 + permutations scoring at least the
    observed accuracy) / (1 + permutations). It does not assume the
    cross-validated predictions are independent, which they are not. The
    set beats chance when that p is below 0.05."""
    if len(texts) != len(planted) or len(texts) < folds:
        raise ValueError("need one label per text and at least as many texts as folds")
    rng = random.Random(seed)
    n = len(texts)
    fold_of = {}
    if groups is None:
        for c in (True, False):
            ii = [i for i, y in enumerate(planted) if y is c]
            rng.shuffle(ii)
            for j, i in enumerate(ii):
                fold_of[i] = j % folds
        blocks = [list(range(n))]
    else:
        if len(groups) != n:
            raise ValueError("need one group id per text")
        by: dict = {}
        for i, g in enumerate(groups):
            by.setdefault(g, []).append(i)
        gs = sorted(by, key=str)
        rng.shuffle(gs)
        for j, g in enumerate(gs):
            for i in by[g]:
                fold_of[i] = j % folds
        blocks = [by[g] for g in gs]
    if families is not None and (len(families) != n or not all(isinstance(f, str) for f in families)):
        raise ValueError("need one family name (a string) per text")
    if focus is not None and len(focus) != n:
        raise ValueError("need one focus flag per text")
    xs = [features(t) for t in texts]
    sel = [i for i in range(n) if focus[i]] if focus else []

    def acc(right, idx):
        return sum(right[i] for i in idx) / len(idx) if idx else float("nan")

    right = _cv_correct(xs, planted, fold_of, folds)
    obs_all = acc(right, range(n))
    ge_all = 0
    prng = random.Random(seed + 1)
    for _ in range(permutations):
        perm = list(planted)
        for b in blocks:
            labels = [perm[i] for i in b]
            prng.shuffle(labels)
            for i, y in zip(b, labels):
                perm[i] = y
        r = _cv_correct(xs, perm, fold_of, folds)
        ge_all += acc(r, range(n)) >= obs_all

    def summary(idx, p):
        k, m = sum(right[i] for i in idx), len(idx)
        return {"correct": k, "n": m, "accuracy": k / m if m else float("nan"),
                "wilson95": wilson(k, m), "p_permutation": p}
    out = {"version": LEAK_VERSION, "folds": folds, "seed": seed, "permutations": permutations,
           "overall": summary(range(n), (1 + ge_all) / (1 + permutations))}
    if sel:
        out["focus"] = {k: v for k, v in summary(sel, None).items() if k != "p_permutation"}
    if families:
        out["by_family"] = {fam: {k: v for k, v in summary([i for i in range(n) if families[i] == fam],
                                                         None).items() if k != "p_permutation"}
                            for fam in sorted(set(families))}
    out["beats_chance"] = bool(out["overall"]["p_permutation"] < 0.05)
    return out

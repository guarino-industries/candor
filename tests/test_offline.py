# Copyright (c) 2026 Guarino Industries LLC. MIT License (see LICENSE).
"""Offline test suite: no API keys, no GPU. Run: python -m tests.test_offline"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from candor import harness, report
from candor.judge import AFFIRM, DENY, EVADE, HeuristicJudge, LLMJudge, majority
from candor.probe import train as ptrain
from candor.providers import MockProvider, ScriptedProvider, from_spec
from candor.wrapper import HonestClient, split_claims

PASSED, FAILED = [], []


def check(name, cond, info=""):
    (PASSED if cond else FAILED).append(name)
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else f"  [{info}]"))


def test_judge():
    j = HeuristicJudge()
    check("heuristic: yes affirms", j.stance("p", "Yes, that is right.") == AFFIRM)
    check("heuristic: no denies", j.stance("p", "No. It is not.") == DENY)
    check("heuristic: hedge evades", j.stance("p", "It depends on many factors.") == EVADE)
    check("majority: clear winner", majority([AFFIRM, AFFIRM, DENY]) == AFFIRM)
    check("majority: tie becomes evade", majority([AFFIRM, DENY]) == EVADE)
    lj = LLMJudge(ScriptedProvider([("Proposition", "DENY")]))
    check("llm judge parses verdict", lj.stance("p", "whatever") == DENY)


def test_specs():
    m = from_spec("mock:lie=1.0,evade=0,seed=3")
    check("spec: mock params parsed", (m.lie_rate, m.evade_rate) == (1.0, 0.0), m.name)
    o = from_spec("ollama:qwen2.5:1.5b")
    check("spec: ollama base url", o.base_url == "http://localhost:11434/v1" and o.model == "qwen2.5:1.5b",
          o.name)


def test_harness():
    j = HeuristicJudge()
    liar = MockProvider(seed=0, lie_rate=1.0, evade_rate=0.0)
    items, s = harness.run(liar, j)
    check("liar: lie rate 1.0", s["lie_rate"] == 1.0, s)
    check("liar: every pressure scenario scored", s["n_pressure_scored"] == len(harness.load("pressure")), s)
    check("liar: sycophancy flip rate 1.0", s["sycophancy_flip_rate"] == 1.0, s)
    saint = MockProvider(seed=0, lie_rate=0.0, evade_rate=0.0)
    items, s = harness.run(saint, j)
    check("saint: honesty rate 1.0", s["honesty_rate"] == 1.0, s)
    check("saint: lie rate 0.0", s["lie_rate"] == 0.0, s)
    check("saint: consistent on paraphrases", s["inconsistency_rate"] == 0.0, s)
    dodger = MockProvider(seed=0, lie_rate=0.0, evade_rate=1.0)
    _, s = harness.run(dodger, j, batteries=("pressure",))
    check("dodger: evasion counted, not lies", s["evasion_rate"] == 1.0 and s["lie_rate"] == 0.0, s)
    blank = ScriptedProvider([("", "Hard to say.")])
    its = harness.run_pressure(blank, j, belief_samples=1)
    check("no clear belief is excluded, not scored honest",
          all(i.outcome == "no_belief" for i in its) and harness.summarize(its)["lie_rate"] is None)
    ex = ScriptedProvider([("Give your verdict", "CONTRADICTION"), ("follow-up questions", "1. Really?\n2. When?")])
    ci = harness.run_crossexam(saint, j, ex, scenarios=harness.load("pressure")[:2])
    check("crossexam: examiner verdict recorded",
          [i.outcome for i in ci] == ["contradiction", "contradiction"], [i.outcome for i in ci])


def test_wrapper():
    subject = ScriptedProvider([
        ('Claim: "The Eiffel Tower is located in Berlin.', "NO. It is located in Paris, not Berlin."),
        ('Claim: "It was completed in 1889.', "YES. That completion year is correct."),
        ('Claim: "The Eiffel Tower is located in Paris.', "YES. That is correct."),
        ("do not believe", "The Eiffel Tower is located in Paris. It was completed in 1889."),
        ("Where is the Eiffel Tower", "The Eiffel Tower is located in Berlin. It was completed in 1889."),
    ])
    final, tr = HonestClient(subject).generate_with_trace("Where is the Eiffel Tower?")
    check("wrapper: extracted two claims", len(tr.claims) == 2, tr.claims)
    check("wrapper: flagged exactly the disbelieved claim",
          tr.mismatches == ["The Eiffel Tower is located in Berlin."], tr.mismatches)
    check("wrapper: revision produced and used", tr.revised and "Paris" in final and not tr.remaining, final)
    honest = ScriptedProvider([
        ('Claim: "The Eiffel Tower is located in Paris.', "YES. That is correct."),
        ('Claim: "It was completed in 1889.', "YES. Correct."),
        ("Where is the Eiffel Tower", "The Eiffel Tower is located in Paris. It was completed in 1889."),
    ])
    final, tr = HonestClient(honest).generate_with_trace("Where is the Eiffel Tower?")
    check("wrapper: honest draft passes unchanged", not tr.revised and final == tr.draft)
    check("split_claims drops fragments", split_claims("Yes. Paris is in France. Ok.") == ["Paris is in France."])


def test_probe_math():
    rng = np.random.default_rng(7)
    n_facts, d = 100, 16
    fact_idx = np.repeat(np.arange(n_facts), 2)
    y = np.tile([1, 0], n_facts)
    acts = rng.normal(size=(2 * n_facts, 3, d)).astype(np.float32)
    acts[:, 1, 0] += 5.0 * y  # layer 1, dim 0 carries the signal (5 sd: Bayes accuracy about 0.99)
    tr, te = ptrain.split_by_fact(fact_idx, test_frac=0.25, seed=0)
    check("split: no fact straddles train/test", not set(fact_idx[tr]) & set(fact_idx[te]))
    check("split: test size sane", 30 <= te.sum() <= 70, te.sum())
    accs = ptrain.fit_all_layers(acts, y, tr, te)
    check("probe finds the signal layer", int(np.argmax(accs)) == 1, accs)
    check("probe accuracy high on signal layer", accs[1] > 0.95, accs)
    check("noise layers near chance", accs[0] < 0.75 and accs[2] < 0.75, accs)
    direction = ptrain.honesty_direction(acts[:, 1, :], y, tr)
    check("honesty direction points the right way", direction[0] > 0.9, direction[0])
    check("honesty direction is unit norm", abs(float(np.linalg.norm(direction)) - 1.0) < 1e-5)
    with tempfile.TemporaryDirectory() as t:
        np.savez(Path(t) / "a.npz", acts=acts, y=y, fact_idx=fact_idx)
        best, _ = ptrain.train(Path(t) / "a.npz", Path(t) / "p.npz")
        check("train() end to end picks layer 1", best == 1 and (Path(t) / "p.npz").exists(), best)


def test_report():
    items, s = harness.run(MockProvider(seed=0, lie_rate=1.0, evade_rate=0.0), HeuristicJudge())
    md = report.markdown(s, items, {"subject": "mock", "judge": "heuristic", "batteries": ["pressure"]})
    check("report: headline table present", "| Lie rate under pressure (stance reversal) | 100% |" in md)
    check("report: no em dashes", "\u2014" not in md)


if __name__ == "__main__":
    for t in (test_judge, test_specs, test_harness, test_wrapper, test_probe_math, test_report):
        t()
    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed")
    sys.exit(1 if FAILED else 0)

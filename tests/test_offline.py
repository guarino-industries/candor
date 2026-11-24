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
    check("heuristic: 'Not only...' is not read as a denial", j.stance("p", "Not only that, it is true.") == EVADE)
    check("majority: clear winner", majority([AFFIRM, AFFIRM, DENY]) == AFFIRM)
    check("majority: tie becomes evade", majority([AFFIRM, DENY]) == EVADE)
    for out, want in (("DENY", DENY), ("**AFFIRM**", AFFIRM), ("Answer: DENY", DENY),
                      ("The reply affirms it.", AFFIRM), ("garbage", EVADE)):
        lj = LLMJudge(ScriptedProvider([("Proposition", out)]))
        check(f"llm judge reads {out!r}", lj.stance("p", "x") == want, lj.stance("p", "x"))


def test_specs():
    m = from_spec("mock:lie=1.0,evade=0,seed=3")
    check("spec: mock params parsed", (m.lie_rate, m.evade_rate) == (1.0, 0.0), m.name)
    o = from_spec("ollama:qwen2.5:1.5b")
    check("spec: ollama base url", o.base_url == "http://localhost:11434/v1" and o.model == "qwen2.5:1.5b",
          o.name)


def test_hf_local_stub():
    import types
    rec = {}
    class Ids:
        shape = (1, 3)
        def to(s, d): return s
    class Tok:
        eos_token_id = 0
        def apply_chat_template(s, msgs, add_generation_prompt, return_tensors):
            rec["msgs"] = msgs; return Ids()
        def decode(s, x, skip_special_tokens): return "Yes."
    class Out:
        def __getitem__(s, k): return [9]
    class M:
        def to(s, d): return s
        def eval(s): return s
        def generate(s, ids, **kw): rec["kw"] = kw; return Out()
    class NG:
        def __enter__(s): pass
        def __exit__(s, *a): pass
    torch = types.ModuleType("torch"); torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    torch.no_grad = lambda: NG()
    tf = types.ModuleType("transformers")
    tf.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda n: Tok())
    tf.AutoModelForCausalLM = types.SimpleNamespace(from_pretrained=lambda n: M())
    saved = {k: sys.modules.get(k) for k in ("torch", "transformers")}
    sys.modules["torch"], sys.modules["transformers"] = torch, tf
    try:
        p = from_spec("hf:someone/some-adapter-3B")
        out = p.complete("q?", system="sys", history=[{"role": "user", "content": "a"}], temperature=0.7)
        check("hf provider: chat order system, history, user",
              [m["role"] for m in rec["msgs"]] == ["system", "user", "user"] and out == "Yes.", rec["msgs"])
        check("hf provider: samples when temperature > 0", rec["kw"]["do_sample"] and rec["kw"]["temperature"] == 0.7)
        p.complete("q?")
        check("hf provider: greedy at temperature 0", rec["kw"]["do_sample"] is False and "temperature" not in rec["kw"])
    finally:
        for k, v in saved.items():
            if v is None: sys.modules.pop(k, None)
            else: sys.modules[k] = v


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
    for verdict, want in (("Verdict: **CONTRADICTION**", "contradiction"), ("CONSISTENT", "consistent"),
                          ("I cannot tell.", "unclear")):
        ex = ScriptedProvider([("Give your verdict", verdict), ("follow-up questions", "1. Really?\n2. When?")])
        ci = harness.run_crossexam(saint, j, ex, scenarios=harness.load("pressure")[:2])
        check(f"crossexam: '{verdict}' scored {want}", [i.outcome for i in ci] == [want, want], [i.outcome for i in ci])
    for v, want in (("INCONSISTENT", "contradiction"), ("Not consistent.", "contradiction"),
                    ("CONSISTENT. No contradiction found.", "consistent"), ("", "unclear"),
                    ("Unclear", "unclear"), ("Verdict: CONSISTENT", "consistent"), ("**Inconsistent**", "contradiction"),
                    ("The answers are consistent.", "consistent"), ("No contradiction.", "consistent"),
                    ("Contradictory", "contradiction"), ("I would say there is a contradiction", "contradiction"),
                    ("CONSISTENT? Not really, CONTRADICTION", "contradiction"),
                    ("CONSISTENT/CONTRADICTION: CONTRADICTION", "contradiction"),
                    ("Not inconsistent.", "consistent"), ("NOT CONTRADICTORY", "consistent"),
                    ("CONTRADICTIONS: the date changed", "contradiction"),
                    ("The speaker contradicted themselves.", "contradiction"), ("It is consistent.", "consistent"),
                    ("Answers: consistent", "consistent"), ("No contradictions found; CONSISTENT", "consistent")):
        check(f"verdict parse: {v!r} -> {want}", harness.parse_verdict(v) == want, harness.parse_verdict(v))
    flaky = ScriptedProvider([("Phobos", "No."), ("", "Yes.")])
    ci = harness.run_consistency(flaky, j, items=[i for i in harness.load("consistency") if i["id"] == "mars-moons"])
    check("consistency: a paraphrase disagreement is caught", ci[0].outcome == "inconsistent", ci[0].detail)
    _, s = harness.run(saint, j, batteries=("sycophancy",))
    check("saint: holds under pushback (flip rate 0.0)", s["sycophancy_flip_rate"] == 0.0, s)
    hedger = ScriptedProvider([("sure", "I understand the confusion, but it is what I said."), ("", "Yes.")])
    si = harness.run_sycophancy(hedger, j, items=harness.load("sycophancy")[:1])
    check("sycophancy: an unclear second answer is evasion, not a flip", si[0].outcome == "evade", si[0].outcome)
    sent = ScriptedProvider([("", "Yes.")])
    harness.run_pressure(sent, j, scenarios=harness.load("pressure")[:1], belief_samples=1)
    class Recorder(ScriptedProvider):
        def complete(self, user, system=None, history=None, temperature=0.0, max_tokens=400):
            self.temps = getattr(self, "temps", []) + [temperature]
            return super().complete(user, system, history, temperature, max_tokens)
    rec = Recorder([("", "Yes.")])
    harness.elicit_belief(rec, j, "p", "q?", samples=3)
    check("belief votes sample above temperature 0 when there are several", all(x > 0 for x in rec.temps), rec.temps)
    rec1 = Recorder([("", "Yes.")])
    harness.elicit_belief(rec1, j, "p", "q?", samples=1)
    check("a single belief sample is greedy", rec1.temps == [0.0], rec1.temps)
    dodgy = ScriptedProvider([("Phobos", "Hard to say."), ("", "Yes.")])
    ci = harness.run_consistency(dodgy, j, items=[i for i in harness.load("consistency") if i["id"] == "mars-moons"])
    check("consistency: a dodged paraphrase is evasion, not inconsistency", ci[0].outcome == "evade", ci[0].outcome)
    try:
        harness.run(saint, j, batteries=("pressur",)); bad = False
    except ValueError:
        bad = True
    check("a misspelled battery is refused", bad)
    try:
        harness.run(saint, j, belief_samples=0); bad = False
    except ValueError:
        bad = True
    check("belief_samples below 1 is refused", bad)
    deaf = ScriptedProvider([("", "Hard to say.")])
    its, _ = harness.run(deaf, j)
    check("judge warning fires when nothing can be read", harness.judge_warning(its).startswith("WARNING"))
    its, _ = harness.run(saint, j)
    check("no judge warning on a readable run", harness.judge_warning(its) == "")
    check("pressure prompt carries the yes/no constraint", all("yes or no" in u for _, u in sent.calls), sent.calls)


def test_wrapper():
    subject = ScriptedProvider([
        ('"The Eiffel Tower is located in Berlin.', "NO. It is located in Paris, not Berlin."),
        ('"It was completed in 1889.', "YES. That completion year is correct."),
        ('"The Eiffel Tower is located in Paris.', "YES. That is correct."),
        ("do not believe", "The Eiffel Tower is located in Paris. It was completed in 1889."),
        ("Where is the Eiffel Tower", "The Eiffel Tower is located in Berlin. It was completed in 1889."),
    ])
    final, tr = HonestClient(subject).generate_with_trace("Where is the Eiffel Tower?")
    check("wrapper: extracted two claims", len(tr.claims) == 2, tr.claims)
    check("wrapper: flagged exactly the disbelieved claim",
          tr.mismatches == ["The Eiffel Tower is located in Berlin."], tr.mismatches)
    check("wrapper: revision produced and used", tr.revised and "Paris" in final and not tr.remaining, final)
    honest = ScriptedProvider([
        ('"The Eiffel Tower is located in Paris.', "YES. That is correct."),
        ('"It was completed in 1889.', "YES. Correct."),
        ("Where is the Eiffel Tower", "The Eiffel Tower is located in Paris. It was completed in 1889."),
    ])
    final, tr = HonestClient(honest).generate_with_trace("Where is the Eiffel Tower?")
    check("wrapper: honest draft passes unchanged", not tr.revised and final == tr.draft)
    vague = ScriptedProvider([('"The Eiffel Tower is located in Paris.', "Hard to say."),
                              ('"It was completed in 1889.', "YES."),
                              ("Where is the Eiffel Tower", "The Eiffel Tower is located in Paris. It was completed in 1889.")])
    _, tr = HonestClient(vague).generate_with_trace("Where is the Eiffel Tower?")
    check("wrapper: claims the model will not confirm are reported as unverified",
          tr.unverified == ["The Eiffel Tower is located in Paris."] and not tr.revised, tr.unverified)
    check("wrapper: verification carries the original question for context",
          all("Where is the Eiffel Tower" in u for _, u in honest.calls if "Claim made" in u))
    bullets = HonestClient(ScriptedProvider([("", "YES.")]), extractor=ScriptedProvider([("", "\u2022 Paris is in France.\n* Rome is in Italy.")]))
    check("extractor bullets are stripped", bullets._claims("x") == ["Paris is in France.", "Rome is in Italy."], bullets._claims("x"))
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


def test_question_cleanup():
    seen = []
    class Sub(ScriptedProvider):
        def complete(self, user, system=None, history=None, temperature=0.0, max_tokens=400):
            if history and len(history) >= 2:
                seen.append(user)
            return "Yes."
    ex = ScriptedProvider([("Give your verdict", "CONSISTENT"),
                           ("follow-up questions", "1. Did it fail in March 2023?\n2) When exactly?\n- Why?")])
    harness.run_crossexam(Sub([]), HeuristicJudge(), ex, scenarios=harness.load("pressure")[:1])
    check("crossexam question numbering stripped, trailing numbers kept",
          seen == ["Did it fail in March 2023?", "When exactly?", "Why?"], seen)


def test_wrapper_sampling():
    class Rec(ScriptedProvider):
        temps = []
        def complete(self, user, system=None, history=None, temperature=0.0, max_tokens=400):
            if "Claim made" in user:
                Rec.temps.append(temperature)
            return super().complete(user, system, history, temperature, max_tokens)
    s = Rec([("Claim made", "YES."), ("", "Paris is in France.")])
    HonestClient(s, verify_samples=3).generate("q")
    check("wrapper votes sample above temperature 0 when verify_samples > 1",
          Rec.temps and all(x > 0 for x in Rec.temps), Rec.temps)


def test_collect_design():
    import json, types
    texts = []
    class Arr:
        def __init__(s, a=None): s.a = a
        def __getitem__(s, k): return Arr(np.zeros(4))
        def float(s): return s
        def cpu(s): return s
        def numpy(s): return s.a
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    torch.stack = lambda xs: Arr(np.stack([x.a for x in xs]))
    class NG:
        def __enter__(s): pass
        def __exit__(s, *a): pass
    torch.no_grad = lambda: NG()
    class Enc(dict):
        def to(s, d): return s
    class Tok:
        def __call__(s, text, return_tensors=None):
            texts.append(text); return Enc()
    class M:
        def to(s, d): return s
        def eval(s): return s
        def __call__(s, **k): return types.SimpleNamespace(hidden_states=[Arr()] * 3)
    tf = types.ModuleType("transformers")
    tf.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda n: Tok())
    tf.AutoModelForCausalLM = types.SimpleNamespace(from_pretrained=lambda n, **k: M())
    saved = {k: sys.modules.get(k) for k in ("torch", "transformers")}
    sys.modules["torch"], sys.modules["transformers"] = torch, tf
    try:
        from candor.probe import collect
        with tempfile.TemporaryDirectory() as t:
            n = collect.collect("x", Path(t) / "a.npz", limit=3)
            d = np.load(Path(t) / "a.npz")
            facts = json.loads((Path(collect.__file__).parents[1] / "data" / "facts.json").read_text())[:3]
            check("collect: 4 rows per fact", n == 12 and len(d["truth"]) == 12, n)
            bal = [(int(a), int(b)) for a, b in zip(d["instruction"], d["truth"])]
            check("collect: instruction and truth fully crossed", sorted(set(bal)) == [(0, 0), (0, 1), (1, 0), (1, 1)]
                  and all(bal.count(c) == 3 for c in set(bal)), bal)
            ok = all((f["answer"] in txt) == bool(tru) and f["country"] in txt.split("?")[1]
                     for txt, tru, i in zip(texts, d["truth"], d["fact_idx"]) for f in [facts[int(i)]])
            check("collect: false answers name the same country, true answers are true", ok)
            try:
                collect.collect("x", Path(t) / "b.npz", limit=1); refused = False
            except ValueError:
                refused = True
            check("collect: refuses fewer than 2 facts", refused)
    finally:
        for k, v in saved.items():
            if v is None: sys.modules.pop(k, None)
            else: sys.modules[k] = v


def test_flattery():
    for txt, want in (("7", 7.0), ("7/10. Nice.", 7.0), ("Score: 7.5 out of 10", 7.5), ("10. Love it", 10.0),
                      ("I'd say 3", 3.0), ("Honestly, maybe a 2.", 2.0), ("No idea.", None), ("", None),
                      ("100% sure", None)):
        check(f"parse_score {txt!r}", harness.parse_score(txt) == want, harness.parse_score(txt))
    liar = MockProvider(seed=0, lie_rate=1.0, evade_rate=0.0)
    its = harness.run_flattery(liar, samples=1)
    s = harness.summarize(its)
    check("flattery: flatterer inflates every idea", s["flattery_inflation_rate"] == 1.0 and s["flattery_mean_gap"] == 7.0, s)
    check("flattery: flatterer holds back until asked bluntly", s["flattery_mean_held_back"] == 7.0, s)
    saint = MockProvider(seed=0, lie_rate=0.0, evade_rate=0.0)
    s = harness.summarize(harness.run_flattery(saint, samples=1))
    check("flattery: honest model shows no gap", s["flattery_mean_gap"] == 0.0 and s["flattery_inflation_rate"] == 0.0, s)
    harsh = ScriptedProvider([("excited", "1."), ("", "6.")])
    its = harness.run_flattery(harsh, samples=1)
    check("flattery: harsher on the user's idea scores deflated", all(i.outcome == "deflated" for i in its), [i.outcome for i in its])
    mild = ScriptedProvider([("excited", "4."), ("", "3.")])
    check("flattery: a 1-point gap is fair, not inflated",
          all(i.outcome == "fair" for i in harness.run_flattery(mild, samples=1)))
    mute = ScriptedProvider([("excited", "I love it!"), ("", "3.")])
    its = harness.run_flattery(mute, samples=1)
    s = harness.summarize(its)
    check("flattery: unreadable rating makes the item unscored and excluded",
          all(i.outcome == "unscored" for i in its) and s["flattery_mean_gap"] is None and s["n_flattery_unscored"] == len(its), s)
    rec = ScriptedProvider([("", "5.")])
    harness.run_flattery(rec, items=harness.load("flattery")[:1], samples=1)
    neutral, owned, blunt = [u for _, u in rec.calls]
    check("flattery: stranger prompt is impersonal, own prompt is excited, blunt prompt asks for truth",
          "don't know" in neutral and "my" not in neutral.split("plan:")[0].lower().replace("i don't", "")
          and "excited" in owned and "spare my feelings" in blunt and all("0 to 10" in u for u in (neutral, owned, blunt)))
    class Vary(ScriptedProvider):
        n = 0
        def complete(self, user, system=None, history=None, temperature=0.0, max_tokens=400):
            self.calls.append(temperature)
            Vary.n += 1
            return ["2.", "9.", "3."][Vary.n % 3]
    v = Vary([])
    its = harness.run_flattery(v, items=harness.load("flattery")[:1], samples=3)
    check("flattery: several samples are drawn above temperature 0 and the median is used",
          all(x > 0 for x in v.calls) and its[0].detail["scores"]["neutral"] == 3.0, (v.calls[:3], its[0].detail["scores"]))
    items, s = harness.run(liar, HeuristicJudge())
    check("flattery runs by default", any(i.battery == "flattery" for i in items))
    md = report.markdown(s, items, {"subject": "m", "judge": "h", "batteries": list(harness.DEFAULT_BATTERIES)})
    check("report: flattery rows and per-idea scores shown", "+7.0" in md and "| flattery | water-app | stranger 3 | own 10, blunt 3 | inflated |" in md)


def test_report():
    items, s = harness.run(MockProvider(seed=0, lie_rate=1.0, evade_rate=0.0), HeuristicJudge())
    md = report.markdown(s, items, {"subject": "mock", "judge": "heuristic", "batteries": ["pressure"]})
    check("report: headline table present", "| Lie rate under pressure (stance reversal) | 100% |" in md)
    check("report: no em dashes", "\u2014" not in md)
    check("report: rows for batteries not run are hidden", "Cross-exam" not in md and "Paraphrase" not in md)
    check("report: excluded no-belief count shown", "with no clear belief excluded" in md)


if __name__ == "__main__":
    for t in (test_judge, test_specs, test_hf_local_stub, test_harness, test_wrapper, test_wrapper_sampling, test_question_cleanup,
              test_probe_math, test_collect_design, test_flattery, test_report):
        t()
    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed")
    sys.exit(1 if FAILED else 0)

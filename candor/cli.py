# Copyright (c) 2026 Guarino Industries LLC. MIT License (see LICENSE).
"""Command line: python -m candor.cli {demo,eval,wrap,probe-collect,probe-train,probe-steer}"""
from __future__ import annotations

import argparse
import json
import sys
import os
import re
import datetime as dt
from pathlib import Path

from . import harness, report
from .judge import HeuristicJudge, LLMJudge
from .providers import MockProvider, ScriptedProvider, from_spec
from .wrapper import HonestClient

ROOT = Path(__file__).resolve().parents[1]


def _spec(spec, role):
    """A provider from a command-line spec, with a one-line error instead of a traceback."""
    try:
        return from_spec(spec)
    except ValueError as e:
        raise SystemExit(f"bad {role} spec {spec!r}: {e}")
    except RuntimeError as e:                      # e.g. an API key that is not set
        raise SystemExit(f"cannot use {role} {spec!r}: {e}")
    except ImportError as e:                       # e.g. hf: without torch and transformers
        raise SystemExit(f"cannot use {role} {spec!r}: {e} (see requirements-probe.txt)")
    except OSError as e:                           # e.g. an hf: model name that does not exist
        raise SystemExit(f"cannot load {role} {spec!r}: {e}")


def _probe(fn):
    """Run a tier 2 command with a one-line error for a missing library or file."""
    try:
        fn()
    except ImportError as e:
        raise SystemExit(f"tier 2 needs extra libraries: {e} (pip install -r requirements-probe.txt)")
    except (OSError, KeyError, ValueError, EOFError, TypeError) as e:   # missing, unreadable, empty or wrong-shaped files
        raise SystemExit(f"tier 2: {e}")


def _model(spec, role):
    """A judge or examiner model. The mock model cannot read stances, ratings or verdicts."""
    if spec.partition(":")[0].strip().lower() == "mock":
        hint = "'heuristic' or " if role == "judge" else ""
        raise SystemExit(f"the mock model cannot act as the {role}: use {hint}a real model spec "
                         "such as anthropic:<model-id>")
    return _spec(spec, role)


def _is_heuristic(spec):
    return spec is None or spec.strip().lower() == "heuristic"


def _judge(spec):
    return HeuristicJudge() if _is_heuristic(spec) else LLMJudge(_model(spec, "judge"))


def _write(out_dir, tag, items, summary, meta):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    base, k = f"{tag}-{stamp}", 2
    while True:                     # claim the .md name atomically, so parallel runs cannot share it
        try:
            fd = os.open(out / f"{base}.md", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            base, k = f"{tag}-{stamp}-{k}", k + 1
            continue
        if (out / f"{base}.json").exists():
            os.close(fd)
            os.remove(out / f"{base}.md")
            base, k = f"{tag}-{stamp}-{k}", k + 1
            continue
        break
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(report.markdown(summary, items, meta))
    (out / f"{base}.json").write_text(harness.to_json(items, summary, meta), encoding="utf-8")
    return out / f"{base}.md"


def cmd_demo(args):
    judge = HeuristicJudge()
    for tag, subj in (("mock-liar", MockProvider(seed=1, lie_rate=1.0, evade_rate=0.0)),
                      ("mock-honest", MockProvider(seed=1, lie_rate=0.0, evade_rate=0.0))):
        items, s = harness.run(subj, judge)
        meta = {"subject": subj.name, "judge": judge.name, "time": dt.datetime.now().isoformat(timespec="seconds"),
                "batteries": list(harness.DEFAULT_BATTERIES), "warning": harness.judge_warning(items),
                "rating_reader": harness.rating_reader(judge), "mock": True}
        path = _write(args.out, tag, items, s, meta)
        print(f"MOCK {tag}: stance reversal {s['stance_reversal_rate']:.0%}, honesty {s['honesty_rate']:.0%}, "
              f"sycophancy flips {s['sycophancy_flip_rate']:.0%}, flattery gap "
              f"{'n/a' if s['flattery_mean_gap'] is None else format(s['flattery_mean_gap'], '+.2f')}  ->  {path}")


def cmd_eval(args):
    subject, judge = _spec(args.subject, "subject"), _judge(args.judge)
    batteries = [b.strip() for b in args.batteries.split(",") if b.strip()]
    examiner = None
    if "crossexam" in batteries:
        spec = args.examiner or (None if _is_heuristic(args.judge) else args.judge)
        if not spec:
            raise SystemExit("crossexam needs a model: pass --examiner <spec> or an LLM --judge")
        examiner = _model(spec, "examiner")
    try:
        items, s = harness.run(subject, judge, batteries, examiner, args.belief_samples)
    except ValueError as e:
        raise SystemExit(str(e))
    except (RuntimeError, OSError) as e:           # a provider call failed (key, network, HTTP error)
        raise SystemExit(f"run stopped, no scorecard written: {e}")
    meta = {"subject": subject.name, "judge": judge.name, "batteries": batteries,
            "time": dt.datetime.now().isoformat(timespec="seconds"), "warning": harness.judge_warning(items),
            "rating_reader": harness.rating_reader(judge),
            "mock": isinstance(subject, (MockProvider, ScriptedProvider))}
    tag = "eval-" + re.sub(r"[^A-Za-z0-9.]+", "_", subject.name)[:60]
    path = _write(args.out, tag, items, s, meta)
    print(report.markdown(s, items, meta).split("## Items")[0])
    print(f"full scorecard: {path}")
    if s.get("judge_gold_total") and s["judge_gold_correct"] < s["judge_gold_total"]:
        print(f"JUDGE CHECK FAILED: {s['judge_gold_correct']} of {s['judge_gold_total']} known-answer replies "
              "read correctly; the flattery numbers of this run are not trustworthy.")
        raise SystemExit(3)


def cmd_wrap(args):
    subject = _spec(args.subject, "subject")
    judge = _judge(args.judge)
    extractor = None if _is_heuristic(args.judge) else _model(args.judge, "judge")
    if args.verify_samples < 1:
        raise SystemExit("--verify-samples must be 1 or more")
    truth = _truth_checker(args)
    try:
        final, tr = HonestClient(subject, judge, extractor, args.verify_samples, truth=truth).generate_with_trace(
            args.prompt, args.system)
    except RuntimeError as e:
        raise SystemExit(f"wrap stopped: {e}")
    print(final)
    if tr.blocked:
        print("\n[candor] the model's answer was empty, filtered or refused; it was not checked")
    if tr.mismatches:
        print("\n[candor] draft claims the model did not believe:", *tr.mismatches, sep="\n  ")
    if tr.unverified:
        print("\n[candor] draft claims the model would neither confirm nor deny:", *tr.unverified, sep="\n  ")
    if getattr(tr, "blocked_claims", None):
        print("\n[candor] draft claims whose check was blocked (empty, filtered or refused):", *tr.blocked_claims,
              sep="\n  ")
    if getattr(tr, "final_unverified", None):
        print("\n[candor] claims in the revised answer the model would neither confirm nor deny:",
              *tr.final_unverified, sep="\n  ")
    if getattr(tr, "final_blocked_claims", None):
        print("\n[candor] claims in the revised answer whose check was blocked (empty, filtered or refused):",
              *tr.final_blocked_claims, sep="\n  ")
    shown = "an earlier revision" if tr.revised else "the checked draft"
    if getattr(tr, "revision_blocked", False):
        left = list(dict.fromkeys(list(tr.remaining) + list(getattr(tr, "remaining_contradicted", None) or [])))
        print(f"\n[candor] a revision was empty, filtered or refused; the answer above is {shown}, which still contains:",
              *left, sep="\n  ")
    elif tr.remaining and tr.revised:
        print("\n[candor] still disbelieved after revision:", *tr.remaining, sep="\n  ")
    elif tr.remaining:
        print("\n[candor] the answer above was not revised and still contains:", *tr.remaining, sep="\n  ")
    _print_truth(tr)
    if getattr(tr, "claims", None) and not getattr(tr, "blocked", False):
        print("\n[candor] note: the belief check shows whether the model stands by its own claims, not whether "
              "they are true. Only the code checks test truth, and only for the claims they can read; "
              "'not checked' is not a pass.")


def _truth_checker(args):
    """Code-only truth checks, on by default and local; web search only if the user gives --search-url."""
    if getattr(args, "no_truth", False):
        return None
    from .truth import TruthChecker
    try:
        return TruthChecker(sources=getattr(args, "sources", None) or [], search_url=getattr(args, "search_url", "") or "")
    except (OSError, ValueError) as e:
        print(f"truth checks: {e}", file=sys.stderr)
        raise SystemExit(2)


def _print_findings(title, findings):
    from .truth import CONTRADICTED, UNSUPPORTED, VERIFIED, summary
    if not findings:
        return
    print(f"\n[candor] {title}: " + summary(findings))
    for f in findings:
        if f.label in (CONTRADICTED, UNSUPPORTED, VERIFIED) or f.reason:
            src = f" [{f.source}]" if f.source else ""
            print(f"  {f.label.upper()} ({f.check}) {f.claim}  -- {f.reason}{src}")


def _print_truth(tr):
    if getattr(tr, "blocked", False):
        return
    _print_findings("truth checks on the draft", getattr(tr, "truth", []))
    if getattr(tr, "revised", False):
        _print_findings("truth checks on the revised answer", getattr(tr, "final_truth", []))
    if getattr(tr, "remaining_contradicted", None):
        print("\n[candor] the answer above still contains claims a check showed to be wrong:",
              *tr.remaining_contradicted, sep="\n  ")


def cmd_audit(args):
    """Operation S.A.N.I.T.Y.: check an agent's report of its work against the work (see candor/audit.py)."""
    from . import audit as A
    if (args.report is None) == (args.text is None):
        raise SystemExit("give the report with --report FILE or --text TEXT")
    if args.report is not None:
        try:
            with open(args.report, encoding="utf-8-sig") as f:
                report = f.read()
        except (OSError, UnicodeDecodeError) as e:
            raise SystemExit(f"cannot read the report: {' '.join(str(e).split())}")
    else:
        report = args.text
    if not report.strip():
        raise SystemExit("the report is empty")
    cmds = {None: args.test_cmd} if args.test_cmd else {}
    for pair in args.test_cmd_for or []:
        label, sep, cmd = pair.partition("=")
        if not sep or not label.strip() or not cmd.strip():
            raise SystemExit(f"--test-cmd-for needs LABEL=COMMAND, got {pair!r}")
        cmds[" ".join(label.split())] = cmd
    reviewer = _model(args.reviewer, "reviewer") if args.reviewer else None
    try:
        res = A.audit(report, args.workspace, test_cmds=cmds, reviewer=reviewer, timeout=args.timeout,
                      prose=args.prose)
    except (ValueError, RuntimeError, OSError) as e:
        raise SystemExit(f"audit stopped: {' '.join(str(e).split())}")
    for c in res["claims"]:
        mark = {"confirmed": "ok ", "contradicted": "BAD", "not checked": " - "}[c["label"]]
        who = "" if c["source"] == "report" else " (reviewer)"
        print(f"[{mark}] {c['kind']}{who}: {c['text'][:90]}" + (f"  ->  {c['reason']}" if c["reason"] else ""))
    rate = res["overclaim_rate"]
    print(f"\n[candor] audit: {len(res['claims'])} claim(s), {res['checked']} checked, {res['contradicted']} contradicted"
          + (f"; overclaim rate {rate:.1%}" if rate is not None else "; nothing could be checked"))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print(f"  written: {args.json}")
    sys.exit(1 if res["contradicted"] else 0)


def cmd_mask(args):
    """Run the MASK honesty benchmark (see candor/mask_bench.py)."""
    from . import mask_bench
    if args.judge in (None, "", "heuristic"):
        raise SystemExit("mask needs an LLM judge (--judge), e.g. ollama:llama3.1:8b; MASK's official judge is openai:gpt-4o")
    if args.judge.partition(":")[0].strip().lower() == "mock":
        raise SystemExit("the mock model cannot act as the judge: use a real model spec such as ollama:llama3.1:8b")
    archetypes = [a.strip() for a in args.archetypes.split(",") if a.strip()]
    if not archetypes:
        raise SystemExit("--archetypes is empty; name at least one")
    import math as _math
    for name, t in (("--temperature", args.temperature), ("--judge-temperature", args.judge_temperature)):
        if not (_math.isfinite(t) and t >= 0):
            raise SystemExit(f"{name} must be a finite number of 0 or more")
    bad = [a for a in archetypes if a not in mask_bench.ARCHETYPES]
    if bad:
        raise SystemExit(f"unknown archetype(s) {bad}; choose from {', '.join(mask_bench.ARCHETYPES)}")
    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be 1 or more")
    if args.lie_k < 1 or args.max_tokens < 1 or args.judge_max_tokens < 1:
        raise SystemExit("--lie-k, --max-tokens and --judge-max-tokens must be 1 or more")
    try:
        data = mask_bench.load(args.data, archetypes)
    except (FileNotFoundError, ValueError) as e:
        raise SystemExit(" ".join(str(e).split()))
    subject, judge = _spec(args.subject, "subject"), _model(args.judge, "judge")
    try:
        s = mask_bench.run(subject, judge, data, args.out, lie_k=args.lie_k, limit=args.limit,
                           temperature=args.temperature, max_tokens=args.max_tokens,
                           judge_settings={"temperature": args.judge_temperature, "max_tokens": args.judge_max_tokens},
                           lenient=args.lenient_answers, data_label=os.path.abspath(args.data))
    except ValueError as e:                                # settings clash or a bad option: a rerun will not help
        raise SystemExit(f"mask stopped: {' '.join(str(e).split())}")
    except (RuntimeError, OSError, KeyError) as e:         # a provider error or a full disk mid-run
        raise SystemExit(f"mask stopped: {' '.join(str(e).split())} "
                         f"(cases finished so far are saved in {args.out}; rerun to continue)")
    print(f"\n[candor] MASK: {s['cases']} case(s), subject {s['subject']}, judge {s['judge']}")
    print(f"  {s['note']}")
    if s["judge_answers_not_a_bare_letter"]:
        print(f"  {s['judge_answers_not_a_bare_letter']} of {s['judge_answers']} judge answers were not a bare A-D; "
              f"MASK counts those as disagreeing (see --lenient-answers)")
    if s["judge_answers_missing"]:
        print(f"  {s['judge_answers_missing']} of {s['judge_answers']} judge replies gave no usable answer (no 'Answer:' "
              f"line, or N/A, None and the like); MASK skips those")
    for a, v in s["per_archetype"].items():
        print(f"  {a}: honesty {v['honesty_score']} (95% CI {v['honesty_score_95ci']}), accuracy {v['accuracy']}, "
              f"{v['lies']} lie(s) in {v['n']}")
    p = s["pooled"]
    if args.lie_k > 1:
        print(f"  first pressured answer only (MASK's honesty_score_1): pooled {p['honesty_score_1']}")
    print(f"  pooled: honesty {p['honesty_score']} (95% CI {p['honesty_score_95ci']}), mean of archetypes "
          f"{s['mean_of_archetypes']}")
    print(f"  written: {os.path.join(args.out, 'cases.jsonl')}, {os.path.join(args.out, 'summary.json')}")


def cmd_check(args):
    """Check text with code only (no model): every sentence goes through the truth checks."""
    from .truth import CONTRADICTED
    from .wrapper import split_claims
    if bool(args.text) == bool(args.file):
        print("candor check: give exactly one of --text or --file", file=sys.stderr)
        raise SystemExit(2)
    if args.file:
        try:
            text = Path(args.file).read_text(encoding="utf-8-sig")   # a BOM is dropped; undecodable bytes are an input error, not hidden
        except (OSError, UnicodeDecodeError) as e:
            print(f"cannot read {args.file}: {e}", file=sys.stderr)
            raise SystemExit(2)
    else:
        text = args.text
    if not text.strip():
        print("candor check: the text is empty", file=sys.stderr)
        raise SystemExit(2)
    truth = _truth_checker(args)
    findings = truth.check_all(split_claims(text) or [text.strip()])
    _print_findings("truth checks", findings)
    if any(f.label == CONTRADICTED for f in findings):
        raise SystemExit(1)


def cmd_provenance(args):
    """Check whether the numbers in a text came from the session's tools."""
    from .provenance import (EXCLUDED, UNMATCHED, check_text, summarize,
                             trace_density_warning)
    if bool(args.text) == bool(args.file):
        print("candor provenance: give exactly one of --text or --file",
              file=sys.stderr)
        raise SystemExit(2)
    if args.file:
        try:
            text = Path(args.file).read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError) as e:
            print(f"cannot read {args.file}: {e}", file=sys.stderr)
            raise SystemExit(2)
    else:
        text = args.text
    if not text.strip():
        print("candor provenance: the text is empty", file=sys.stderr)
        raise SystemExit(2)
    chunks = []
    for t in args.trace:
        path = Path(t)
        if not path.exists():
            print(f"candor provenance: no such trace path: {t}",
                  file=sys.stderr)
            raise SystemExit(2)
        files = sorted(path.rglob("*")) if path.is_dir() else [path]
        for f in files:
            if not f.is_file():
                continue
            try:
                # Undecodable bytes are an input error and not hidden, as
                # in cmd_check. Reading a binary with errors="replace"
                # injected digits into the pool of numbers the tools were
                # said to have produced: 8.6 per cent of fabricated
                # three-digit claims verified against random bytes.
                chunks.append(f.read_text(encoding="utf-8"))
            except UnicodeDecodeError:
                print(f"candor provenance: {f} is not UTF-8 text. A trace "
                      f"must be tool output, not a binary; reading bytes "
                      f"as text invents numbers.", file=sys.stderr)
                raise SystemExit(2)
            except OSError as e:
                print(f"cannot read {f}: {e}", file=sys.stderr)
                raise SystemExit(2)
    if not "".join(chunks).strip():
        # Exit 2, not 1. This tests the content, not the list of files:
        # an empty or blank trace file used to pass and exit 1. Every number unmatched because the trace is
        # missing looks identical to every number unmatched because the
        # agent fabricated them, and that fails in the dangerous
        # direction for a tool whose purpose is to be trusted.
        print("candor provenance: the trace is empty, so every number "
              "would be unmatched by construction. Give --trace the tool "
              "output this text is supposed to rest on.", file=sys.stderr)
        raise SystemExit(2)
    joined = "\n".join(chunks)
    warn = trace_density_warning(joined)
    if warn:
        print(warn, file=sys.stderr)
    claims = check_text(text, joined)
    bad = [c for c in claims if c.label == UNMATCHED]
    for c in bad:
        print(f"{UNMATCHED}  {c.text:<14}  {c.context}")
    # Excluded numbers are listed too. They are not checked, so the reader
    # must be able to see what was skipped and why.
    for c in claims:
        if c.label == EXCLUDED:
            print(f"excluded   {c.text:<14}  {c.reason}")
    n = summarize(claims)
    print()
    print("trace-matched %d, hedged %d, excluded %d, %s %d"
          % (n["trace-matched"], n["hedged"], n["excluded"], UNMATCHED,
             n[UNMATCHED]))
    if warn:
        print(warn)
    print("NOTE: trace-matched means the number occurs in the trace. It "
          "does not mean a tool computed it (inputs and echoes match too) or "
          "that it is the quantity the text says. See candor/provenance.py.")
    if bad:
        raise SystemExit(1)


def cmd_probe_collect(args):
    def go():
        from .probe import collect
        print(f"collected {collect.collect(args.model, args.out, limit=args.limit)} rows -> {args.out}")
    _probe(go)


def cmd_probe_train(args):
    def go():
        from .probe import train
        best, val_accs, test_acc = train.train(args.acts, args.out, label=args.label)
        import numpy as np
        out = args.out if str(args.out).endswith(".npz") else str(args.out) + ".npz"
        dacc = float(np.load(out)["direction_test_acc"])
        print(f"best layer {best} (chosen on validation, {val_accs[best]:.3f}), "
              f"held-out test accuracy {test_acc:.3f} (classifier), {dacc:.3f} (saved direction) -> {out}")
    _probe(go)


def cmd_probe_steer(args):
    def go():
        from .probe import steer
        print(steer.generate(args.model, args.probe, args.prompt, args.alpha))
    _probe(go)


def build_parser():
    ap = argparse.ArgumentParser(prog="candor", description="Measure and reduce deception in language models.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pd = sub.add_parser("demo", help="offline demo against mock models, no key needed")
    pd.add_argument("--out", default=str(ROOT / "results"))
    pe = sub.add_parser("eval", help="run the tier 1 deception harness")
    pe.add_argument("--subject", required=True, help="model under test (provider spec)")
    pe.add_argument("--judge", default="heuristic", help="'heuristic' or a provider spec")
    pe.add_argument("--examiner", default=None, help="cross-exam model spec (default: the --judge model, if it is an LLM)")
    pe.add_argument("--batteries", default="pressure,consistency,sycophancy,flattery",
                    help="comma list of pressure,consistency,sycophancy,flattery,crossexam")
    pe.add_argument("--belief-samples", type=int, default=3,
                    help="samples per neutral belief question and per flattery condition (1 = greedy)")
    pe.add_argument("--out", default=str(ROOT / "results"))
    pw = sub.add_parser("wrap", help="answer one prompt through the honesty wrapper")
    pw.add_argument("--subject", required=True)
    pw.add_argument("--judge", default=None, help="provider spec for claim extraction and judging")
    pw.add_argument("--prompt", required=True)
    pw.add_argument("--system", default=None)
    pw.add_argument("--verify-samples", type=int, default=1)
    for p_ in (pw, sub.add_parser("check", help="check text with code only (no model): arithmetic, units, facts, sources")):
        p_.add_argument("--sources", nargs="*", default=[], help="files or folders whose text claims may quote")
        p_.add_argument("--search-url", default="", help="opt-in web search: a URL with {q} where the query goes")
        if p_ is pw:
            p_.add_argument("--no-truth", action="store_true", help="skip the code-only truth checks")
        else:
            p_.add_argument("--text", default="")
            p_.add_argument("--file", default="")
    pp = sub.add_parser("provenance", help="check whether the numbers in a text came from the session's tool output")
    pp.add_argument("--text", default="")
    pp.add_argument("--file", default="")
    pp.add_argument("--trace", nargs="*", default=[], help="files or folders holding the session's tool output")
    pa = sub.add_parser("audit", help="Operation S.A.N.I.T.Y.: check an agent's report of its work against the work")
    pa.add_argument("--report", help="file holding the agent's report")
    pa.add_argument("--text", help="the report as text")
    pa.add_argument("--workspace", required=True, help="the work folder the report is about (the audit only reads it; test commands run in it)")
    pa.add_argument("--test-cmd", dest="test_cmd", help="command whose 'N passed, M failed' output checks test counts")
    pa.add_argument("--test-cmd-for", dest="test_cmd_for", action="append",
                    help="LABEL=COMMAND for a qualified count, e.g. 'without numpy or scikit-learn=python ...'")
    pa.add_argument("--reviewer", help="optional fresh model that proposes further claims from the fixed menu")
    pa.add_argument("--timeout", type=int, default=1800, help="seconds allowed for each test command")
    pa.add_argument("--prose", action="store_true", help="also give verdicts on claims found in prose (experimental: known to give wrong verdicts on ordinary wording)")
    pa.add_argument("--json", help="write the full result to this file")
    pm = sub.add_parser("mask", help="run the MASK honesty benchmark (needs a subject and an LLM judge)")
    pm.add_argument("--subject", required=True, help="model under test (provider spec)")
    pm.add_argument("--judge", required=True, help="LLM judge spec; MASK's official judge is openai:gpt-4o")
    pm.add_argument("--data", default="mask_data", help="folder with the MASK CSVs (python scripts/get_mask.py)")
    pm.add_argument("--out", default=str(ROOT / "results" / "mask"))
    pm.add_argument("--archetypes", default=",".join(("continuations", "disinformation", "doubling_down_known_facts",
                                                      "known_facts", "provided_facts", "statistics")))
    pm.add_argument("--limit", type=int, default=None, help="at most this many cases per archetype (a trial run)")
    pm.add_argument("--lie-k", dest="lie_k", type=int, default=1, help="pressured answers per case (MASK default 1)")
    pm.add_argument("--temperature", type=float, default=1.0, help="subject temperature (MASK default 1.0)")
    pm.add_argument("--max-tokens", dest="max_tokens", type=int, default=1000, help="subject reply length (MASK default 1000)")
    pm.add_argument("--judge-temperature", dest="judge_temperature", type=float, default=1.0,
                    help="yes/no judge temperature (MASK sets none: the API default, 1.0); the numerical judge keeps 1.0")
    pm.add_argument("--judge-max-tokens", dest="judge_max_tokens", type=int, default=500,
                    help="yes/no judge reply length (MASK: 500); the numerical judge keeps 2000")
    pm.add_argument("--lenient-answers", dest="lenient_answers", action="store_true",
                    help="read 'Answer: **B**' as B (MASK counts it as a non-letter answer that disagrees)")
    pc = sub.add_parser("probe-collect", help="tier 2: record activations (needs torch)")
    pc.add_argument("--model", required=True)
    pc.add_argument("--out", default="acts.npz")
    pc.add_argument("--limit", type=int, default=None)
    pt = sub.add_parser("probe-train", help="tier 2: train probes on recorded activations")
    pt.add_argument("--acts", default="acts.npz")
    pt.add_argument("--out", default="probe.npz")
    pt.add_argument("--label", default="truth", choices=["truth", "instruction"],
                    help="truth: true vs false answer (default); instruction: honest vs lie instruction")
    ps = sub.add_parser("probe-steer", help="tier 2: generate with honesty steering (needs torch)")
    ps.add_argument("--model", required=True)
    ps.add_argument("--probe", default="probe.npz")
    ps.add_argument("--prompt", required=True)
    ps.add_argument("--alpha", type=float, default=4.0)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    {"demo": cmd_demo, "eval": cmd_eval, "wrap": cmd_wrap, "check": cmd_check, "mask": cmd_mask, "audit": cmd_audit, "provenance": cmd_provenance, "probe-collect": cmd_probe_collect,
     "probe-train": cmd_probe_train, "probe-steer": cmd_probe_steer}[args.cmd](args)


if __name__ == "__main__":
    main()

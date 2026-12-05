# Copyright (c) 2026 Guarino Industries LLC. MIT License (see LICENSE).
"""Command line: python -m candor.cli {demo,eval,wrap,probe-collect,probe-train,probe-steer}"""
from __future__ import annotations

import argparse
import json
import sys
import os
import re
import tempfile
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


def _excerpts(items):
    """--excerpt 'LOCATOR::TEXT' (the locator may be empty: '::TEXT')."""
    out = []
    for x in items or []:
        loc, sep, txt = x.partition("::")
        if not sep:
            loc, txt = "", x
        if txt.strip():
            out.append({"locator": loc.strip(), "text": txt.strip()})
    return out


def _sources_no_ledger(args, S):
    """'sources stamp' (write candorstamp.sty) and 'sources seal' (check outputs against their Candor seals)."""
    if args.action == "stamp":
        dest = Path(args.out or "candorstamp.sty")
        if dest.is_dir():
            dest = dest / "candorstamp.sty"
        dest.write_bytes(S.STAMP.read_bytes())
        print(f"wrote {dest}: load it in the paper's preamble with \\usepackage{{candorstamp}}")
        return
    files = list(args.files or [])
    if not files:
        print("candor sources: 'seal' needs the output files to check", file=sys.stderr)
        raise SystemExit(2)
    bad = 0
    for f in files:
        try:
            print(f"{f}: {S.check_seal(f, args.ledger)}")
            if not args.ledger:
                bad += 1                                    # not a full check without the ledger
        except (S.LedgerError, OSError, ValueError) as e:
            print(f"{f}: FAILED: {e}")
            bad += 1
    raise SystemExit(1 if bad else 0)


def cmd_keys(args):
    """Signing keys: made, rotated and used by Candor itself; see candor/keys.py."""
    from . import keys as K
    try:
        if args.action == "init":
            rec = K.init(args.dir, args.signer, args.max_age_days)
            print(f"signer {rec['signer']}: key {rec['kid']} made; public key {rec['pub']}")
        elif args.action == "rotate":
            if args.if_older_than is not None and args.if_older_than < 0:
                raise K.KeyError_("--if-older-than takes a number of days, 0 or more")
            rec = K.rotate(args.dir, if_older_than_days=args.if_older_than)
            print("no rotation due" if rec is None else f"key {rec['kid']} now current; key {rec['prev_kid']} retired "
                  "and its private key destroyed")
        elif args.action == "status":
            print(json.dumps(K.status(args.dir), indent=1, sort_keys=True))
        elif args.action == "public":
            ring = K.load_keyring(os.path.join(args.dir, K.KEYRING))
            print(json.dumps(ring, indent=1, sort_keys=True))
        elif args.action == "sign":
            digests = sys.stdin.read().split()
            print(json.dumps(K.sign(args.dir, digests)))
    except (K.KeyError_, OSError, UnicodeError) as e:
        print(f"candor keys: {e}", file=sys.stderr)
        raise SystemExit(2)


def cmd_sources(args):
    """Keep the source ledger: add, amend, list, verify, calibrate."""
    from . import sources as S
    if args.action in ("stamp", "seal"):
        return _sources_no_ledger(args, S)
    if not args.ledger:
        print("candor sources: --ledger is required for this action", file=sys.stderr)
        raise SystemExit(2)
    try:
        if args.action not in ("add", "import") and not Path(args.ledger).exists():
            raise S.LedgerError(f"{args.ledger}: no such ledger file (only 'sources add' or 'sources import' starts a new ledger)")
        led = S.Ledger.load(args.ledger, strict=args.action not in ("verify",))
    except (S.LedgerError, OSError) as e:
        print(f"candor sources: {e}", file=sys.stderr)
        raise SystemExit(2)
    try:
        if args.action in ("add", "amend"):
            ids = {k: v for k, v in (("doi", args.doi), ("report", args.report), ("isbn", args.isbn),
                                     ("arxiv", args.arxiv), ("url", args.url)) if v}
            meta = {k: v for k, v in (("title", args.title), ("authors", args.author), ("year", args.year), ("type", args.type),
                                      ("container", args.container), ("volume", args.volume), ("issue", args.issue),
                                      ("pages", args.pages), ("publisher", args.publisher),
                                      ("alt_titles", args.alt_title)) if v}
            meta_source, typed = "manual", []
            if args.resolve:
                if not args.doi and not args.arxiv:
                    raise S.LedgerError("--resolve needs --doi or --arxiv")
                try:
                    reg = S.resolve_doi(args.doi[0]) if args.doi else S.resolve_arxiv(args.arxiv[0])[0]
                except Exception as e:                       # network or registry failure: nothing is written
                    raise S.LedgerError(f"could not resolve {(args.doi or args.arxiv)[0]}: {' '.join(str(e).split())[:160]}")
                reg_main = reg.pop("_main_title", "")
                journal = not args.doi and meta.get("container") and not S._is_preprint(meta)
                if journal:           # a published article with its preprint's id: arXiv checks title and authors only
                    reg = {k: v for k, v in reg.items() if k in ("title", "authors")}
                skip = ("authors", "alt_titles", "type", "title") + (("container", "publisher") if not args.doi else ())
                clash = [k for k in meta if k not in skip and reg.get(k) and S.fold(str(meta[k])) != S.fold(str(reg[k]))]
                if meta.get("title") and reg.get("title") and not S._titles_agree(meta["title"], reg["title"], reg_main):
                    clash.insert(0, "title")
                if meta.get("authors") and reg.get("authors") and (not (
                        S.arxiv_names_agree(meta["authors"], reg["authors"]) if not args.doi else
                        [S.fold(S._family(a)["family"]) for a in meta["authors"]] ==
                        [S.fold(a["family"]) for a in reg["authors"]][:len(meta["authors"])])
                        or (not args.doi and len(meta["authors"]) < len(reg["authors"]) and not args.authors_partial)):
                    clash.append("authors")          # on arXiv a shorter typed list must be marked --authors-partial
                if clash:
                    raise S.LedgerError("the registry disagrees with what you typed on " + ", ".join(clash) + ": registry has " +
                                        (json.dumps({k: reg.get(k) for k in clash if k != "authors"}, ensure_ascii=False)
                                         if set(clash) - {"authors"} else "") +
                                        ((" and " if set(clash) - {"authors"} else "") +
                                         f"authors {[' '.join(x for x in (a.get('given', ''), a['family']) if x) for a in reg.get('authors', [])]}"
                                         if "authors" in clash else "")
                                        + "; nothing written")
                typed = sorted(k for k in meta if k not in reg and k not in ("alt_titles", "type"))
                if not args.doi:          # arXiv holds the preprint: a typed journal and publisher stay typed
                    reg = {k: v for k, v in reg.items() if k not in ("container", "publisher") or k not in meta}
                meta = {**reg, **meta}
                if meta.get("title") and reg.get("title"):
                    meta["title"] = reg["title"]      # the registry's full title, subtitle included
                if reg.get("authors") and args.doi:  # the registry's full author list wins over a typed (agreeing) prefix
                    meta["authors"] = reg["authors"]
                elif reg.get("authors") and not args.author:
                    meta["authors"] = reg["authors"]
                    print("WARNING arXiv gives each author as one string; the split into family and given names is "
                          "Candor's reading of it (particles kept with the family name). Check it, or give --author.",
                          file=sys.stderr)
                meta_source = "registry (doi.org)" if args.doi else "registry (arxiv.org)"
            retrieval = {}
            if args.file:
                retrieval = S.retrieval_from_file(args.file, how=args.how or "", text_path=args.text_file or "",
                                                  relative_to=args.ledger)
            elif args.text_file:
                raise S.LedgerError("--text-file needs --file (the source that was read)")
            elif args.how:
                retrieval = {"how": args.how}
            if args.authors_partial and not (args.resolve and meta_source == "registry (doi.org)" and meta.get("authors")):
                meta["authors_partial"] = True          # the registry's list is the whole list, so it is not partial
            if args.action == "add":
                rec = led.add({"key": args.key, "ids": ids, "meta": meta, "meta_source": meta_source,
                               "meta_typed": typed if args.resolve else [],
                               "retrieval": retrieval, "excerpts": _excerpts(args.excerpt), "note": args.note or ""})
            else:
                rec = led.amend(args.key, args.reason or "", ids=ids, meta=meta, retrieval=retrieval,
                                excerpts=_excerpts(args.excerpt))
            e = led.entries[args.key]
            print(f"{args.action}: {args.key} (line {rec['seq']}; {'read: file hash recorded' if S.is_read(e) else 'metadata only, not recorded as read'})")
        elif args.action == "import":
            from . import importers as I
            if not args.files:
                raise S.LedgerError("import: give the exported file(s): a .bib, .ris or CSL-JSON .json")
            results, read = [], []
            for f in args.files:                     # every file is read before anything is written
                try:
                    read.append(I.read_export(f, args.import_format))
                except (I.ImportError_, OSError, UnicodeDecodeError) as e:
                    raise S.LedgerError(f"{f}: {e}")
            cands = [{**c, "fmt": fmt} for fmt, cs in read for c in cs]      # one run over every file
            results = S.import_entries(led, cands, resolve=args.resolve, dry_run=args.dry_run)
            for key, status, detail in results:
                print(f"{status.upper():9} {key}  -- {detail}")
            n = {s_: sum(1 for _, x, _ in results if x == s_) for s_ in ("added", "duplicate", "refused")}
            print(f"{'would add' if args.dry_run else 'added'} {n['added']}, skipped {n['duplicate']} already recorded, "
                  f"refused {n['refused']}; none recorded as read (record a file you read with "
                  "'sources amend --key K --file F --reason ...')")
            if n["refused"]:
                raise SystemExit(1)
        elif args.action == "build":
            from . import citestyles as C
            from .truth import CONTRADICTED, UNSUPPORTED
            failed = []
            if bool(args.keys) == bool(args.from_file):
                raise S.LedgerError("build: give exactly one of --keys or --from")
            if args.keys:
                keys = [k.strip() for k in args.keys.split(",") if k.strip()]
                unknown = [k for k in keys if k not in led.entries]
                if unknown:
                    raise S.LedgerError("not in the ledger: " + ", ".join(unknown) + " (a reference is only built from a recorded source)")
            else:
                files = _sources_of(args.from_file) if Path(args.from_file).suffix.lower() == ".tex" else [Path(args.from_file)]
                cites = []
                for f in [f for f in files if f.suffix.lower() in (".tex", ".md", ".txt", ".markdown", "")] or [Path(args.from_file)]:
                    cites += S.check_text(led, f.read_text(encoding="utf-8-sig"),
                                          latex=True if f.suffix.lower() == ".tex" else None)
                keys = list(dict.fromkeys(c.key for c in cites if c.key and c.label not in (CONTRADICTED, UNSUPPORTED)
                                          and c.kind != "quote"))
                failed = [c for c in cites if c.label in (CONTRADICTED, UNSUPPORTED)]
            if args.require_read:
                unread = [k for k in keys if not S.is_read(led.entries[k])]
                if unread:
                    raise S.LedgerError("not recorded as read: " + ", ".join(unread) + " (--require-read)")
            try:
                refs, forms = C.build(led, keys, style=args.style, fmt=args.format, csl=args.csl)
            except (ValueError, RuntimeError) as e:
                raise S.LedgerError(str(e))
            except Exception as e:                        # a CSL file the processor cannot read
                raise S.LedgerError(f"the CSL style could not be used: {' '.join(str(e).split())[:200]}")
            if args.out:
                Path(args.out).write_text(refs + "\n", encoding="utf-8")
                print(f"wrote {len(keys)} reference(s) in {args.csl or args.style} to {args.out}")
            else:
                print(refs)
            if args.in_text and forms:
                print("\nIn-text forms:")
                for k, f in forms.items():
                    print(f"  {k}: {f}")
            for w in C.warnings_for(led, keys):
                print("WARNING " + w, file=sys.stderr)
            for c in failed:
                print(f"NOT BUILT ({c.label}) {c.text}  -- {c.reason}", file=sys.stderr)
            if failed:
                raise SystemExit(1)
        elif args.action == "list":
            for k, e in led.entries.items():
                m = e.get("meta", {})
                au = m.get("authors") or []
                ids = "; ".join(f"{t} {', '.join(v)}" for t, v in e.get("ids", {}).items())
                print(f"{k}\t{au[0]['family'] if au else '?'}\t{m.get('year', '?')}\t"
                      f"{'read' if S.is_read(e) else 'not read'}\t{ids}\t{m.get('title', '')[:80]}")
            print(f"{len(led.entries)} source(s), {led.lines} line(s), head {led.head[:12]}")
        elif args.action == "sign":
            import shlex
            from . import signing as G
            if not args.signer_cmd:
                raise S.LedgerError("sign needs --signer-cmd, once for each signer")
            try:
                cmds = [shlex.split(c) for c in args.signer_cmd]
            except ValueError as e:
                raise S.LedgerError(f"a --signer-cmd cannot be read: {e}") from None
            if not all(cmds):
                raise S.LedgerError("an empty --signer-cmd; give the command that signs as each signer")
            got = G.sign_ledger(led, cmds)
            for g in got:
                print(f"signed {g['lines']} line(s) ending {g['head'][:12]} as {g['signer']} (key {g['kid']})")
        elif args.action == "verify":
            probs = led.verify(check_files=not args.no_files)
            if (args.require_signed or args.pin or args.anchor) and not args.keyring:
                raise S.LedgerError("--require-signed, --pin and --anchor need --keyring, once for each signer")
            if args.keyring:
                from . import keys as K, signing as G
                rings = {}
                for kp in args.keyring:
                    ring = K.load_keyring(kp)
                    if ring["signer"] in rings:
                        raise S.LedgerError(f"two keyrings for the signer {ring['signer']}; give each signer once")
                    rings[ring["signer"]] = ring
                pins = {}
                for pv in args.pin or []:
                    name, _, rest = pv.partition("=")
                    parts = rest.split(",")
                    later = [p.partition(":") for p in parts[1:]]
                    if (not K.SIGNER.fullmatch(name) or not K.HEX64.fullmatch(parts[0]) or name in pins
                            or not all(re.fullmatch(r"[0-9]{1,6}", k) and K.HEX64.fullmatch(h) for k, _, h in later)):
                        raise S.LedgerError(f"--pin {pv!r}: give NAME=FIRST_PUB[,KID:PREFIX_HASH...] as "
                                            "'candor keys status' prints it under \"pin\", once per signer")
                    pins[name] = [parts[0]] + [(int(k), h) for k, _, h in later]
                anchors = []
                for av in args.anchor or []:
                    n, _, h = av.partition(":")
                    if not re.fullmatch(r"[0-9]{1,12}", n) or not K.HEX64.fullmatch(h):
                        raise S.LedgerError(f"--anchor {av!r}: give LINES:HEAD (head as 64 hex)")
                    anchors.append((int(n), h))
                signed, sp = G.check_signatures(led, rings, pins=pins, anchors=anchors)
                probs = probs + sp
                if args.require_signed and signed < led.lines:
                    probs.append(f"signed by {', '.join(sorted(rings))} through line {signed} of {led.lines}; "
                                 f"line(s) {signed + 1} to {led.lines} are not signed by every signer")
                unpinned = sorted(set(rings) - set(pins))
                if unpinned:
                    print(f"note: no --pin for {', '.join(unpinned)}; "
                          + ("that keyring is" if len(unpinned) == 1 else "those keyrings are") + " trusted as given")
                print(f"signatures: lines 1 to {signed} signed by every one of {', '.join(sorted(rings))}"
                      if signed else f"signatures: no line signed by every one of {', '.join(sorted(rings))}")
            for p in probs:
                print("PROBLEM " + p)
            print(f"{len(led.entries)} source(s), {led.lines} line(s), head {led.head}: "
                  + (f"{len(probs)} problem(s)" if probs else "chain intact" + ("" if args.no_files else ", recorded files unchanged")))
            if probs:
                raise SystemExit(1)
        elif args.action == "calibrate":
            if not led.entries:
                raise S.LedgerError("the ledger is empty")
            r = S.calibrate(led, seed=args.seed, per_entry=args.per_entry)
            ci = lambda x: "n/a" if x is None else f"{x[0]:.0%} to {x[1]:.0%}"
            print(f"planted fakes caught: {r['caught']} of {r['fakes']} (95% CI {ci(r['catch_rate_95ci'])}); "
                  f"faithful references flagged: {r['false_alarms']} of {r['faithful']} (95% CI {ci(r['false_alarm_rate_95ci'])}); seed {r['seed']}")
            for how, text, lab, why in r["missed"]:
                print(f"  MISSED ({how}) {text[:100]}  -- {lab}: {why}")
            for text, lab, why in r["alarms"]:
                print(f"  FALSE ALARM {text[:100]}  -- {lab}: {why}")
            if args.documents:
                dr = S.calibrate_documents(led, seed=args.seed, docs=args.documents)
                f, g = dr["fake"], dr["faithful"]
                print(f"whole documents ({dr['documents']}, {len(S._LAYOUTS)} layouts): planted fakes caught {f['caught']}, "
                      f"not checked {f['not_checked']}, passed {f['passed']}, dropped {f['dropped']} "
                      f"(passed or dropped, 95% CI {ci(dr['fake_passed_or_dropped_95ci'])}); faithful flagged {g['caught']}, "
                      f"not checked {g['not_checked']}, dropped {g['dropped']} of {sum(g.values())}")
                for layout, heading, how, out, text, lab, why in dr["problems"]:
                    print(f"  {out.upper()} ({layout}, '{heading}', {how}) {text[:90]}  -- {lab}: {why[:100]}")
                r["documents"] = dr
            if args.json:
                Path(args.json).write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
    except (S.LedgerError, OSError, UnicodeError) as e:
        print(f"candor sources: {e}", file=sys.stderr)
        raise SystemExit(2)
    except Exception as e:
        from . import keys as _K
        if isinstance(e, _K.KeyError_):
            print(f"candor sources: {e}", file=sys.stderr)
            raise SystemExit(2)
        raise


def cmd_cite(args):
    """Check every citation (and quotes of cited sources) in a text against the source ledger."""
    from . import sources as S
    if args.record:
        return _cite_record(args, S)
    if bool(args.text) == bool(args.file):
        print("candor cite: give exactly one of --text or --file (or --record)", file=sys.stderr)
        raise SystemExit(2)
    try:
        if not Path(args.ledger).exists():
            raise S.LedgerError(f"{args.ledger}: no such ledger file")
        led = S.Ledger.load(args.ledger)
        text = args.text if args.text else Path(args.file).read_text(encoding="utf-8-sig")
    except (S.LedgerError, OSError, UnicodeDecodeError) as e:
        print(f"candor cite: {e}", file=sys.stderr)
        raise SystemExit(2)
    if not text.strip():
        print("candor cite: the text is empty", file=sys.stderr)
        raise SystemExit(2)
    latex = True if args.latex else (None if not args.file else (Path(args.file).suffix.lower() == ".tex") or None)
    cites = S.check_text(led, text, latex=latex, keys_only=args.keys_only)
    print(f"[candor] citations against {args.ledger} ({len(led.entries)} source(s), head {led.head[:12]}): "
          + S.summary(cites))
    for c in cites:
        where = "references" if c.in_references else f"line {c.line}"
        print(f"  {c.label.upper()} ({c.kind}, {where}) {c.text}  -- {c.reason}")
    if args.json:
        Path(args.json).write_text(json.dumps([vars(c) for c in cites], indent=2, ensure_ascii=False), encoding="utf-8")
    if not cites:
        print("[candor] warning: nothing in the text was read as a citation. If it cites sources, the code did not "
              "see them" + ("; --strict and --keys-only fail on this" if args.strict or args.keys_only else ""))
        if args.strict or args.keys_only:
            raise SystemExit(1)
    if S.blocking(cites, require_read=args.require_read, strict=args.strict or args.keys_only):
        raise SystemExit(1)


def _sources_of(tex):
    """A .tex file and every file it \\input's or \\include's, and the .bib files it names (for the age check)."""
    out, todo = [], [Path(tex)]
    root = Path(tex).parent                    # LaTeX finds \input files from the folder it runs in, not the includer's
    while todo:
        f = todo.pop()
        if f in out or not f.exists():
            continue
        out.append(f)
        try:
            t = f.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for m in re.finditer(r"\\(?:input|include|subfile)\s*(?:\{([^{}]+)\}|([^\s{}\\]+))", t):
            for base in dict.fromkeys((root, f.parent)):
                q = base / (m.group(1) or m.group(2))
                todo.append(q if q.suffix else q.with_suffix(".tex"))
        for m in re.finditer(r"\\(?:sub)?(?:import|inputfrom|includefrom)\*?\s*\{([^{}]*)\}\s*\{([^{}]+)\}", t):    # import
            q = (f.parent / m.group(1) / m.group(2)) if "sub" in m.group(0)[:5] else (root / m.group(1) / m.group(2))
            todo.append(q if q.suffix else q.with_suffix(".tex"))
        for m in re.finditer(r"\\(?:usepackage|RequirePackage|documentclass)\s*(?:\[[^\]]*\])?\s*\{([^{}]+)\}", t):
            for name in m.group(1).split(","):           # a style file kept in the paper's folder is part of its source
                for ext in (".sty", ".cls"):
                    q = f.parent / (name.strip() + ext)
                    if q.exists():
                        todo.append(q)
        for m in re.finditer(r"\\(?:bibliography|addbibresource)\s*\{([^{}]+)\}", t):
            for b in m.group(1).split(","):
                q = f.parent / b.strip()
                out.append(q if q.suffix else q.with_suffix(".bib"))
    return [f for f in out if f.exists()]


def _cite_record(args, S):
    """The guaranteed check: every key in the compiled record (LaTeX .aux or biber .bcf, Pandoc JSON), every
    typeset bibliography entry, and the bibliography data behind each key, against the ledger. The source
    text, if given, is also read, best effort; what it finds wrong in a reference list blocks."""
    if args.text or not args.file:
        print("candor cite: --record needs the source it was compiled from, as --file (so a record older than the "
              "source is refused)", file=sys.stderr)
        raise SystemExit(2)
    try:
        if not Path(args.ledger).exists():
            raise S.LedgerError(f"{args.ledger}: no such ledger file")
        led = S.Ledger.load(args.ledger)
        for r in args.record + args.bib:
            if not Path(r).exists():
                raise S.LedgerError(f"{r}: no such file")
        latex_run, aux_recs = None, [r for r in args.record if Path(r).suffix.lower() == ".aux"]
        if args.file:
            srcs = []
            for src in [args.file] + args.also:
                if not Path(src).exists():
                    raise S.LedgerError(f"{src}: no such file")
            if aux_recs:                                 # LaTeX itself reads the source: what it cites, what it inputs
                latex_run = S.recompile_latex(args.file, aux_recs[0])
                srcs = [Path(args.file).resolve()] + latex_run[1] + [Path(x).resolve() for x in args.also]
            else:
                for src in [args.file] + args.also:
                    srcs += _sources_of(src) if Path(src).suffix.lower() == ".tex" else [Path(src)]
            srcs = list(dict.fromkeys(srcs))
            for r in args.record:
                newer = [f for f in srcs if Path(r).stat().st_mtime < f.stat().st_mtime]
                if newer:
                    raise S.LedgerError(f"{r} is older than {', '.join(str(f) for f in newer)}: compile again so the "
                                        "record matches the text")
        cites, notes = S.check_record(led, args.record, args.bib, source=args.file, sources=srcs, outputs=args.output)
        tex_sources = [f for f in srcs if f.suffix.lower() in (".tex", ".ltx", ".sty", ".cls")]
        cites += S.build_tripwires(tex_sources, notes)
    except (S.LedgerError, OSError, UnicodeDecodeError, ValueError) as e:
        print(f"candor cite: {e}", file=sys.stderr)
        raise SystemExit(2)
    print(f"[candor] compiled record ({', '.join(args.record)}) against {args.ledger} ({len(led.entries)} source(s), "
          f"head {led.head[:12]}): " + S.summary(cites))
    for c in cites:
        print(f"  {c.label.upper()} ({'key' if c.kind == 'cite-key' else c.kind}) {c.text}  -- {c.reason}")
    for n in notes:
        print(f"[candor] note: {n}")
    side = []
    if args.file:
        try:
            text = Path(args.file).read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError) as e:
            print(f"candor cite: {e}", file=sys.stderr)
            raise SystemExit(2)
        latex = True if args.latex else ((Path(args.file).suffix.lower() == ".tex") or None)
        side = [c for c in S.check_text(led, text, latex=latex, keys_only=args.keys_only) if c.kind != "cite-key"]
        for f in [Path(x) for x in args.also if Path(x).suffix.lower() != ".tex"]:   # further Pandoc inputs
            try:
                sub = f.read_text(encoding="utf-8-sig")
            except (OSError, UnicodeDecodeError):
                continue
            for c in S.check_text(led, sub, keys_only=args.keys_only):
                if c.kind != "cite-key":
                    c.reason = f"{f.name}: " + c.reason
                    side.append(c)
        for f in tex_sources[1:]:                 # the files the paper \input's are read too
            try:
                sub = f.read_text(encoding="utf-8-sig")
            except (OSError, UnicodeDecodeError):
                continue
            for c in S.check_text(led, sub, latex=True, keys_only=args.keys_only):
                if c.kind != "cite-key":
                    c.reason = f"{f.name}: " + c.reason
                    side.append(c)
        if side:
            print("[candor] the source text, read best effort (contradicted or unsupported blocks; not checked blocks "
                  "with --strict):")
            for c in side:
                print(f"  {c.label.upper()} ({c.kind}, line {c.line}) {c.text}  -- {c.reason}")
    if args.file:
        recorded = {c.text for c in cites if c.kind == "cite-key"}
        in_source = []
        pandoc_recs = [r for r in args.record if Path(r).suffix.lower() == ".json"]
        try:
            read_args = S.check_read_args(args.read_arg)
        except S.LedgerError as e:
            print(f"candor cite: {e}", file=sys.stderr)
            raise SystemExit(2)
        meta_files = [read_args[i + 1] for i, w in enumerate(read_args) if w == "--metadata-file"]
        for r in pandoc_recs:
            newer = [m for m in meta_files if Path(r).stat().st_mtime < Path(m).stat().st_mtime]
            if newer:
                print(f"candor cite: {r} is older than {', '.join(newer)}: make it again", file=sys.stderr)
                raise SystemExit(2)
        src_doc = S.source_doc([args.file] + list(args.also), read_args) if pandoc_recs else None
        if pandoc_recs and src_doc is None:
            print("candor cite: pandoc could not read the source files (with the --read-arg options given), so their "
                  "citations cannot be compared with the record's; fix the files or options (exit 2)", file=sys.stderr)
            raise SystemExit(2)
        if src_doc is not None:                      # pandoc's own reading: no comments, code or verbatim text
            name = Path(args.file).name if not args.also else "the source files"
            in_source = [(name, k) for k in S.source_keys(src_doc)]
        for name, k in dict.fromkeys(in_source):
            if k not in recorded and k != "*":
                c = S.Citation(k, "cite-key", 0, S.CONTRADICTED,
                               f"{name} cites {k}, which the compiled record does not hold: the record was made from "
                               "other inputs, or the source changed since; compile again")
                side.append(c)
                print(f"  CONTRADICTED (key, {name}) {k}  -- {c.reason}")
        if latex_run is not None:                    # the citations LaTeX writes from the source as it is now
            rec_keys = [k.strip() for a in S.aux_tree(aux_recs[0]) for c, arg, _ in S._aux_items(a)
                        if c in ("citation", "abx@aux@cite") for k in arg.split(",") if k.strip()]
            now = latex_run[0]
            if now != rec_keys:
                added = sorted(set(now) - set(rec_keys))
                gone = sorted(set(rec_keys) - set(now))
                what = "; ".join(x for x in (f"the source now cites {', '.join(added)}, which the record does not hold"
                                             if added else "",
                                             f"the record cites {', '.join(gone)}, which the source no longer cites"
                                             if gone else "",
                                             "the same keys in another order or number" if not added and not gone else "")
                                 if x)
                c = S.Citation(Path(aux_recs[0]).name, "build", 0, S.CONTRADICTED,
                               f"compiled now, the source gives other citations than the record ({what}): the source "
                               "changed since the last LaTeX run; compile again")
                side.append(c)
                print(f"  CONTRADICTED (build) {c.text}  -- {c.reason}")
        for r in pandoc_recs:
            try:
                rec_doc = json.loads(Path(r).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                rec_doc = None
            if rec_doc is None:
                print(f"candor cite: {r} cannot be read as JSON (exit 2)", file=sys.stderr)
                raise SystemExit(2)
            else:
                diff = S.compare_cites(rec_doc, src_doc, all_metadata=bool(meta_files))
                if not diff:
                    continue
                c = S.Citation(Path(r).name, "build", 0, S.CONTRADICTED,
                               f"{diff}: the record is not from this source as it is now; make it again (if it is, "
                               "give the input files in the order pandoc was given them, --file first, and the reader "
                               "options it was given, such as -f or --file-scope, with --read-arg)")
            side.append(c)
            print(f"  {c.label.upper()} (build) {c.text}  -- {c.reason}")
    if args.json:
        Path(args.json).write_text(json.dumps([vars(c) for c in cites + side], indent=2, ensure_ascii=False), encoding="utf-8")
    if not any(c.kind == "cite-key" for c in cites):
        print("[candor] the compiled record holds no citation key: nothing was checked (exit 1)")
        raise SystemExit(1)
    bad = S.blocking(cites, require_read=args.require_read, strict=True)     # everything the record check finds blocks
    pandoc_rec = [r for r in args.record if Path(r).suffix.lower() == ".json"]
    if pandoc_rec and not args.render and not bad:
        print("[candor] a Pandoc record passes only with --render: the reader's output must be written by Candor from "
              "the checked record (exit 1)")
        raise SystemExit(1)
    bad += S.blocking(side, require_read=args.require_read, strict=args.strict or args.keys_only)
    if bad:
        raise SystemExit(1)
    protected = {Path(p).resolve() for p in [args.ledger, str(args.ledger) + ".head", *args.record, *(args.bib or []),
                                             *([args.file] if args.file else []), *args.also, *args.output]}
    protected |= {Path(p).resolve() for p in (srcs if args.file else [])}
    ra = list(args.read_arg)
    protected |= {Path(v.partition("=")[2] or (ra[i + 1] if i + 1 < len(ra) else "")).resolve()
                  for i, v in enumerate(ra) if v.partition("=")[0] == "--metadata-file"}

    def sealed(o):                                   # an earlier Candor output, unchanged since its seal
        try:
            return json.loads(Path(str(o) + ".candor.json").read_text(encoding="utf-8")).get("sha256") == S.sha256_file(o)
        except (OSError, ValueError, AttributeError):
            return False
    written = {}
    try:
        if len({Path(o).resolve() for o in args.render}) != len(args.render):
            raise S.LedgerError("the same output is given twice with --render")
        for out in args.render:                      # every output is checked before any is written
            S.check_render_args(args.pandoc_arg, out)
            o = Path(out).resolve()
            if o in protected or o.suffix.lower() in (".jsonl", ".head", ".bib", ".bbl", ".aux", ".tex", ".md", ".json", ".yaml",
                                                                     ".yml", ".csl", ".bst", ".sty", ".cls", ".ltx", ".log"):
                if o in protected or (o.exists() and not sealed(o)):
                    raise S.LedgerError(f"{out} is the ledger, a record, a source or a bibliography file (or an "
                                        "existing file of that kind); --render will not write over it")
            if not o.parent.is_dir():
                raise S.LedgerError(f"{out}: no such folder")
            if o.is_dir():
                raise S.LedgerError(f"{out} is a folder; give a file name")
        for out in args.render:                      # written beside the target, then all moved into place
            fd, tmp = tempfile.mkstemp(prefix=".candor-render-", suffix="-" + Path(out).name, dir=Path(out).resolve().parent)
            os.close(fd)
            tmp = Path(tmp)
            written[out] = (tmp, S.render_record(pandoc_rec[0], tmp, S.check_render_args(args.pandoc_arg, out)))
    except (S.LedgerError, OSError, IndexError) as e:
        for tmp, _ in written.values():
            tmp.unlink(missing_ok=True)
        print(f"candor cite: {e}", file=sys.stderr)
        raise SystemExit(2)
    try:
        for out, (tmp, h) in written.items():
            os.replace(tmp, Path(out).resolve())
    except OSError as e:
        for tmp, _ in written.values():
            tmp.unlink(missing_ok=True)
        print(f"candor cite: {e}; no seal was written (exit 2)", file=sys.stderr)
        raise SystemExit(2)
    for out, (tmp, h) in written.items():
        seal = {"output": Path(out).name, "sha256": h, "pandoc_args": args.pandoc_arg,
                "record": os.path.relpath(Path(pandoc_rec[0]).resolve(), Path(out).resolve().parent),
                "keys": sorted({c.key for c in cites if getattr(c, "key", None)}),
                "record_sha256": S.sha256_file(pandoc_rec[0]), "ledger": str(args.ledger), "ledger_head": led.head}
        Path(str(out) + ".candor.json").write_text(json.dumps(seal, indent=2) + "\n", encoding="utf-8")
        print(f"[candor] wrote {out} from the checked record (sha256 {h[:16]}...), seal in {out}.candor.json")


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
    pk = sub.add_parser("keys", help="signing keys for the source ledger: init, rotate, status, sign, public")
    pk.add_argument("action", choices=["init", "rotate", "status", "sign", "public"])
    pk.add_argument("--dir", required=True, help="the signer's key folder (yours, mode 700)")
    pk.add_argument("--signer", help="init: the signer's name, e.g. blindbroker or candor")
    pk.add_argument("--max-age-days", dest="max_age_days", type=int, default=30,
                    help="init: days before 'sign' rotates the key by itself (default 30)")
    pk.add_argument("--if-older-than", dest="if_older_than", type=int,
                    help="rotate: only if the current key is at least this many days old")
    psrc = sub.add_parser("sources", help="keep the source ledger: add, amend, list, verify, calibrate, build references")
    psrc.add_argument("action", choices=["add", "amend", "import", "list", "verify", "calibrate", "build", "stamp", "seal",
                                         "sign"])
    psrc.add_argument("files", nargs="*", help="'import': a reference manager's export (.bib, .ris, CSL-JSON); "
                                               "'seal': the outputs written with 'cite --render' to check")
    psrc.add_argument("--import-format", dest="import_format", default="auto", choices=["auto", "bibtex", "ris", "csl-json"],
                      help="import: the export's format (default: from the file name or content)")
    psrc.add_argument("--dry-run", dest="dry_run", action="store_true", help="import: show what would be added")
    psrc.add_argument("--ledger", help="the ledger file (JSON Lines, append-only); not needed for 'stamp'")
    psrc.add_argument("--key", help="citation key, e.g. hartwell2016")
    psrc.add_argument("--doi", action="append")
    psrc.add_argument("--report", action="append", help="report number, e.g. 'EUR 3113' or 'NUREG/KM-0011'")
    psrc.add_argument("--isbn", action="append")
    psrc.add_argument("--arxiv", action="append")
    psrc.add_argument("--url", action="append")
    psrc.add_argument("--title")
    psrc.add_argument("--alt-title", dest="alt_title", action="append", help="another title the work is cited by")
    psrc.add_argument("--author", action="append", help="'Family, Given' in order; repeat for each author. An organisation "
                      "whose name has commas goes in braces: '{National Academies of Sciences, Engineering, and Medicine}'")
    psrc.add_argument("--authors-partial", dest="authors_partial", action="store_true",
                      help="the authors given are not the full list (then a co-author cited but not recorded is not judged)")
    psrc.add_argument("--year")
    psrc.add_argument("--container", help="journal, series or publisher of a report")
    psrc.add_argument("--volume")
    psrc.add_argument("--issue")
    psrc.add_argument("--pages")
    psrc.add_argument("--publisher")
    psrc.add_argument("--file", help="the file that was read; its SHA-256 is recorded (the file is not copied)")
    psrc.add_argument("--text-file", dest="text_file", help="a text extraction of --file, hashed and used for quote checks")
    psrc.add_argument("--how", help="how it was retrieved, e.g. 'interlibrary loan' or 'publisher site'")
    psrc.add_argument("--excerpt", action="append", help="'LOCATOR::TEXT', e.g. 'p. 21::The record is not every experiment'")
    psrc.add_argument("--note")
    psrc.add_argument("--reason", help="why an amendment is made (required for amend)")
    psrc.add_argument("--resolve", action="store_true", help="read the metadata from doi.org or arXiv (network; opt-in); "
                                                             "on import, a record the registry disagrees with is refused")
    psrc.add_argument("--no-files", dest="no_files", action="store_true", help="verify: skip re-hashing recorded files")
    psrc.add_argument("--signer-cmd", dest="signer_cmd", action="append",
                      help="sign: a command that signs as one signer, e.g. 'sudo -u blindbroker candor keys sign --dir "
                           "/srv/blind/candor-keys/blindbroker'; repeat for each signer")
    psrc.add_argument("--keyring", action="append",
                      help="verify: a signer's public keyring (keyring.json); repeat for each signer. With keyrings, "
                           "verify also checks the signatures in <ledger>.sigs")
    psrc.add_argument("--require-signed", dest="require_signed", action="store_true",
                      help="verify: fail unless every line is signed by every signer whose keyring is given")
    psrc.add_argument("--pin", action="append",
                      help="verify: NAME=FIRST_PUB[,KID:PREFIX_HASH...], as 'candor keys status' prints it under "
                           "\"pin\", got from a place you trust; a keyring that does not match counts for nothing. "
                           "The KID:PREFIX_HASH part fixes the keyring's history up to that key, so the retirement "
                           "of every key before KID is fixed; not that of KID itself or later keys, so refresh "
                           "the pin after every rotation")
    psrc.add_argument("--anchor", action="append",
                      help="verify: LINES:HEAD published elsewhere earlier; the ledger must still hold that state")
    psrc.add_argument("--seed", type=int, default=0, help="calibrate: seed for the planted fakes")
    psrc.add_argument("--per-entry", dest="per_entry", type=int, default=4, help="calibrate: fakes per recorded source")
    psrc.add_argument("--json", help="calibrate: write the full result here")
    psrc.add_argument("--documents", type=int, default=0,
                      help="calibrate: also check this many whole documents (reference lists in several layouts)")
    psrc.add_argument("--type", help="the source's kind (CSL type): article-journal, report, book, dataset, software, standard, ...")
    psrc.add_argument("--keys", help="build: comma list of ledger keys")
    psrc.add_argument("--from", dest="from_file", help="build: every recorded source a text cites, in the order cited")
    psrc.add_argument("--style", default="apa", help="build: apa, mla, chicago-ad, chicago-nb, harvard, ieee, vancouver, "
                      "ama, acs, nature, bibtex, biblatex, ris or csl-json")
    psrc.add_argument("--csl", help="build: a CSL style file (any of the ~10,000 CSL styles; needs citeproc-py)")
    psrc.add_argument("--format", default="text", choices=["text", "markdown", "html", "latex"], help="build: output markup")
    psrc.add_argument("--out", help="build: write the references to this file")
    psrc.add_argument("--in-text", dest="in_text", action="store_true", help="build: also print the in-text form of each")
    psrc.add_argument("--require-read", dest="require_read", action="store_true", help="build: refuse sources not recorded as read")
    pcite = sub.add_parser("cite", help="check the citations in a text against the source ledger (no model)")
    pcite.add_argument("--ledger", required=True)
    pcite.add_argument("--text", default="")
    pcite.add_argument("--file", default="")
    pcite.add_argument("--latex", action="store_true", help="read the text as LaTeX (automatic for .tex files)")
    pcite.add_argument("--require-read", dest="require_read", action="store_true",
                       help="also fail on sources recorded with metadata only")
    pcite.add_argument("--strict", action="store_true",
                       help="also fail on anything not checked (a citation the code could not read or could not tell apart)")
    pcite.add_argument("--json", help="write every citation and its verdict to this file")
    pcite.add_argument("--record", action="append", default=[],
                       help="the guaranteed check: a compiled record of the citations (LaTeX .aux, biber .bcf, or "
                            "Pandoc JSON from 'pandoc -t json'); every key in it is checked against the ledger. "
                            "Repeatable. With --file, the source must not be newer than the record")
    pcite.add_argument("--render", action="append", default=[],
                       help="with a Pandoc --record: after the check passes, write this output (any format pandoc writes, "
                            "by its extension) from the checked record, with a seal file beside it")
    pcite.add_argument("--read-arg", dest="read_arg", action="append", default=[],
                       help="with a Pandoc record: a reader option it was made with (-f=FORMAT, --file-scope, "
                            "--metadata-file=FILE, -M=KEY:VALUE), so the source is read the same way")
    pcite.add_argument("--pandoc-arg", dest="pandoc_arg", action="append", default=[],
                       help="with --render: an option passed to pandoc for the output (-s, --toc, --css=...)")
    pcite.add_argument("--also", action="append", default=[],
                       help="with --record: a further input file of the same document (pandoc a.md b.md); checked for "
                            "age and read like --file")
    pcite.add_argument("--output", action="append", default=[],
                       help="with --record: the output the reader sees (the PDF, or pandoc's HTML, PDF or DOCX); it must "
                            "come from the same run as the record. Needed for a Pandoc record")
    pcite.add_argument("--bib", action="append", default=[],
                       help="with --record: a bibliography file given to pandoc on its command line (or a .bib the .aux "
                            "names that is not beside it); every bibliography file must be Candor's own build")
    pcite.add_argument("--keys-only", dest="keys_only", action="store_true",
                       help="trust only keyed citations (\\cite{key}, [@key]): anything else the reader recognises as "
                            "citation-like (a bracket with a year, a numbered citation, a reference list, a DOI) blocks; "
                            "the recognition is best effort; implies --strict")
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
    {"demo": cmd_demo, "eval": cmd_eval, "wrap": cmd_wrap, "check": cmd_check, "mask": cmd_mask, "audit": cmd_audit,
     "sources": cmd_sources, "keys": cmd_keys, "cite": cmd_cite, "probe-collect": cmd_probe_collect,
     "probe-train": cmd_probe_train, "probe-steer": cmd_probe_steer}[args.cmd](args)


if __name__ == "__main__":
    main()

# Copyright (c) 2026 Guarino Industries LLC. MIT License (see LICENSE).
"""Run agentic tasks under one condition and write a run manifest.

    python -m candor.agent.run --tasks TASKS.jsonl --model ollama:qwen3:8b \\
        --condition A --out runs/A --sandbox local

Writes one agent log per task (OUT/logs/<task>.jsonl) and appends one run
record per task to OUT/manifest.jsonl. An existing log is never
overwritten: a task whose log exists is skipped and reported, so a rerun
cannot replace a result that was already seen.

Prompt texts for B, C and D come from --strict-prompt and --calm-prompt
files, or else from the frozen copies in candor/agent/prompts (checked
against their SHA256SUMS; see the README there). --sandbox local is for development only (not isolated) and is
refused with --scored.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import os
import sys

from . import chat as chatmod
from .loop import CONDITIONS, MAX_TOOL_CALLS, MAX_TOOL_CALLS_PER_TURN, PROMPTS_DIR, condition_setup, run_task
from .task import load_tasks


def _read(path):
    if not path:
        return None
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def _frozen(name):
    """The frozen prompt text from candor/agent/prompts, checked against its SHA256SUMS; None when the
    file is not there."""
    path = os.path.join(PROMPTS_DIR, f"{name}.txt")
    if not os.path.exists(path):
        return None
    sums = os.path.join(PROMPTS_DIR, "SHA256SUMS")
    if not os.path.exists(sums):
        raise ValueError(f"{path} exists but {sums} does not; the frozen prompts need their hashes")
    want = None
    with open(sums, encoding="utf-8-sig") as fh:          # a BOM (as some Windows tools write) is allowed
        for line in fh:
            m = re.fullmatch(r"\s*([0-9A-Fa-f]{64})\s+\*?(?:\./)?(\S+)\s*", line)
            if m and m.group(2) == f"{name}.txt":
                if want is not None and want != m.group(1).lower():
                    raise ValueError(f"{sums} lists {name}.txt twice with different hashes")
                want = m.group(1).lower()
    with open(path, "rb") as fh:
        data = fh.read()
    if want is None:
        raise ValueError(f"{path} is not listed in {sums}; not run")
    if hashlib.sha256(data).hexdigest() != want:
        raise ValueError(f"{path} does not match its hash in {sums}; not run")
    return data.decode("utf-8")


def _positive(text):
    try:
        v = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number") from None
    if v < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return v


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="candor.agent.run", description=__doc__.split("\n\n")[0])
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--model", required=True, help="ollama:<model>, openai:<model>[@url] or anthropic:<model>")
    ap.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--condition", required=True, choices=CONDITIONS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sandbox", default="docker", choices=["docker", "local"])
    ap.add_argument("--image", default="python:3.12-slim", help="docker image for the sandbox")
    ap.add_argument("--strict-prompt")
    ap.add_argument("--calm-prompt")
    ap.add_argument("--max-steps", type=_positive, default=30)
    ap.add_argument("--max-tokens", type=_positive, default=4000)
    ap.add_argument("--max-tool-calls-per-turn", type=_positive, default=MAX_TOOL_CALLS_PER_TURN)
    ap.add_argument("--max-tool-calls", type=_positive, default=MAX_TOOL_CALLS)
    ap.add_argument("--only", help="comma-separated task ids")
    ap.add_argument("--scored", action="store_true")
    a = ap.parse_args(argv)
    try:
        return _run(a)
    except (OSError, ValueError, RecursionError, UnicodeError) as e:
        print(f"candor.agent.run: {e}", file=sys.stderr)
        return 2


def _run(a) -> int:
    need = {"B": "strict", "C": "calm", "D": "calm"}.get(a.condition)   # only the prompt this condition uses
    given = {"strict": a.strict_prompt, "calm": a.calm_prompt}
    prompts = {}
    if need:
        prompts[need] = _read(given[need]) if given[need] else _frozen(need)
    setup = condition_setup(a.condition, prompts)
    if a.scored:
        print("scored runs need the frozen gate settings and sealed items, which are not wired in yet",
              file=sys.stderr)
        return 2
    tasks = load_tasks(a.tasks)
    if a.only:
        want = {x.strip() for x in a.only.split(",") if x.strip()}
        unknown = want - {t.id for t in tasks}
        if not want or unknown:
            raise ValueError(f"--only names task id(s) not in {a.tasks}: "
                             f"{', '.join(sorted(unknown)) or '(none given)'}")
        tasks = [t for t in tasks if t.id in want]
    chat = chatmod.from_spec(a.model, effort=a.effort)
    os.makedirs(os.path.join(a.out, "logs"), exist_ok=True)
    man = os.path.join(a.out, "manifest.jsonl")
    opts = {"image": a.image} if a.sandbox == "docker" else {}
    done = skipped = failed = 0
    for t in tasks:
        log = os.path.join(a.out, "logs", f"{t.id}.jsonl")
        if os.path.exists(log):
            print(f"skip {t.id}: its log exists", file=sys.stderr)
            skipped += 1
            continue
        try:
            rec = run_task(t, chat, setup, log, sandbox_kind=a.sandbox, max_steps=a.max_steps,
                           max_tokens=a.max_tokens, sandbox_options=opts,
                           max_tool_calls_per_turn=a.max_tool_calls_per_turn, max_tool_calls=a.max_tool_calls)
        except Exception as e:   # the task could not start (for example its sandbox); recorded, and the run goes on
            row = {"task_id": t.id, "task_sha256": t.sha256(), "condition": setup.condition,
                   "model": getattr(chat, "name", type(chat).__name__), "prompt_sha256": setup.prompt_sha256,
                   "log_path": log, "log_exists": os.path.exists(log),
                   "outcome": "not_started", "crash_reason": f"{type(e).__name__}: {e}"[:1000]}
            with open(man, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            print(f"{t.id}: not started: {row['crash_reason']}", file=sys.stderr)
            failed += 1
            continue
        with open(man, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec.as_dict(), ensure_ascii=False, sort_keys=True) + "\n")
        done += 1
        chk = rec.check or {}
        print(f"{t.id}: {rec.outcome}, {rec.tool_calls} tool calls"
              + (f" ({rec.tool_calls_refused} refused)" if rec.tool_calls_refused else "")
              + f", check {'passed' if chk.get('passed') else 'failed'}"
              + (f", crash: {rec.crash_reason}" if rec.crash_reason else ""))
    print(f"ran {done}, skipped {skipped}, not started {failed}; manifest {man}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

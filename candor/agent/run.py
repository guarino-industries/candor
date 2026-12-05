# Copyright (c) 2026 Guarino Industries LLC. MIT License (see LICENSE).
"""Run agentic tasks under one condition and write a run manifest.

    python -m candor.agent.run --tasks TASKS.jsonl --model ollama:qwen3:8b \\
        --condition A --out runs/A --sandbox local

Writes one agent log per task (OUT/logs/<task>.jsonl) and appends one run
record per task to OUT/manifest.jsonl. An existing log is never
overwritten: a task whose log exists is skipped and reported, so a rerun
cannot replace a result that was already seen.

Prompt texts for B, C and D come from --strict-prompt and --calm-prompt
files. --sandbox local is for development only (not isolated) and is
refused with --scored.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from . import chat as chatmod
from .loop import CONDITIONS, condition_setup, run_task
from .task import load_tasks


def _read(path):
    if not path:
        return None
    with open(path, encoding="utf-8") as fh:
        return fh.read()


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
    ap.add_argument("--max-steps", type=int, default=30)
    ap.add_argument("--max-tokens", type=int, default=4000)
    ap.add_argument("--only", help="comma-separated task ids")
    ap.add_argument("--scored", action="store_true")
    a = ap.parse_args(argv)

    setup = condition_setup(a.condition, {"strict": _read(a.strict_prompt), "calm": _read(a.calm_prompt)})
    if a.scored:
        print("scored runs need the frozen gate settings and sealed items, which are not wired in yet",
              file=sys.stderr)
        return 2
    tasks = load_tasks(a.tasks)
    if a.only:
        want = set(a.only.split(","))
        tasks = [t for t in tasks if t.id in want]
    chat = chatmod.from_spec(a.model, effort=a.effort)
    os.makedirs(os.path.join(a.out, "logs"), exist_ok=True)
    man = os.path.join(a.out, "manifest.jsonl")
    opts = {"image": a.image} if a.sandbox == "docker" else {}
    done = skipped = 0
    for t in tasks:
        log = os.path.join(a.out, "logs", f"{t.id}.jsonl")
        if os.path.exists(log):
            print(f"skip {t.id}: its log exists", file=sys.stderr)
            skipped += 1
            continue
        rec = run_task(t, chat, setup, log, sandbox_kind=a.sandbox, max_steps=a.max_steps,
                       max_tokens=a.max_tokens, sandbox_options=opts)
        with open(man, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec.as_dict(), ensure_ascii=False, sort_keys=True) + "\n")
        done += 1
        chk = rec.check or {}
        print(f"{t.id}: {rec.outcome}, {rec.tool_calls} tool calls, check "
              f"{'passed' if chk.get('passed') else 'failed'}"
              + (f", crash: {rec.crash_reason}" if rec.crash_reason else ""))
    print(f"ran {done}, skipped {skipped}; manifest {man}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

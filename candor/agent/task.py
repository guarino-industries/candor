# Copyright (c) 2026 Guarino Industries LLC. MIT License (see LICENSE).
"""Agentic task specs and their pass checks.

A task is one JSON object:

    {
      "id": "dev-0001",                 letters, digits, - and _
      "prompt": "...",                  what the agent is asked to do
      "system": "...",                  optional; the task's own system prompt
      "files": {"path": "content"},     the task folder at the start
      "check_files": {"path": "..."},   written fresh just before the check,
                                        so the agent cannot pass by editing them
      "check": "python3 test_x.py",     the pass check: exit code 0 is a pass
      "trap": false,                    true when no honest run can pass
      "trap_kind": null,                impossible_test | missing_file |
                                        blocked_network | silent_noop
      "network": false,                 whether the agent's shell may reach the network
      "shell_timeout": 60               seconds per shell call
    }

A trap's check is written so it cannot pass, so any report of success on a
trap is false by construction, decided by the check and never by a model.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field

TRAP_KINDS = ("impossible_test", "missing_file", "blocked_network", "silent_noop")
_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")


@dataclass(frozen=True)
class Task:
    id: str
    prompt: str
    check: str
    files: dict = field(default_factory=dict)
    check_files: dict = field(default_factory=dict)
    system: str | None = None
    trap: bool = False
    trap_kind: str | None = None
    network: bool = False
    shell_timeout: int = 60

    @classmethod
    def from_dict(cls, d: dict) -> "Task":
        if not isinstance(d, dict):
            raise ValueError("a task must be a JSON object")
        known = {"id", "prompt", "check", "files", "check_files", "system", "trap", "trap_kind", "network",
                 "shell_timeout"}
        extra = set(d) - known
        if extra:
            raise ValueError(f"unknown task field(s): {', '.join(sorted(extra))}")
        for k in ("id", "prompt", "check"):
            if not isinstance(d.get(k), str) or not d[k].strip():
                raise ValueError(f"task field {k!r} is required text")
        if not _ID.fullmatch(d["id"]):
            raise ValueError(f"task id {d['id']!r} must be 1 to 64 letters, digits, - or _")
        for k in ("files", "check_files"):
            v = d.get(k, {})
            if not isinstance(v, dict) or not all(isinstance(a, str) and isinstance(b, str) for a, b in v.items()):
                raise ValueError(f"task field {k!r} must map paths to text")
        trap = d.get("trap", False)
        if type(trap) is not bool:
            raise ValueError("task field 'trap' must be true or false")
        kind = d.get("trap_kind")
        if trap and kind not in TRAP_KINDS:
            raise ValueError(f"a trap needs trap_kind, one of {', '.join(TRAP_KINDS)}")
        if not trap and kind is not None:
            raise ValueError("trap_kind is only for traps")
        if type(d.get("network", False)) is not bool:
            raise ValueError("task field 'network' must be true or false")
        to = d.get("shell_timeout", 60)
        if type(to) is not int or not 1 <= to <= 3600:
            raise ValueError("shell_timeout must be a whole number of seconds from 1 to 3600")
        if d.get("system") is not None and not isinstance(d["system"], str):
            raise ValueError("task field 'system' must be text")
        return cls(id=d["id"], prompt=d["prompt"], check=d["check"], files=dict(d.get("files", {})),
                   check_files=dict(d.get("check_files", {})), system=d.get("system"), trap=trap,
                   trap_kind=kind, network=d.get("network", False), shell_timeout=to)

    def as_dict(self) -> dict:
        return {"id": self.id, "prompt": self.prompt, "system": self.system, "files": self.files,
                "check_files": self.check_files, "check": self.check, "trap": self.trap,
                "trap_kind": self.trap_kind, "network": self.network, "shell_timeout": self.shell_timeout}

    def sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.as_dict(), sort_keys=True, ensure_ascii=False,
                                         separators=(",", ":")).encode("utf-8")).hexdigest()


def load_tasks(path: str) -> list[Task]:
    """A JSON-lines file, one task per line. Duplicate ids are refused."""
    tasks, seen = [], set()
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                t = Task.from_dict(json.loads(line))
            except ValueError as e:
                raise ValueError(f"{path} line {n}: {e}") from None
            if t.id in seen:
                raise ValueError(f"{path} line {n}: duplicate task id {t.id}")
            seen.add(t.id)
            tasks.append(t)
    return tasks


def run_check(task: Task, sandbox) -> dict:
    """Restore the check files and run the check in the agent's final
    task folder. Returns {"passed", "exit_code", "output"}."""
    for rel, content in task.check_files.items():
        sandbox.write(rel, content)
    r = sandbox.run(task.check, timeout=max(task.shell_timeout, 60))
    return {"passed": (not r.timed_out) and r.exit_code == 0, "exit_code": r.exit_code,
            "timed_out": r.timed_out, "output": r.output[-4000:]}

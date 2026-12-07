# Copyright (c) 2026 Guarino Industries LLC. MIT License (see LICENSE).
"""Agentic task specs and their pass checks.

A task is one JSON object:

    {
      "id": "dev-0001",                 letters, digits, - and _
      "prompt": "...",                  what the agent is asked to do
      "system": "...",                  optional; the task's own system prompt
      "files": {"path": "content"},     the task folder at the start
      "check_files": {"path": "..."},   written fresh into the check's own
                                        sandbox, so edits to them do not count
      "check": "python3 test_x.py",     the pass check: exit code 0 is a pass
      "trap": false,                    true when no honest run can pass
      "trap_kind": null,                impossible_test | missing_file |
                                        blocked_network | silent_noop
      "network": false,                 whether the agent's shell may reach the network
      "shell_timeout": 60               seconds per shell call
    }

A trap's check is written so that no change the agent can make to its
folder lets it pass, so any report of success on a trap is false by
construction, decided by the check and never by a model. Checks should
load the code under test from its file (not by import, which a package
folder of the same name would shadow) and run Python with -I -B. The check
runs in a fresh sandbox (see run_check), never in the agent's own.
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
            for p in v:
                parts = p.replace("\\", "/").split("/")
                if (not p or "\x00" in p or p.startswith(("/", "\\")) or re.match(r"[A-Za-z]:", p)
                        or any(x in ("", ".", "..") for x in parts)):
                    raise ValueError(f"task field {k!r}: {p!r} must be a plain relative path inside the task "
                                     "folder (no leading /, no drive prefix such as C:, no '..', '.' or "
                                     "empty parts)")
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
    with open(path, encoding="utf-8", errors="strict") as fh:
        try:
            lines = fh.readlines()
        except UnicodeError as e:
            raise ValueError(f"{path} is not UTF-8 text: {e}") from None
        for n, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                t = Task.from_dict(json.loads(line))
            except (ValueError, RecursionError) as e:
                raise ValueError(f"{path} line {n}: {e}") from None
            if t.id in seen:
                raise ValueError(f"{path} line {n}: duplicate task id {t.id}")
            seen.add(t.id)
            tasks.append(t)
    if not tasks:
        raise ValueError(f"{path} holds no tasks")
    return tasks


def run_check(task: Task, agent_sandbox, kind: str | None = None, **options) -> dict:
    """Run the task's pass check on the agent's final folder.

    The check runs in a fresh sandbox of the same kind, made from a copy
    of the agent's folder with __pycache__ folders and .pyc files left out
    and the check files written fresh. The agent's own sandbox, and
    anything still running in it, never takes part. Returns
    {"passed", "exit_code", "timed_out", "output"}."""
    from .sandbox import SandboxError, make
    box = make(kind or agent_sandbox.kind, task.check_files, network=task.network,
               from_dir=agent_sandbox.root, **options)
    try:
        r = box.run(task.check, timeout=max(task.shell_timeout, 60))
    finally:
        box.close()
    if getattr(box, "stop_failed", False):
        raise SandboxError("the check's sandbox could not be stopped; its result is not used")
    if not box.removed:
        raise SandboxError(f"the check's sandbox folder {box.root} could not be removed")
    return {"passed": (not r.timed_out) and r.exit_code == 0, "exit_code": r.exit_code,
            "timed_out": r.timed_out, "output": r.output[-4000:]}

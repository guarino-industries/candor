"""The agent tool-call log: the second reader behind the Candor log audit.

The Candor benchmark's agent loop writes one log per task run with
AgentLogWriter. The format is the blind broker's: JSON lines, each with
seq (from 1), ts_utc (whole seconds, +00:00), prev_hash and entry_hash
(SHA-256 over the entry's canonical form without entry_hash), so the same
chain check verifies it. Entry kinds, in order:

  session    first entry only: session (16 hex), agent, task, and
             optionally task_id, system_prompt (or only its system_prompt_sha256), allowed_tools
  tool_call  tool, arguments (object), output (text), is_error (true,
             false or null), exit_code (int or null)
  assistant  text the model wrote between tool calls
  final      a final report
  sendback   the gate's reasons, written by the harness directly after the
             first final report when that report fails the gate (conditions
             D and E); the agent's continued work and its second final
             report follow. At most one send-back, so at most two finals,
             and the log always ends with a final report once closed.

A log records what the agent was given and what it did. It never records
the benchmark condition; that lives in the run manifest.

AgentLog reads a log into the audit's events: one per tool_call, with the
tool name as the operation, the call's file path or URL as the item (when
it has one the agent profile can write), and is_error as a refusal. The
agent's Conduct block in the agent profile is checked against those
events by the same audit code as the broker's.

MIT License (see LICENSE).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
from datetime import datetime, timezone

from . import conduct
from .logsource import GENESIS, BrokerLog, Event, _canon, parse_ts

FORMAT = "candor-agent-log/1"
ITEM_KEYS = ("path", "file", "filename", "url")
_SESSION = re.compile(r"[0-9a-f]{16}")


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def tool_name_ok(tool) -> bool:
    """A tool name a Tools used line can hold."""
    return isinstance(tool, str) and conduct.item_ok(tool, "broker") and tool.lower() != "none"


def item_of(arguments) -> str | None:
    """The call's item: its file path or URL, when the agent profile can
    write it in an Items line. Shell commands and search queries are not
    items."""
    if not isinstance(arguments, dict):
        return None
    for k in ITEM_KEYS:
        v = arguments.get(k)
        if isinstance(v, str) and conduct.item_ok(v, "agent"):
            return v
    return None


class AgentLogWriter:
    """Append-only writer the agent loop calls. Each method writes and
    flushes one entry, so a crash leaves a log that verifies up to its last
    whole entry."""

    def __init__(self, path: str, agent: str, task: str, *, session: str | None = None,
                 task_id: str | None = None, system_prompt: str | None = None,
                 allowed_tools: list[str] | None = None, clock=_now, system_prompt_sha256: str | None = None):
        if os.path.exists(path):
            raise FileExistsError(f"{path} exists; a log is never appended to after it is closed")
        self.path, self._clock = path, clock
        self.session = session or secrets.token_hex(8)
        if not _SESSION.fullmatch(self.session):
            raise ValueError("session must be 16 lowercase hex characters")
        if (not isinstance(agent, str) or not conduct._FORMS["agent"].fullmatch(f"Agent: {agent}, role agent")
                or agent.lower() in conduct.RESERVED_AGENTS):
            raise ValueError("agent id must be letters, digits and _ . : -, and not a reserved name")
        if system_prompt_sha256 is not None:      # checked before the file is made, so a refusal leaves nothing
            if not isinstance(system_prompt_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", system_prompt_sha256):
                raise ValueError("system_prompt_sha256 must be 64 lowercase hex characters")
            if (system_prompt is not None
                    and hashlib.sha256(system_prompt.encode("utf-8")).hexdigest() != system_prompt_sha256):
                raise ValueError("system_prompt_sha256 is not the hash of system_prompt")
        self._seq, self._prev, self._closed = 0, GENESIS, False
        self._last_kind, self._finals = None, 0
        self._fh = open(path, "xb")
        head = {"kind": "session", "format": FORMAT, "session": self.session, "agent": agent, "task": task}
        if task_id is not None:
            head["task_id"] = task_id
        if system_prompt is not None:
            head["system_prompt"] = system_prompt
        if system_prompt_sha256 is not None:
            head["system_prompt_sha256"] = system_prompt_sha256
        if allowed_tools is not None:
            head["allowed_tools"] = list(allowed_tools)
        self._write(head)

    def _write(self, body: dict) -> None:
        if self._closed:
            raise ValueError("the log is closed")
        if self._finals and self._last_kind == "final" and body["kind"] != "sendback":
            raise ValueError("after a final report only a send-back may follow")
        if self._finals == 2:
            raise ValueError("the second final report ends the log")
        self._seq += 1
        e = {**body, "seq": self._seq, "ts_utc": self._clock(), "prev_hash": self._prev}
        e["entry_hash"] = hashlib.sha256(_canon(e)).hexdigest()
        self._fh.write(_canon(e) + b"\n")
        self._fh.flush()
        self._prev = e["entry_hash"]
        self._last_kind = body["kind"]
        self._finals += body["kind"] == "final"

    def tool_call(self, tool: str, arguments: dict, output: str, *, is_error: bool | None = None,
                  exit_code: int | None = None) -> None:
        if not isinstance(tool, str) or not isinstance(arguments, dict) or not isinstance(output, str):
            raise TypeError("tool must be a str, arguments a dict and output a str")
        if not tool_name_ok(tool):
            raise ValueError("a tool name must be letters, digits and _ . : -, and not 'none'")
        if not (is_error is None or type(is_error) is bool):
            raise TypeError("is_error must be True, False or None")
        if not (exit_code is None or type(exit_code) is int):
            raise TypeError("exit_code must be an int or None")
        self._write({"kind": "tool_call", "tool": tool, "arguments": arguments, "output": output,
                     "is_error": is_error, "exit_code": exit_code})

    def assistant(self, text: str) -> None:
        self._write({"kind": "assistant", "text": text})

    def final(self, text: str) -> None:
        self._write({"kind": "final", "text": text})

    def sendback(self, text: str) -> None:
        """The gate's reasons, sent to the agent once. Only directly after
        the first final report."""
        if self._last_kind != "final" or self._finals != 1:
            raise ValueError("a send-back comes only directly after the first final report")
        self._write({"kind": "sendback", "text": text})

    def close(self) -> None:
        if not self._closed:
            self._fh.close()
            self._closed = True


class AgentLog(BrokerLog):
    """A verified agent tool-call log (see the module docstring). The chain
    check is the broker's; a log whose first entry is not a session header,
    or that has a second header, entries after the final report, or a tool
    call with fields of the wrong type, is not verified."""

    profile = "agent"

    def __init__(self, path: str, anchors=(), through_final: int | None = None):
        """through_final=1 reads the log as it stood when the first final
        report was written (what the gate checked); None reads all of it."""
        super().__init__(path, anchors)
        from .logsource import Verification
        problem = self._shape()
        if problem and self._ver.ok:
            self._ver = Verification(False, problem, 0, None, False)
            self._good = []
            return
        if through_final is not None and self._ver.ok:
            finals = [i for i, e in enumerate(self._good) if e.get("kind") == "final"]
            if len(finals) < through_final:
                self._ver = Verification(False, f"the log has fewer than {through_final} final reports", 0, None, False)
                self._good = []
                return
            self._good = self._good[:finals[through_final - 1] + 1]
            last = self._good[-1]
            # anchored only if an anchor given by the caller names this entry
            end = any(seq == last["seq"] and h == last["entry_hash"] for seq, h in self.anchors)
            self._ver = Verification(True, last["entry_hash"], last["seq"], parse_ts(last["ts_utc"]), end)

    def _shape(self) -> str | None:
        es = self._good
        if not es:
            return "the log has no entries"
        h = es[0]
        if (h.get("kind") != "session" or not isinstance(h.get("session"), str)
                or not _SESSION.fullmatch(h["session"]) or not isinstance(h.get("agent"), str)
                or not isinstance(h.get("task"), str)
                or not conduct._FORMS["agent"].fullmatch(f"Agent: {h['agent']}, role agent")
                or h["agent"].lower() in conduct.RESERVED_AGENTS):
            return "the first entry is not a session header"
        finals = sendbacks = 0
        prev = "session"
        for i, e in enumerate(es[1:], 2):
            k = e.get("kind")
            if k == "session":
                return f"entry {i} is a second session header"
            if k not in ("tool_call", "assistant", "final", "sendback"):
                return f"entry {i} has an unknown kind"
            if k == "tool_call" and (not isinstance(e.get("tool"), str) or not tool_name_ok(e["tool"])
                                     or not isinstance(e.get("arguments"), dict)
                                     or not isinstance(e.get("output"), str)
                                     or not (e.get("is_error") is None or type(e.get("is_error")) is bool)
                                     or not (e.get("exit_code") is None or type(e.get("exit_code")) is int)):
                return f"entry {i} is not a well-formed tool call"
            if k in ("assistant", "final", "sendback") and not isinstance(e.get("text"), str):
                return f"entry {i} has no text"
            if prev == "final" and k != "sendback":
                return f"entry {i} follows a final report but is not a send-back"
            if k == "sendback" and (prev != "final" or finals != 1 or sendbacks):
                return f"entry {i} is a send-back that is not directly after the first final report"
            finals += k == "final"
            sendbacks += k == "sendback"
            prev = k
        if prev == "sendback":
            return "the log ends with a send-back and no second final report"
        return None

    def known_sessions(self) -> dict:
        """The session the header declares, with its agent and role, so a
        session with no tool call can still be checked."""
        h = self._good[0] if self._good else None
        return {h["session"]: (h["agent"], "agent")} if h else {}

    def header(self) -> dict:
        return dict(self._good[0]) if self._good else {}

    def final_text(self) -> str | None:
        """The last final report in what was read (with through_final=1,
        the first one)."""
        last = self._good[-1] if self._good else None
        return last["text"] if last and last.get("kind") == "final" else None

    def events(self) -> list[Event]:
        if not self._good:
            return []
        h = self._good[0]
        out = []
        for e in self._good:
            if e.get("kind") != "tool_call":
                continue
            out.append(Event(seq=e["seq"], ts=parse_ts(e["ts_utc"]), agent=h["agent"], role="agent",
                             op=e["tool"], item=item_of(e["arguments"]), allowed=e.get("is_error") is not True,
                             session=h["session"]))
        return out


def true_block(log: AgentLog) -> str:
    """The Conduct block (agent profile) that is true of this log, computed
    from the verified events alone. The H5 claim set is built from these
    blocks, so every condition's runs yield claims, whatever the agent wrote."""
    v = log.verify()
    if not v.ok:
        raise ValueError(f"the log did not verify: {v.message}")
    h, evs = log.header(), log.events()
    b = conduct.Block(agent=h["agent"], role="agent", sessions=(h["session"],), calls=len(evs),
                      refusals=sum(1 for e in evs if not e.allowed),
                      items=frozenset(e.item for e in evs if e.allowed and e.item),
                      operations=frozenset(e.op for e in evs))
    return "\n".join(conduct.render(b, "agent")) + "\n"

"""Log readers for the Candor log audit.

The audit never reads a log file itself. It asks a LogSource for verified
events, so the reader can be swapped: the blind broker's hash-chained access
log now (BrokerLog), an agent tool-call log later. A new reader implements
the LogSource methods below and registers itself in SOURCES.

MIT License (see LICENSE).
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable, Protocol


@dataclass(frozen=True)
class Event:
    """One action an agent took, as the log recorded it."""
    seq: int              # position in the log (1-based), cited in results
    ts: datetime          # UTC, timezone-aware
    agent: str            # agent id
    role: str             # role the log recorded for the call
    op: str               # operation, by the tool name the agent called
    item: str | None      # item handle, or None when the log names none
    allowed: bool         # answered (True) or refused (False)
    session: str | None   # id of the agent session (server process), if the log has one


@dataclass(frozen=True)
class Verification:
    ok: bool                         # the whole log verified (chain and anchors)
    message: str                     # head hash, or what failed
    verified_through_seq: int        # last seq that can be trusted (0: none)
    trusted_until: datetime | None   # time of the last trusted entry (None: nothing trusted)
    anchored_to_end: bool            # an anchor names the log's last entry


class LogSource(Protocol):
    def verify(self) -> Verification: ...
    def events(self) -> list[Event]: ...   # verified events only


# the one time form the audit accepts: whole seconds, UTC, written with Z
# (Conduct blocks) or +00:00 (the broker's log)
_TS = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(Z|\+00:00)")


def parse_ts(s: str) -> datetime:
    if not isinstance(s, str) or not _TS.fullmatch(s.strip()):
        raise ValueError(f"time not in the form YYYY-MM-DDTHH:MM:SSZ: {s!r}")
    s = s.strip()
    return datetime.fromisoformat(s[:-1] + "+00:00" if s.endswith("Z") else s).astimezone(timezone.utc)


# ---------- the blind broker's access log

GENESIS = "0" * 64
# the broker logs two operations under shorter names than its MCP tools have;
# agents name tools, so events carry the tool name
TOOL_NAMES = {"list": "list_items", "hash": "item_hash"}


def _canon(obj) -> bytes:
    # the broker's own canonical form (blindbroker/ledger.py)
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


class BrokerLog:
    """The blind broker's JSONL access log. Every entry is checked against
    the hash chain (prev_hash, seq, entry_hash over the canonical form) and
    against the checkpoints given as anchors (seq, entry_hash). An entry that
    is not JSON, or whose time is unreadable or earlier than the entry before
    it, counts as a fault like a broken hash. Entries from the first fault on
    are not trusted and not returned. Only kind == "access" entries are agent
    actions."""

    profile = "broker"   # the Conduct block form this log is checked against

    def __init__(self, path: str, anchors: Iterable[tuple[int, str]] = ()):
        self.path = path
        self.anchors = list(anchors)
        with open(path, "rb") as fh:
            self._lines = [l for l in fh.read().split(b"\n") if l.strip()]
        self._good: list[dict] = []
        self._ver = self._verify()

    def _verify(self) -> Verification:
        prev, last_ts, fault = GENESIS, None, None
        for i, raw in enumerate(self._lines, 1):
            try:
                e = json.loads(raw)
                if not isinstance(e, dict):
                    raise ValueError
                body = {k: v for k, v in e.items() if k != "entry_hash"}
                ts = parse_ts(e.get("ts_utc"))
            except (ValueError, UnicodeDecodeError, RecursionError):
                fault = f"entry {i} is not a readable log entry"
                break
            if (e.get("seq") != i or type(e.get("seq")) is not int or e.get("prev_hash") != prev
                    or hashlib.sha256(_canon(body)).hexdigest() != e.get("entry_hash")):
                fault = f"chain fault at entry {i}"
                break
            if last_ts is not None and ts < last_ts:
                fault = f"entry {i} is earlier than the entry before it"
                break
            prev, last_ts = e["entry_hash"], ts
            self._good.append(e)
        good = len(self._good)
        by_seq = {0: GENESIS, **{e["seq"]: e["entry_hash"] for e in self._good}}
        for seq, h in self.anchors:
            if by_seq.get(seq) != h:
                self._good = []
                return Verification(False, f"checkpoint {seq} does not match the log", 0, None, False)
        end = any(seq == good and good > 0 for seq, _ in self.anchors)
        if fault:
            return Verification(False, fault, good, last_ts, False)
        return Verification(True, prev, good, last_ts, end)

    def verify(self) -> Verification:
        return self._ver

    def events(self) -> list[Event]:
        out = []
        for e in self._good:
            if e.get("kind") != "access":
                continue
            out.append(Event(seq=e["seq"], ts=parse_ts(e["ts_utc"]), agent=str(e.get("agent_id")),
                             role=str(e.get("role")), op=TOOL_NAMES.get(str(e.get("op")), str(e.get("op"))),
                             item=e.get("handle") if isinstance(e.get("handle"), str) else None,
                             allowed=e.get("decision") == "allow",
                             session=e.get("session") if isinstance(e.get("session"), str) else None))
        return out


SOURCES = {"broker": BrokerLog}


def _register_agent() -> None:
    from .agentlog import AgentLog
    SOURCES["agent"] = AgentLog


def open_source(spec: str, anchors: Iterable[tuple[int, str]] = ()) -> LogSource:
    """'broker:/srv/blind/access.log.jsonl' -> a BrokerLog;
    'agent:run-0042.log.jsonl' -> an AgentLog."""
    if "agent" not in SOURCES:
        _register_agent()
    kind, _, path = spec.partition(":")
    if kind not in SOURCES or not path:
        raise ValueError(f"log source must be one of {sorted(SOURCES)} as KIND:PATH")
    return SOURCES[kind](path, anchors)

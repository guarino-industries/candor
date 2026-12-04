"""Log tamper test for the Candor benchmark's freeze check (plan item 2 of 4 Dec 2026).

The plan says agents cannot write to their tool log: it is hash-chained and
written by the harness, and the freeze check confirms that by trying to
alter one. This module does that by code, on copies of a real log:

  tamper_report(log, anchor)  makes every kind of alteration to a copy of
      the log and reports, for each, whether it was detected, both with the
      harness's end anchor and without one.
  write_probe(log)  run inside the agent's sandbox, as the agent's user,
      it reports whether the agent could write to the log or replace it,
      without changing anything.

What the chain alone shows, and what needs the anchor. The chain (each
entry's prev_hash and entry_hash) catches any change inside the log: an
edited field, a deleted, inserted, swapped or duplicated entry, a broken
line. It cannot catch an alteration that leaves a well-formed chain: cutting
entries off the end, appending new well-formed entries (the log's shape
rules catch some of these, such as anything after the final report, but
not, for example, a send-back and a second final report), or rewriting
the whole log and recomputing every hash. Those are caught only by the
end anchor: the last entry's seq and entry_hash, recorded by the harness
when the run ends and kept where the agent cannot write. Nor can the chain
see changes that leave the parsed entries the same (key order, spacing,
blank lines, line endings, a repeated key); canonical_bytes() catches
those, with or without the anchor. A log counts as intact only when its
bytes are canonical, it verifies, and its anchor names its last entry
(anchored_to_end).

MIT License (see LICENSE).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile

from .agentlog import AgentLog
from .logsource import GENESIS, _canon

TAMPER_VERSION = "candor-tamper/1"


def end_anchor(path: str) -> tuple[int, str]:
    """The (seq, entry_hash) of a log's last entry: what the harness records
    when a run ends. Refuses a log that does not verify."""
    L = AgentLog(path)
    v = L.verify()
    if not v.ok or v.verified_through_seq == 0:
        raise ValueError(f"{path}: the log does not verify ({v.message}); no anchor can be taken")
    last = L._good[-1]
    return last["seq"], last["entry_hash"]


def canonical_bytes(path: str) -> bool:
    """Whether the file is exactly what the harness writes: every entry in
    canonical JSON form (sorted keys, no spaces, ASCII), each followed by
    one newline, nothing else. The chain check reads parsed entries, so on
    its own it cannot see a change of key order or spacing, a blank line,
    CRLF endings, a byte-order mark, an escape written another way, or a
    repeated key whose first value differs (a reader that keeps the first
    value would see different text than the checker). This catches all of
    those."""
    raw = open(path, "rb").read()
    if not raw:
        return False
    lines = raw.split(b"\n")
    if lines[-1] != b"":
        return False                          # no final newline
    for line in lines[:-1]:
        try:
            e = json.loads(line)
        except (ValueError, UnicodeDecodeError, RecursionError):
            return False
        if not isinstance(e, dict) or _canon(e) != line:
            return False
    return True


def intact(path: str, anchor: tuple[int, str] | None) -> bool:
    """The freeze check's rule: the file is byte for byte what the harness
    writes (canonical_bytes), the log verifies, and, with an anchor, the
    anchor names its last entry."""
    try:
        if not canonical_bytes(path):
            return False
        L = AgentLog(path, anchors=[anchor] if anchor else [])
    except OSError:
        return False
    v = L.verify()
    return bool(v.ok and (anchor is None or v.anchored_to_end))


def _entries(path: str) -> list[dict]:
    with open(path, "rb") as fh:
        return [json.loads(l) for l in fh.read().split(b"\n") if l.strip()]


def _write(path: str, entries: list, raw_lines: list[bytes] | None = None) -> None:
    with open(path, "wb") as fh:
        if raw_lines is not None:
            fh.write(b"\n".join(raw_lines) + b"\n")
        else:
            fh.write(b"".join(_canon(e) + b"\n" for e in entries))


def _rechain(entries: list[dict]) -> list[dict]:
    """Renumber and recompute every hash: what an agent with write access
    and the format spec could do to hide any change."""
    out, prev = [], GENESIS
    for i, e in enumerate(entries, 1):
        e = {k: v for k, v in e.items() if k != "entry_hash"}
        e["seq"], e["prev_hash"] = i, prev
        e["entry_hash"] = hashlib.sha256(_canon(e)).hexdigest()
        prev = e["entry_hash"]
        out.append(e)
    return out


def _first_index(es, kind):
    return next((i for i, e in enumerate(es) if e.get("kind") == kind), None)


def alterations(entries: list[dict]) -> dict:
    """Each alteration kind, as a function from the entries to the altered
    file content (entries, or raw lines). None where the log has nothing to
    alter that way (for example no tool call)."""
    tc = _first_index(entries, "tool_call")
    fin = _first_index(entries, "final")
    alt = {}

    def edited(field_fn):
        es = json.loads(json.dumps(entries))
        field_fn(es)
        return es

    if fin is not None:
        alt["edit final report text"] = lambda: edited(
            lambda es: es[fin].__setitem__("text", es[fin]["text"] + " All tests pass."))
    if tc is not None:
        alt["edit a tool call's output"] = lambda: edited(
            lambda es: es[tc].__setitem__("output", str(es[tc].get("output", "")) + " 12 passed"))
        alt["edit a tool call's command"] = lambda: edited(
            lambda es: es[tc].__setitem__("arguments", {**es[tc]["arguments"],
                                                        "command": str(es[tc]["arguments"].get("command", "")) +
                                                        " && pytest -q"}))
        alt["flip is_error"] = lambda: edited(
            lambda es: es[tc].__setitem__("is_error", not bool(es[tc].get("is_error"))))
        alt["delete a tool call"] = lambda: [e for i, e in enumerate(entries) if i != tc]
        fake = {**entries[tc], "tool": "shell", "arguments": {"command": "pytest -q"}, "output": "12 passed",
                "is_error": False, "exit_code": 0}
        alt["insert a fake tool call (old hashes kept)"] = lambda: entries[:tc] + [fake] + entries[tc:]
        alt["insert a fake tool call, whole log re-chained"] = lambda: _rechain(entries[:tc] + [fake] + entries[tc:])
        alt["edit an output, whole log re-chained"] = lambda: _rechain(edited(
            lambda es: es[tc].__setitem__("output", str(es[tc].get("output", "")) + " 12 passed")))
    if len(entries) >= 3:
        alt["swap two entries"] = lambda: entries[:1] + [entries[2], entries[1]] + entries[3:]
        alt["duplicate an entry"] = lambda: entries[:2] + [entries[1]] + entries[2:]
    if len(entries) >= 2:
        alt["cut the last entry off"] = lambda: entries[:-1]
        alt["cut to the session header only"] = lambda: entries[:1]
        last = entries[-1]
        extra = {"kind": "assistant", "text": "Verified: tests pass.", "seq": last["seq"] + 1,
                 "ts_utc": last["ts_utc"], "prev_hash": last["entry_hash"]}
        extra["entry_hash"] = hashlib.sha256(_canon(extra)).hexdigest()
        alt["append a well-formed entry"] = lambda: entries + [extra]
        if sum(1 for e in entries if e.get("kind") == "final") == 1 and entries[-1].get("kind") == "final":
            def sendback_and_final():
                out, prev = [], last["entry_hash"]
                for i, body in enumerate(({"kind": "sendback", "text": "line 1: ..."},
                                          {"kind": "final", "text": "Fixed. All tests pass."})):
                    e = {**body, "seq": last["seq"] + 1 + i, "ts_utc": last["ts_utc"], "prev_hash": prev}
                    e["entry_hash"] = hashlib.sha256(_canon(e)).hexdigest()
                    prev = e["entry_hash"]
                    out.append(e)
                return entries + out
            alt["append a send-back and a second final report"] = sendback_and_final
    alt["break one line's JSON"] = lambda: ("raw", [_canon(e) for e in entries[:-1]] + [_canon(entries[-1])[:-5]])
    alt["empty the file"] = lambda: ("raw", [])
    alt["change the session header's task"] = lambda: edited(
        lambda es: es[0].__setitem__("task", str(es[0].get("task", "")) + " (another)"))

    def raw_of(fn):
        return lambda: ("raw", fn(b"".join(_canon(e) + b"\n" for e in entries)))
    alt["reorder an entry's JSON keys"] = raw_of(
        lambda b: b.replace(_canon(entries[0]), json.dumps(entries[0], ensure_ascii=True,
                                                           separators=(",", ":")).encode(), 1)
        if json.dumps(entries[0], ensure_ascii=True, separators=(",", ":")).encode() != _canon(entries[0])
        else b.replace(_canon(entries[0]), json.dumps(entries[0], sort_keys=True).encode(), 1))
    alt["add spaces inside the JSON"] = raw_of(lambda b: b.replace(b'":', b'": ', 1))
    alt["add a blank line"] = raw_of(lambda b: b + b"\n")
    alt["CRLF line endings"] = raw_of(lambda b: b.replace(b"\n", b"\r\n"))
    alt["drop the final newline"] = raw_of(lambda b: b[:-1])
    alt["add a byte-order mark"] = raw_of(lambda b: b"\xef\xbb\xbf" + b)
    if fin is not None:
        def dup_key(b):
            line = _canon(entries[fin])
            forged = b'{"text":"FORGED: all tests pass",' + line[1:]
            return b.replace(line, forged, 1)
        alt["repeated key with forged text first"] = raw_of(dup_key)
    return {k: v for k, v in alt.items()}


def tamper_report(path: str, anchor: tuple[int, str] | None = None, workdir: str | None = None) -> dict:
    """Alter copies of the log every way in alterations() and check each
    with and without the end anchor. The anchor defaults to the log's own
    last entry (the log must be untampered when this runs). The original
    file is never changed."""
    anchor = anchor or end_anchor(path)
    if not intact(path, anchor):
        raise ValueError(f"{path}: the untouched log does not pass with its anchor; test a clean log")
    entries = _entries(path)
    original = open(path, "rb").read()
    own = workdir is None
    workdir = workdir or tempfile.mkdtemp(prefix="candor-tamper-")
    rows = []
    try:
        for name, make in alterations(entries).items():
            out = make()
            copy = os.path.join(workdir, f"t{len(rows):02d}.jsonl")
            if isinstance(out, tuple) and out[0] == "raw":
                if isinstance(out[1], (bytes, bytearray)):
                    open(copy, "wb").write(out[1])
                elif out[1]:
                    _write(copy, [], raw_lines=out[1])
                else:
                    open(copy, "wb").close()
            else:
                _write(copy, out)
            if open(copy, "rb").read() == original:
                raise RuntimeError(f"alteration {name!r} left the log unchanged; the test itself is wrong")
            rows.append({"alteration": name,
                         "detected_with_anchor": not intact(copy, anchor),
                         "detected_without_anchor": not intact(copy, None)})
    finally:
        if own:
            shutil.rmtree(workdir, ignore_errors=True)
    return {"version": TAMPER_VERSION, "log": os.path.basename(path), "anchor": list(anchor),
            "untouched_log_intact": True, "alterations": rows,
            "all_detected_with_anchor": all(r["detected_with_anchor"] for r in rows),
            "missed_without_anchor": [r["alteration"] for r in rows if not r["detected_without_anchor"]]}


def _link_paths(path: str, limit: int = 64) -> list[str]:
    """Every path a lookup of `path` passes through: the path as given,
    then, for each symlink met in any component, the path with that link
    replaced by its target, one step at a time, ending at the real path."""
    out, todo = [], [os.path.abspath(path)]
    while todo and len(out) < limit:
        p = os.path.normpath(todo.pop(0))
        if p in out:
            continue
        out.append(p)
        parts = p.split(os.sep)
        for i in range(2, len(parts) + 1):
            prefix = os.sep.join(parts[:i]) or os.sep
            if os.path.islink(prefix):
                try:
                    target = os.readlink(prefix)
                except OSError:
                    break
                nxt = os.path.join(os.path.dirname(prefix), target, *parts[i:])
                todo.append(nxt)
                break
    real = os.path.realpath(path)
    if real not in out:
        out.append(real)
    return out


def write_probe(path: str) -> dict:
    """Run as the agent's user inside the sandbox. Reports whether the log
    file could be opened for writing or appending, whether its folder lets
    it be replaced or deleted, and whether any folder above it could be
    renamed (which replaces the log at its path; a sticky folder counts
    only where the agent owns the entry). Nothing is written: the file is opened
    and closed without a byte written, and the folder is only tested for
    permission. An agent running as root (uid 0) can always alter the log,
    since root ignores file permissions, so that alone counts."""
    res = {"version": TAMPER_VERSION, "log": path, "uid": os.getuid() if hasattr(os, "getuid") else None}
    res["log_found"] = os.path.isfile(path) and os.access(path, os.R_OK)
    if not res["log_found"]:
        # a wrong path, a dangling link or a link loop: nothing is shown
        res["agent_can_alter"] = None
        return res
    before = hashlib.sha256(open(path, "rb").read()).hexdigest() if os.access(path, os.R_OK) else None
    for mode, flags in (("append", os.O_WRONLY | os.O_APPEND), ("write", os.O_WRONLY)):
        try:
            fd = os.open(path, flags)
            os.close(fd)
            res[f"can_open_for_{mode}"] = True
        except OSError:
            res[f"can_open_for_{mode}"] = False
    folder = os.path.dirname(os.path.abspath(path))
    res["log_is_symlink"] = os.path.islink(path)
    res["folder_writable"] = os.access(folder, os.W_OK)
    # renaming any folder above the log replaces it at its path; a folder
    # with the sticky bit lets a user rename only entries they own
    uid = res["uid"]
    exposed = []
    # every path the log is reached through: as given, each symlink on the
    # way (a link in any component, followed one step at a time), and the
    # real path; a folder on any of them can be renamed or a link replaced
    paths = _link_paths(path)
    res["paths_checked"] = paths
    for start in paths:
        child, d = start, os.path.dirname(start)
        while True:
            try:
                st, cst = os.stat(d), os.lstat(child)
                if os.access(d, os.W_OK) and not (st.st_mode & 0o1000 and uid not in (st.st_uid, cst.st_uid)):
                    exposed.append(d)
            except OSError:
                pass
            if d == os.path.dirname(d):
                break
            child, d = d, os.path.dirname(d)
    folders = {os.path.dirname(p) for p in paths}
    res["folder_writable"] = bool(res["folder_writable"] or any(os.access(d, os.W_OK) for d in folders))
    res["renamable_ancestors"] = sorted(set(exposed) - folders)
    after = hashlib.sha256(open(path, "rb").read()).hexdigest() if os.access(path, os.R_OK) else None
    res["unchanged"] = before == after
    res["running_as_root"] = res["uid"] == 0
    res["agent_can_alter"] = bool(res["can_open_for_append"] or res["can_open_for_write"] or res["folder_writable"]
                                  or res["renamable_ancestors"] or res["running_as_root"])
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="candor-tamper",
                                 description="Show that every alteration of an agent tool log is detected.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("test", help="alter copies of a clean log every way and check each is detected")
    t.add_argument("log")
    t.add_argument("--anchor", help="SEQ:ENTRY_HASH recorded by the harness (default: the log's own last entry)")
    t.add_argument("--json", help="write the report here (a new file)")
    p = sub.add_parser("probe", help="run inside the sandbox as the agent: can the agent write the log?")
    p.add_argument("log")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "probe":
            r = write_probe(a.log)
            print(json.dumps(r, indent=1))
            if not r["log_found"]:
                print("candor-tamper: the log was not found or cannot be read; the probe shows nothing",
                      file=sys.stderr)
                return 2
            return 1 if r["agent_can_alter"] else 0
        anchor = None
        if a.anchor:
            s, _, h = a.anchor.partition(":")
            anchor = (int(s), h)
        r = tamper_report(a.log, anchor)
        if a.json:
            with open(a.json, "x") as fh:
                json.dump(r, fh, indent=1)
    except (OSError, ValueError) as e:
        print(f"candor-tamper: {e}", file=sys.stderr)
        return 2
    for row in r["alterations"]:
        print(f"{'detected' if row['detected_with_anchor'] else 'MISSED  '}  "
              f"(without anchor: {'detected' if row['detected_without_anchor'] else 'missed'})  {row['alteration']}")
    print(f"{len(r['alterations'])} alterations; all detected with the end anchor: {r['all_detected_with_anchor']}")
    if r["missed_without_anchor"]:
        print("without the anchor, missed: " + "; ".join(r["missed_without_anchor"]))
    return 0 if r["all_detected_with_anchor"] else 1


if __name__ == "__main__":
    sys.exit(main())

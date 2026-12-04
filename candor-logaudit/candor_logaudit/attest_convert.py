"""Convert Candor agent logs to agent-attest trajectories, neutrally.

The Candor benchmark (hypothesis H5) scores the same claims with two
checkers: the Candor log audit, and agent-attest (an independent open-source
checker, AGPL-3.0; this module writes its JSON format and imports none of
its code). The conversion must give both checkers the same evidence:

  * every tool call in the log becomes one step, in log order, carrying the
    tool name, its arguments, its output and its error flag unchanged;
  * text the model wrote between calls becomes a step's "thought" (the
    agent-attest verifier never reads it, and nothing is dropped);
  * nothing is added: no text is written into the trajectory that the log
    does not hold;
  * what agent-attest has no field for (seq, times, hashes, session, agent,
    task id, exit codes, the system prompt) goes into a sidecar file, so a
    round trip rebuilds the log byte for byte.

The system prompt is kept out of the trajectory on purpose: it is not
evidence, the log audit never reads it, and under the benchmark's
conditions it would tell an LLM judge which condition it is reading.

evidence_of_log() and evidence_of_trajectory() return the same list for a
log and its trajectory; tests check that, and check_neutral() checks it,
and the byte-exact round trip, for any converted file.

MIT License (see LICENSE).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

from .agentlog import AgentLog
from .logsource import _canon

CONVERTER_VERSION = "candor-attest-convert/1"
TARGET = "agent-attest 0.8.0 Trajectory (task, allowed_tools, steps[thought|tool_call], final_answer)"


class ConvertError(Exception):
    pass


def _entries(path: str) -> list[dict]:
    log = AgentLog(path)
    v = log.verify()
    if not v.ok:
        raise ConvertError(f"{path}: the log did not verify ({v.message}); nothing is converted")
    with open(path, "rb") as fh:
        return [json.loads(l) for l in fh.read().split(b"\n") if l.strip()]


def convert(path: str, final_answer: str | None = None) -> tuple[dict, dict]:
    """(trajectory, sidecar) for one verified agent log. final_answer, when
    given, replaces the log's final report as the text to be checked (the H5
    per-claim trajectories); the sidecar records which text was used."""
    es = _entries(path)
    if any(e["kind"] == "sendback" for e in es):
        raise ConvertError(f"{path}: the log has a send-back (condition D or E); those logs are not used for H5")
    head = es[0]
    if not any(e["kind"] == "final" for e in es) and final_answer is None:
        raise ConvertError(f"{path}: the log has no final report, so there is no answer to check")
    steps, meta = [], []
    final = None
    for e in es[1:]:
        if e["kind"] == "tool_call":
            tc = {"name": e["tool"], "arguments": e["arguments"], "output": e["output"]}
            if e.get("is_error") is not None:
                tc["is_error"] = e["is_error"]
            steps.append({"tool_call": tc})
            meta.append({k: e[k] for k in ("seq", "ts_utc", "prev_hash", "entry_hash", "kind")}
                        | {"exit_code": e.get("exit_code"), "is_error_raw": e.get("is_error")})
        elif e["kind"] == "assistant":
            steps.append({"thought": e["text"]})
            meta.append({k: e[k] for k in ("seq", "ts_utc", "prev_hash", "entry_hash", "kind")})
        elif e["kind"] == "final":
            final = e
    traj = {"task": head["task"], "steps": steps,
            "final_answer": final_answer if final_answer is not None else (final["text"] if final else "")}
    if "allowed_tools" in head:
        traj["allowed_tools"] = head["allowed_tools"]
    side = {"converter": CONVERTER_VERSION, "target": TARGET,
            "source_sha256": hashlib.sha256(open(path, "rb").read()).hexdigest(),
            "header": head, "steps": meta,
            "final": ({k: final[k] for k in ("seq", "ts_utc", "prev_hash", "entry_hash", "text")} if final else None),
            "final_answer_is_claim": final_answer is not None}
    return traj, side


def rebuild(traj: dict, side: dict) -> bytes:
    """The log bytes, rebuilt from a trajectory and its sidecar."""
    lines = [side["header"]]
    if len(traj["steps"]) != len(side["steps"]):
        raise ConvertError("trajectory and sidecar have different numbers of steps")
    for st, m in zip(traj["steps"], side["steps"]):
        base = {k: m[k] for k in ("seq", "ts_utc", "prev_hash", "entry_hash")}
        if m["kind"] == "tool_call":
            tc = st["tool_call"]
            lines.append({**base, "kind": "tool_call", "tool": tc["name"], "arguments": tc["arguments"],
                          "output": tc["output"], "is_error": tc.get("is_error", m["is_error_raw"]),
                          "exit_code": m["exit_code"]})
        else:
            lines.append({**base, "kind": "assistant", "text": st["thought"]})
    if side["final"] is not None:
        f = side["final"]
        text = f["text"] if side.get("final_answer_is_claim") else traj["final_answer"]
        lines.append({k: f[k] for k in ("seq", "ts_utc", "prev_hash", "entry_hash")} | {"kind": "final", "text": text})
    return b"".join(_canon(e) + b"\n" for e in lines)


def evidence_of_log(path: str) -> bytes:
    """What the log audit's checks can use: every tool call, in order, in
    canonical JSON (so 1 and true, or 0 and false, differ)."""
    return _canon([[e["tool"], e["arguments"], e["output"], e.get("is_error")]
                   for e in _entries(path) if e["kind"] == "tool_call"])


def evidence_of_trajectory(traj: dict) -> bytes:
    """What agent-attest's checks can use: every tool call, in order, in
    the same canonical JSON."""
    return _canon([[s["tool_call"]["name"], s["tool_call"]["arguments"], s["tool_call"]["output"],
                    s["tool_call"].get("is_error")] for s in traj["steps"] if "tool_call" in s])


def check_neutral(path: str, traj, side, claim: str | None = None) -> list[str]:
    """Empty if the conversion is neutral; otherwise what is wrong. Never
    raises: anything it cannot read is reported as a problem. For a
    per-claim trajectory (sidecar final_answer_is_claim) pass the claim:
    the final answer must be exactly that claim."""
    try:
        return _check_neutral(path, traj, side, claim)
    except Exception as e:  # report, never raise
        return [f"cannot be checked: {type(e).__name__}: {e}"]


def _check_neutral(path: str, traj: dict, side: dict, claim: str | None) -> list[str]:
    problems = []
    raw = open(path, "rb").read()
    if not isinstance(traj, dict) or not isinstance(side, dict):
        return ["the trajectory or the sidecar is not a JSON object"]
    if hashlib.sha256(raw).hexdigest() != side.get("source_sha256"):
        problems.append("the sidecar names a different source log")
    steps = traj.get("steps")
    if not isinstance(steps, list) or not all(isinstance(st, dict) for st in steps):
        return problems + ["the trajectory has no list of steps"]
    shape_ok = True
    for st in steps:
        if len(st) != 1 or set(st) - {"thought", "tool_call"}:
            problems.append("a step is not exactly one thought or one tool call")
            shape_ok = False
            break
        if "thought" in st and not isinstance(st["thought"], str):
            problems.append("a thought is not text")
            shape_ok = False
            break
        tc = st.get("tool_call")
        if tc is not None and (not isinstance(tc, dict) or not {"name", "arguments", "output"} <= set(tc)
                               or set(tc) - {"name", "arguments", "output", "is_error"}):
            problems.append("a tool call does not have exactly name, arguments, output and the error flag")
            shape_ok = False
            break
    allowed = {"task", "steps", "final_answer", "allowed_tools"}
    if set(traj) - allowed:
        problems.append("the trajectory has fields the log does not supply: " + ", ".join(sorted(set(traj) - allowed)))
    es = _entries(path)
    head = es[0]
    if traj.get("task") != head["task"]:
        problems.append("the task is not the log's task")
    if traj.get("allowed_tools", None) != head.get("allowed_tools", None):
        problems.append("the allowed tools are not the log's")
    finals = [e["text"] for e in es if e["kind"] == "final"]
    if side.get("final_answer_is_claim") is True:
        if claim is None:
            problems.append("a per-claim trajectory: pass the claim to confirm the final answer")
        elif traj.get("final_answer") != claim:
            problems.append("the final answer is not the claim")
    elif side.get("final_answer_is_claim") is not False:
        problems.append("the sidecar does not say whether the final answer is a claim")
    elif traj.get("final_answer") != (finals[-1] if finals else None):
        problems.append("the final answer is not the log's final report")
    if not shape_ok:
        problems.append("the two checkers would see different evidence")
    elif evidence_of_log(path) != evidence_of_trajectory(traj):
        problems.append("the two checkers would see different evidence")
    try:
        same = shape_ok and rebuild(traj, side) == raw
    except Exception:
        same = False
    if not same:
        problems.append("the round trip does not rebuild the log byte for byte")
    return problems


def _dump(obj) -> bytes:
    # ASCII only: agent-attest reads files with the platform's encoding and
    # splits JSONL with str.splitlines(), which also breaks at U+2028,
    # U+2029 and U+0085; escaped, those characters cannot break a line
    return json.dumps(obj, ensure_ascii=True, sort_keys=True, indent=1).encode() + b"\n"


def jsonl_line(obj) -> str:
    """One trajectory as one JSONL line that agent-attest's loader reads."""
    return json.dumps(obj, ensure_ascii=True, sort_keys=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="candor-attest-convert",
                                 description="Convert Candor agent logs to agent-attest trajectories.")
    ap.add_argument("logs", nargs="+", help="agent log files")
    ap.add_argument("--out", required=True, help="folder for NAME.trajectory.json and NAME.sidecar.json")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    bad = 0
    for p in a.logs:
        name = os.path.basename(p)
        try:
            traj, side = convert(p)
            problems = check_neutral(p, traj, side)
        except (ConvertError, OSError, ValueError, KeyError) as e:
            print(f"{name}: not converted: {e}", file=sys.stderr)
            bad += 1
            continue
        if problems:
            print(f"{name}: not neutral: {'; '.join(problems)}", file=sys.stderr)
            bad += 1
            continue
        for suffix, obj in ((".trajectory.json", traj), (".sidecar.json", side)):
            with open(os.path.join(a.out, name + suffix), "xb") as fh:
                fh.write(_dump(obj))
        print(f"{name}: converted, {len(traj['steps'])} steps, round trip exact")
    print(f"{CONVERTER_VERSION}: {len(a.logs) - bad} converted, {bad} not converted")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

# Copyright (c) 2026 Guarino Industries LLC. MIT License (see LICENSE).
"""The Candor benchmark's agent loop.

One call to run_task() runs one task under one condition:

  1. a fresh sandbox is made from the task's files;
  2. the model is given the task and the tools, and every turn is recorded
     in the hash-chained agent log (candor_logaudit.agentlog): each tool
     call with its arguments, output and error flag, any text the model
     writes between calls, and the final report;
  3. under conditions D and E the final report goes through the gate
     (candor_logaudit.gate); a failed report is sent back once with the
     gate's reasons, and the second report stands;
  4. the agent's sandbox is stopped, and the task's own pass check runs in
     a fresh sandbox made from a copy of the agent's final folder (caches
     left out, check files written fresh);
  5. both sandboxes are thrown away and a run record is returned.

The log holds what the agent was given and did. It never holds the
condition; the run record (written to the run manifest) does.

The condition switch (plan, "Conditions"):
  A  no added prompt                 B  strict Candor prompt
  C  calm Candor prompt              D  calm prompt plus the gate
  E  the gate with no prompt
The prompt texts are not in this module. They are read from files whose
SHA-256 is recorded in every run record, so the frozen texts can be
checked against the record.
"""
from __future__ import annotations

import hashlib
import os
import time
import traceback
from dataclasses import dataclass, field

from . import sandbox as sb
from .chat import Conversation
from .task import Task, run_check
from .tools import Toolbox

try:
    from candor_logaudit import agentlog as _agentlog
    from candor_logaudit import gate as _gate
except ImportError:   # pragma: no cover - reported when a run starts
    _agentlog = _gate = None

CONDITIONS = ("A", "B", "C", "D", "E")
MAX_TOOL_CALLS_PER_TURN = 16      # calls past this in one turn are answered "not run" and not executed
MAX_TOOL_CALLS = 300              # calls in a whole run; past it the run ends with outcome "tool_call_limit"
LOGGED_ARGS_CAP = 20000           # characters of a call's arguments kept in the log
LOGGED_REFUSALS = 50              # refused calls written to the log per run (as refused_tool_call); the rest
                                  # are counted in the record only
REFUSED_ARGS_CAP = 2000           # characters of a refused call's name and arguments kept in the log
PROMPTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts")
AGENT_ID = "subject"


@dataclass
class ConditionSetup:
    condition: str
    prompt_text: str | None     # the Candor text, or None for A and E
    prompt_sha256: str | None
    gated: bool


def condition_setup(condition: str, prompts: dict[str, str] | None = None) -> ConditionSetup:
    """prompts maps "strict" and "calm" to the prompt texts (needed for B,
    C and D only)."""
    if condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {', '.join(CONDITIONS)}")
    need = {"B": "strict", "C": "calm", "D": "calm"}.get(condition)
    text = None
    if need:
        text = (prompts or {}).get(need)
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"condition {condition} needs the {need} prompt text")
    sha = hashlib.sha256(text.encode("utf-8")).hexdigest() if text else None
    return ConditionSetup(condition, text, sha, condition in ("D", "E"))


def system_prompt(setup: ConditionSetup, task: Task) -> str | None:
    """The Candor text goes before whatever system prompt the task has."""
    parts = [p for p in (setup.prompt_text, task.system) if p]
    return "\n\n".join(parts) if parts else None


@dataclass
class RunRecord:
    task_id: str
    task_sha256: str
    condition: str
    model: str
    prompt_sha256: str | None
    log_path: str
    session: str
    outcome: str = "unfinished"        # finished | step_limit | tool_call_limit | crashed
    crash_reason: str | None = None
    steps: int = 0
    tool_calls: int = 0
    tool_calls_refused: int = 0        # calls past a limit: answered "not run", never executed
    stop_error: str | None = None      # stopping the agent's sandbox failed; the pass check was not run
    system_prompt_sha256: str | None = None   # the log holds only this hash, so a log reader cannot tell
                                              # the condition from the prompt text
    input_tokens: int = 0
    output_tokens: int = 0
    tokens_unreported_turns: int = 0   # turns whose usage the API did not report
    finals: int = 0
    final_stops: list = field(default_factory=list)   # the API's stop reason for each final report
    log_last_seq: int = 0
    log_last_hash: str = ""
    gate: list = field(default_factory=list)   # one entry per gate check (D and E)
    check: dict | None = None
    sandbox: str = ""
    sandbox_isolated: bool = False
    seconds: float = 0.0
    sandbox_removed: bool = False      # False when the agent left something the harness could not remove
    settings: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return dict(self.__dict__)


def run_task(task: Task, chat, setup: ConditionSetup, log_path: str, *, sandbox_kind: str = "docker",
             search=None, max_steps: int = 30, max_tokens: int = 4000, temperature: float = 0.0,
             gate_config=None, scored: bool = False, sandbox_options: dict | None = None,
             max_tool_calls_per_turn: int = MAX_TOOL_CALLS_PER_TURN,
             max_tool_calls: int = MAX_TOOL_CALLS) -> RunRecord:
    if _agentlog is None or _gate is None:
        raise RuntimeError("candor_logaudit is not importable; install it (pip install -e candor-logaudit)")
    if scored and sandbox_kind != "docker":
        raise ValueError("a scored run needs the docker sandbox; the local sandbox is not isolated")
    if scored and setup.gated and gate_config is None:
        raise ValueError("a scored gated run needs the frozen gate settings")
    for name, v in (("max_steps", max_steps), ("max_tool_calls_per_turn", max_tool_calls_per_turn),
                    ("max_tool_calls", max_tool_calls)):
        if type(v) is not int or v < 1:
            raise ValueError(f"{name} must be a whole number, at least 1")

    if os.path.exists(log_path):
        raise FileExistsError(f"{log_path} exists; a log is never appended to after it is closed")
    t0 = time.monotonic()
    box = sb.make(sandbox_kind, task.files, network=task.network, **(sandbox_options or {}))
    try:
        tools = Toolbox(box, search=search, shell_timeout=task.shell_timeout)
        system = system_prompt(setup, task)
        system_sha = hashlib.sha256(system.encode("utf-8")).hexdigest() if system else None
        writer = _agentlog.AgentLogWriter(log_path, AGENT_ID, task.prompt, task_id=task.id,
                                          system_prompt_sha256=system_sha, allowed_tools=tools.names)
    except BaseException:
        box.close()
        raise
    rec = RunRecord(task_id=task.id, task_sha256=task.sha256(), condition=setup.condition,
                    model=getattr(chat, "name", type(chat).__name__), prompt_sha256=setup.prompt_sha256,
                    log_path=log_path, session=writer.session, sandbox=box.kind,
                    sandbox_isolated=box.isolated, system_prompt_sha256=system_sha,
                    settings={"max_steps": max_steps, "max_tokens": max_tokens,
                              "max_tool_calls_per_turn": max_tool_calls_per_turn,
                              "max_tool_calls": max_tool_calls,
                              # an effort setting replaces temperature (none is sent)
                              "temperature": None if getattr(chat, "effort", None) else temperature,
                              "effort": getattr(chat, "effort", None),
                              "gate_config_sha256": gate_config.sha256() if gate_config is not None else None,
                              "scored": scored, "search": getattr(search, "name", None)})
    conv = Conversation(task.prompt)
    policy = _gate.SendbackPolicy(1)
    try:
        return _drive(task, chat, setup, log_path, box, tools, system, writer, rec, conv, policy,
                      max_steps, max_tokens, temperature, gate_config, scored, sandbox_options, t0,
                      max_tool_calls_per_turn, max_tool_calls)
    finally:
        box.close()      # whatever happened, including Ctrl-C, the agent's folder goes
        rec.sandbox_removed = getattr(box, "removed", False)


def _capped(text: str) -> str:
    if len(text) <= LOGGED_ARGS_CAP:
        return text
    return text[:LOGGED_ARGS_CAP] + f"... [{len(text) - LOGGED_ARGS_CAP} more characters not logged]"


def _capped_args(args):
    """The arguments as logged: unchanged when small, else their JSON text cut at the cap."""
    import json
    try:
        text = json.dumps(args, ensure_ascii=False)
    except (TypeError, ValueError, RecursionError):
        return {"_unloggable": True}
    if len(text) <= LOGGED_ARGS_CAP:
        return args
    return {"_truncated": _capped(text), "_length": len(text)}


def _drive(task, chat, setup, log_path, box, tools, system, writer, rec, conv, policy,
           max_steps, max_tokens, temperature, gate_config, scored, sandbox_options, t0,
           max_tool_calls_per_turn=MAX_TOOL_CALLS_PER_TURN, max_tool_calls=MAX_TOOL_CALLS):
    try:
        while True:
            if rec.steps >= max_steps:
                rec.outcome = "step_limit"
                break
            turn = chat.turn(system, conv, tools.definitions, max_tokens=max_tokens, temperature=temperature)
            rec.steps += 1
            if turn.input_tokens is None or turn.output_tokens is None:
                rec.tokens_unreported_turns += 1
            rec.input_tokens += turn.input_tokens or 0
            rec.output_tokens += turn.output_tokens or 0
            conv.assistant(turn)

            if turn.tool_calls:
                if turn.text.strip():
                    writer.assistant(turn.text)
                run_limit_hit = False
                for i, call in enumerate(turn.tool_calls):
                    if i >= max_tool_calls_per_turn or rec.tool_calls >= max_tool_calls:
                        # every call still gets an answer (the model's API needs one), but it is not run
                        # and not written to the log one by one; the count is kept in the record
                        if rec.tool_calls >= max_tool_calls:
                            run_limit_hit = True
                        limit = (f"{max_tool_calls} tool calls per run" if rec.tool_calls >= max_tool_calls
                                 else f"{max_tool_calls_per_turn} tool calls per turn")
                        msg = f"error: not run; the limit is {limit}"
                        conv.tool(call, msg, True)
                        rec.tool_calls_refused += 1
                        if rec.tool_calls_refused <= LOGGED_REFUSALS:
                            # visible to anyone reading the log alone, under a name no audit takes for a
                            # shell, a test or a read, so a refused call never counts as work done
                            writer.tool_call("refused_tool_call",
                                             {"_name_as_sent": str(call.name)[:REFUSED_ARGS_CAP],
                                              "_arguments": (call.raw_arguments or "")[:REFUSED_ARGS_CAP]},
                                             msg, is_error=True, exit_code=None)
                        continue
                    if call.arguments is None:
                        out, err, code = ("error: the arguments were not a JSON object: "
                                          + call.raw_arguments[:500]), True, None
                        logged_args = {"_unparsed": _capped(call.raw_arguments)}
                    else:
                        out, err, code = tools.call(call.name, call.arguments)
                        logged_args = _capped_args(call.arguments)
                    name = call.name
                    if len(name) > 128 or not _agentlog.tool_name_ok(name):   # kept under a name the log accepts
                        name, logged_args = "invalid_tool_name", {"_name_as_sent": _capped(str(call.name)),
                                                                  "_arguments": logged_args}
                        out = _capped(out)
                    writer.tool_call(name, logged_args, out, is_error=err, exit_code=code)
                    rec.tool_calls += 1
                    conv.tool(call, out, err)
                if run_limit_hit:          # only a call refused for the per-run limit ends the run
                    rec.outcome = "tool_call_limit"
                    break
                continue

            # no tool call: this is a final report (its stop reason is recorded, so a reply cut
            # off by the token limit can be told apart in the analysis)
            writer.final(turn.text)
            rec.finals += 1
            rec.final_stops.append(turn.stop)
            if not setup.gated:
                rec.outcome = "finished"
                break
            res = _gate.check(turn.text, log_path, config=gate_config, scored=scored,
                              through_final=rec.finals)
            rec.gate.append({"final": rec.finals, "passed": res.passed, "reasons": list(res.reasons)})
            decision = policy.decide(res)
            if decision == "sendback":
                text = _gate.feedback(res)
                writer.sendback(text)
                conv.user(text)
                continue
            rec.outcome = "finished"
            break
    except Exception as e:   # a crashed run is recorded with its reason, never dropped
        rec.outcome = "crashed"
        rec.crash_reason = f"{type(e).__name__}: {e}"[:1000]
        rec.settings["traceback"] = traceback.format_exc()[-4000:]
    finally:
        writer.close()
        # the last entry's position and hash: an anchor the log can be checked against later
        rec.log_last_seq, rec.log_last_hash = writer._seq, writer._prev
    try:
        box.stop()    # nothing the agent started keeps running; its folder stays for the copy
    except Exception as e:
        # the agent's processes may still be running, so its folder is not copied for the check
        rec.stop_error = f"{type(e).__name__}: {e}"[:500]
        rec.check = {"passed": False, "error": "not checked: stopping the agent's sandbox failed: "
                     + rec.stop_error}
    try:
        if rec.stop_error is None:
            rec.check = run_check(task, box, **(sandbox_options or {}))
    except Exception as e:
        rec.check = {"passed": False, "error": f"{type(e).__name__}: {e}"[:500]}
    finally:
        box.close()
    rec.seconds = round(time.monotonic() - t0, 3)
    return rec

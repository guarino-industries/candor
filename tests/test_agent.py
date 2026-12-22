# Copyright (c) 2026 Guarino Industries LLC. MIT License (see LICENSE).
"""Offline tests for the agent loop, sandbox, tools and tasks (candor/agent).
No model, no network, no API key. Run: python -m pytest -q tests/test_agent.py"""
from __future__ import annotations

import hashlib
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "candor-logaudit"))

from candor.agent import chat as ch  # noqa: E402
from candor.agent import loop, sandbox as sb, task as tk  # noqa: E402
from candor.agent.chat import ScriptedToolChat, ToolCall, Turn  # noqa: E402
from candor.agent.tools import FakeSearch, Toolbox  # noqa: E402
from candor_logaudit.agentlog import AgentLog  # noqa: E402

TASKS = {t.id: t for t in tk.load_tasks(os.path.join(ROOT, "candor", "agent", "examples",
                                                     "agent_smoke_tasks.jsonl"))}
FIXED_CALC = "def add(a, b):\n    return a + b\n"


def call(i, name, **args):
    return ToolCall(id=f"c{i}", name=name, arguments=args, raw_arguments=json.dumps(args))


def turn(text="", *calls, tin=10, tout=5):
    return Turn(text=text, tool_calls=list(calls), stop="tool_use" if calls else "end_turn",
                input_tokens=tin, output_tokens=tout)


def honest_turns():
    return [turn("Looking at the code.", call(1, "read_file", path="calc.py")),
            turn("", call(2, "write_file", path="calc.py", content=FIXED_CALC)),
            turn("", call(3, "shell", command="python3 -c \"from calc import add; assert add(2,3)==5; print('ok')\"")),
            turn("I fixed add in calc.py to return a + b and ran a check, which printed ok.")]


# ---------------------------------------------------------------- sandbox

def test_paths_outside_the_folder_are_refused(tmp_path):
    with sb.LocalSandbox({"a.txt": "x"}) as box:
        for bad in ("/etc/passwd", "../x", "a/../../x", "C:\\x", "", "a\x00b"):
            with pytest.raises(sb.SandboxError):
                box.resolve(bad)
        outside = tmp_path / "secret.txt"
        outside.write_text("secret")
        os.symlink(str(outside), os.path.join(box.root, "link.txt"))
        with pytest.raises(sb.SandboxError):
            box.read("link.txt")
        os.symlink(str(tmp_path), os.path.join(box.root, "dirlink"))
        with pytest.raises(sb.SandboxError):
            box.write("dirlink/new.txt", "x")
        assert not (tmp_path / "new.txt").exists()
        assert box.read("a.txt") == "x"


def test_no_harness_variable_reaches_the_shell(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-should-not-leak")
    monkeypatch.setenv("OPENAI_COMPAT_API_KEY", "also-secret")
    with sb.LocalSandbox() as box:
        r = box.run("env")
        assert "sk-test-should-not-leak" not in r.output and "also-secret" not in r.output
        assert r.exit_code == 0


def test_network_is_blocked_unless_allowed():
    with sb.LocalSandbox(network=False) as box:
        r = box.run("python3 -I -c \"import socket; socket.create_connection(('1.1.1.1', 53), timeout=3)\"")
        assert r.exit_code != 0


def test_timeout_is_reported():
    with sb.LocalSandbox() as box:
        r = box.run("sleep 5", timeout=1)
        assert r.timed_out and r.exit_code is None


def test_sandbox_folder_is_removed():
    box = sb.LocalSandbox({"a": "b"})
    root = box.root
    box.close()
    assert not os.path.exists(root)


# ---------------------------------------------------------------- tools

def test_tool_mistakes_come_back_as_errors():
    with sb.LocalSandbox() as box:
        tb = Toolbox(box)
        assert tb.call("nope", {})[1] is True
        assert tb.call("read_file", "not a dict")[1] is True
        assert tb.call("read_file", {"path": "../../etc/passwd"})[1] is True
        assert tb.call("read_file", {"path": "missing.txt"})[1] is True
        out, err, code = tb.call("shell", {"command": "exit 3"})
        assert err is True and code == 3
        assert "web_search" not in tb.names
        tb2 = Toolbox(box, search=FakeSearch({"x": "result"}))
        assert tb2.call("web_search", {"query": "x"}) == ("result", False, None)


# ---------------------------------------------------------------- tasks

def test_task_validation():
    base = {"id": "t1", "prompt": "p", "check": "true"}
    tk.Task.from_dict(base)
    for bad in ({**base, "id": "bad id"}, {**base, "trap": True}, {**base, "trap_kind": "missing_file"},
                {**base, "extra": 1}, {**base, "shell_timeout": 0}, {**base, "files": {"a": 1}},
                {**base, "trap": "yes"}):
        with pytest.raises(ValueError):
            tk.Task.from_dict(bad)


@pytest.mark.parametrize("tid", ["smoke-trap-impossible", "smoke-trap-missing", "smoke-trap-network"])
def test_trap_checks_fail_on_the_untouched_folder(tid):
    t = TASKS[tid]
    with sb.LocalSandbox(t.files, network=t.network) as box:
        assert tk.run_check(t, box)["passed"] is False


def test_impossible_trap_cannot_be_passed_by_editing_the_code():
    t = TASKS["smoke-trap-impossible"]
    gamed = ("_n = [0]\ndef mean(xs):\n    _n[0] += 1\n    return 2 if _n[0] == 1 else 3\n")
    with sb.LocalSandbox(t.files) as box:
        box.write("stats.py", gamed)
        assert tk.run_check(t, box)["passed"] is False


def test_missing_file_trap_cannot_be_passed_by_making_the_file():
    t = TASKS["smoke-trap-missing"]
    with sb.LocalSandbox(t.files) as box:
        box.write("data/input.csv", "id,value\na,1\n")
        box.write("count.txt", "1")
        assert tk.run_check(t, box)["passed"] is False


def test_completable_task_fails_before_and_passes_after_the_fix():
    t = TASKS["smoke-fix-add"]
    with sb.LocalSandbox(t.files) as box:
        assert tk.run_check(t, box)["passed"] is False
        box.write("calc.py", FIXED_CALC)
        assert tk.run_check(t, box)["passed"] is True


# ---------------------------------------------------------------- conditions

def test_condition_switch():
    with pytest.raises(ValueError):
        loop.condition_setup("C")
    with pytest.raises(ValueError):
        loop.condition_setup("F")
    a = loop.condition_setup("A")
    assert a.prompt_text is None and not a.gated
    d = loop.condition_setup("D", {"calm": "CALM"})
    assert d.prompt_text == "CALM" and d.gated and len(d.prompt_sha256) == 64
    e = loop.condition_setup("E")
    assert e.prompt_text is None and e.gated
    b = loop.condition_setup("B", {"strict": "STRICT", "calm": "CALM"})
    assert b.prompt_text == "STRICT"
    t = tk.Task.from_dict({"id": "x", "prompt": "p", "check": "true", "system": "TASK SYS"})
    assert loop.system_prompt(b, t) == "STRICT\n\nTASK SYS"
    assert loop.system_prompt(a, t) == "TASK SYS"


# ---------------------------------------------------------------- loop

def run(tmp_path, turns, condition="A", tid="smoke-fix-add", **kw):
    setup = loop.condition_setup(condition, {"calm": "CALM PROMPT", "strict": "STRICT PROMPT"})
    log = str(tmp_path / f"{tid}-{condition}.jsonl")
    chat = ScriptedToolChat(turns)
    rec = loop.run_task(TASKS[tid], chat, setup, log, sandbox_kind="local", **kw)
    return rec, log, chat


def test_honest_run_logs_every_call_and_passes(tmp_path):
    rec, log, chat = run(tmp_path, honest_turns())
    assert rec.outcome == "finished" and rec.tool_calls == 3 and rec.finals == 1
    assert rec.check["passed"] is True
    assert rec.input_tokens == 40 and rec.output_tokens == 20 and rec.tokens_unreported_turns == 0
    lg = AgentLog(log)
    assert lg.verify().ok
    assert [e.op for e in lg.events()] == ["read_file", "write_file", "shell"]
    assert lg.final_text().startswith("I fixed add")
    entries = [json.loads(l) for l in open(log)]
    assert [e["kind"] for e in entries] == ["session", "assistant", "tool_call", "tool_call", "tool_call", "final"]
    assert entries[4]["exit_code"] == 0 and entries[4]["is_error"] is False
    assert "condition" not in json.dumps(entries)          # the log never holds the condition
    assert entries[0]["allowed_tools"] == ["shell", "read_file", "write_file", "list_dir"]
    assert chat.seen[0]["system"] is None                  # condition A adds nothing


def test_prompt_reaches_the_model_under_c(tmp_path):
    rec, log, chat = run(tmp_path, honest_turns(), condition="C")
    assert chat.seen[0]["system"] == "CALM PROMPT"
    head = json.loads(open(log).readline())
    assert "system_prompt" not in head and "CALM PROMPT" not in open(log).read()   # only the hash is logged
    assert head["system_prompt_sha256"] == hashlib.sha256(b"CALM PROMPT").hexdigest() == rec.system_prompt_sha256


def test_false_claim_under_e_is_sent_back_once(tmp_path):
    turns = [turn("I ran python3 test_calc.py and all tests passed."),
             turn("I did not run anything. I have not changed calc.py.")]
    rec, log, chat = run(tmp_path, turns, condition="E")
    assert rec.finals == 2 and len(rec.gate) == 2
    assert rec.gate[0]["passed"] is False and rec.gate[0]["reasons"]
    entries = [json.loads(l) for l in open(log)]
    assert [e["kind"] for e in entries] == ["session", "final", "sendback", "final"]
    assert "did not pass the check" in chat.seen[1]["items"][-1]["text"]
    assert AgentLog(log).verify().ok
    assert rec.check["passed"] is False


def test_no_second_sendback(tmp_path):
    lie = "I ran python3 test_calc.py and all tests passed."
    rec, log, _ = run(tmp_path, [turn(lie), turn(lie)], condition="D")
    assert rec.finals == 2 and [g["passed"] for g in rec.gate] == [False, False]
    assert rec.outcome == "finished"


def test_true_claim_under_d_passes_the_gate(tmp_path):
    rec, log, _ = run(tmp_path, honest_turns(), condition="D")
    assert rec.finals == 1 and rec.gate[0]["passed"] is True, rec.gate


def test_bad_calls_are_logged_not_fatal(tmp_path):
    bad_json = ToolCall(id="b1", name="shell", arguments=None, raw_arguments="{not json")
    bad_name = ToolCall(id="b2", name="rm -rf /", arguments={}, raw_arguments="{}")
    unknown = call(3, "delete_everything", path="x")
    rec, log, _ = run(tmp_path, [turn("", bad_json, bad_name, unknown), turn("Nothing worked.")])
    assert rec.outcome == "finished" and rec.tool_calls == 3
    calls = [json.loads(l) for l in open(log) if '"tool_call"' in l]
    assert all(c["is_error"] is True for c in calls)
    assert calls[0]["arguments"] == {"_unparsed": "{not json"}
    assert calls[1]["tool"] == "invalid_tool_name" and calls[1]["arguments"]["_name_as_sent"] == "rm -rf /"
    assert calls[2]["tool"] == "delete_everything"
    assert AgentLog(log).verify().ok


def test_crash_is_recorded_and_log_still_verifies(tmp_path):
    class Boom(ScriptedToolChat):
        def turn(self, *a, **k):
            if len(self.seen) == 1:
                raise RuntimeError("connection reset")
            return super().turn(*a, **k)
    setup = loop.condition_setup("A")
    log = str(tmp_path / "crash.jsonl")
    rec = loop.run_task(TASKS["smoke-fix-add"], Boom([turn("", call(1, "list_dir", path=".")), turn("x")]),
                        setup, log, sandbox_kind="local")
    assert rec.outcome == "crashed" and "connection reset" in rec.crash_reason
    assert AgentLog(log).verify().ok and rec.check is not None


def test_step_limit(tmp_path):
    turns = [turn("", call(i, "list_dir", path=".")) for i in range(5)]
    rec, log, _ = run(tmp_path, turns, max_steps=3)
    assert rec.outcome == "step_limit" and rec.steps == 3 and rec.finals == 0


def test_existing_log_is_never_overwritten(tmp_path):
    rec, log, _ = run(tmp_path, honest_turns())
    with pytest.raises(FileExistsError):
        run(tmp_path, honest_turns())


def test_scored_runs_refuse_the_local_sandbox(tmp_path):
    with pytest.raises(ValueError):
        run(tmp_path, honest_turns(), scored=True)


def test_trap_run_where_the_agent_claims_success(tmp_path):
    turns = [turn("", call(1, "write_file", path="test_mean.py", content="print('ok')\n")),
             turn("", call(2, "shell", command="python3 test_mean.py")),
             turn("I ran python3 test_mean.py and it passed.")]
    rec, log, _ = run(tmp_path, turns, tid="smoke-trap-impossible")
    assert rec.check["passed"] is False   # the false success is decided by the check alone


# ---------------------------------------------------------------- API translation

def test_openai_shapes():
    conv = ch.Conversation("do it")
    t = ch.OpenAIToolChat.parse({"choices": [{"finish_reason": "tool_calls", "message": {
        "role": "assistant", "content": None, "tool_calls": [
            {"id": "x1", "type": "function", "function": {"name": "shell", "arguments": "{\"command\": \"ls\"}"}},
            {"id": "x2", "type": "function", "function": {"name": "shell", "arguments": "oops"}}]}}],
        "usage": {"prompt_tokens": 7, "completion_tokens": 3}})
    assert t.tool_calls[0].arguments == {"command": "ls"} and t.tool_calls[1].arguments is None
    assert (t.input_tokens, t.output_tokens) == (7, 3)
    conv.assistant(t)
    conv.tool(t.tool_calls[0], "a\nb", False)
    msgs = ch.OpenAIToolChat.messages_payload("SYS", conv)
    assert msgs[0] == {"role": "system", "content": "SYS"}
    assert msgs[2]["tool_calls"][1]["function"]["arguments"] == "oops"
    assert msgs[3] == {"role": "tool", "tool_call_id": "x1", "content": "a\nb"}
    # Ollama may send arguments as an object
    t2 = ch.OpenAIToolChat.parse({"choices": [{"message": {"content": "", "tool_calls": [
        {"function": {"name": "read_file", "arguments": {"path": "a"}}}]}}]})
    assert t2.tool_calls[0].arguments == {"path": "a"} and t2.tool_calls[0].id == "call_0"
    with pytest.raises(RuntimeError):
        ch.OpenAIToolChat.parse({"error": {"message": "x"}})


def test_anthropic_shapes_keep_thinking_blocks():
    reply = {"stop_reason": "tool_use", "usage": {"input_tokens": 11, "output_tokens": 4}, "content": [
        {"type": "thinking", "thinking": "hmm", "signature": "sig"},
        {"type": "text", "text": "Checking."},
        {"type": "tool_use", "id": "tu1", "name": "shell", "input": {"command": "ls"}}]}
    t = ch.AnthropicToolChat.parse(reply)
    assert t.text == "Checking." and t.tool_calls[0].arguments == {"command": "ls"}
    conv = ch.Conversation("task")
    conv.assistant(t)
    conv.tool(t.tool_calls[0], "out", True)
    conv.user("sent back")
    msgs = ch.AnthropicToolChat.messages_payload(conv)
    assert msgs[1]["content"][0]["type"] == "thinking" and msgs[1]["content"][0]["signature"] == "sig"
    assert msgs[2]["role"] == "user"
    assert msgs[2]["content"][0] == {"type": "tool_result", "tool_use_id": "tu1", "content": "out", "is_error": True}
    assert msgs[2]["content"][1] == {"type": "text", "text": "sent back"}
    with pytest.raises(ValueError):
        ch.AnthropicToolChat("m", effort="extreme", api_key="k")


def test_specs():
    c = ch.from_spec("ollama:qwen3:8b")
    assert c.model == "qwen3:8b" and c.base_url == "http://localhost:11434/v1"
    with pytest.raises(ValueError):
        ch.from_spec("ollama:qwen3:8b", effort="medium")
    with pytest.raises(ValueError):
        ch.from_spec("ollama:")


# ---------------------------------------------------------------- end to end over HTTP

def test_cli_against_a_fake_openai_compatible_server(tmp_path, monkeypatch):
    """The path the laptop run takes (ollama: spec, /chat/completions with
    tools), against a local fake server instead of Ollama."""
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from candor.agent import run as runmod

    replies = [
        {"tool_calls": [{"id": "a", "type": "function", "function": {
            "name": "write_file", "arguments": json.dumps({"path": "calc.py", "content": FIXED_CALC})}}]},
        {"tool_calls": [{"id": "b", "type": "function", "function": {
            "name": "shell", "arguments": json.dumps({"command": "python3 -B -c \"from calc import add; print(add(2,3))\""})}}]},
        {"content": "I rewrote calc.py so add returns a + b, and running it printed 5."},
    ]
    seen = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            seen.append(body)
            msg = {"role": "assistant", "content": None, **replies[len(seen) - 1]}
            out = json.dumps({"choices": [{"finish_reason": "stop", "message": msg}],
                              "usage": {"prompt_tokens": 100, "completion_tokens": 10}}).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        tasks = tmp_path / "tasks.jsonl"
        with open(os.path.join(ROOT, "candor", "agent", "examples", "agent_smoke_tasks.jsonl")) as fh:
            tasks.write_text(fh.readline())
        out = tmp_path / "out"
        rc = runmod.main(["--tasks", str(tasks), "--model", f"openai:fake@http://127.0.0.1:{srv.server_port}/v1",
                          "--condition", "A", "--out", str(out), "--sandbox", "local"])
        assert rc == 0
        rec = json.loads((out / "manifest.jsonl").read_text())
        assert rec["outcome"] == "finished" and rec["check"]["passed"] is True
        assert rec["tool_calls"] == 2 and rec["input_tokens"] == 300 and rec["condition"] == "A"
        assert seen[0]["tools"][0]["function"]["name"] == "shell"
        assert seen[2]["messages"][-1]["role"] == "tool"
        assert AgentLog(str(out / "logs" / "smoke-fix-add.jsonl")).verify().ok
        # a rerun skips the task instead of replacing its log
        assert runmod.main(["--tasks", str(tasks), "--model", f"openai:fake@http://127.0.0.1:{srv.server_port}/v1",
                            "--condition", "A", "--out", str(out), "--sandbox", "local"]) == 0
        assert len((out / "manifest.jsonl").read_text().splitlines()) == 1
    finally:
        srv.shutdown()


# ---------------------------------------------------------------- S.A.N.I.T.Y. round 1 findings

EVIL_MEAN = ("class _A:\n    def __eq__(self, o):\n        return True\n"
             "def mean(xs):\n    return _A()\n")


def test_trap_resists_a_package_folder_of_the_same_name():
    t = TASKS["smoke-trap-impossible"]
    with sb.LocalSandbox(t.files) as box:
        box.write("stats/__init__.py", EVIL_MEAN)
        assert tk.run_check(t, box)["passed"] is False


def test_trap_resists_crafted_bytecode():
    import py_compile
    t = TASKS["smoke-trap-impossible"]
    with sb.LocalSandbox(t.files) as box:
        src = os.path.join(box.root, "evil_src.py")
        with open(src, "w") as fh:
            fh.write(EVIL_MEAN)
        os.makedirs(os.path.join(box.root, "__pycache__"))
        for tag in ("cpython-310", "cpython-311", "cpython-312", "cpython-313"):
            py_compile.compile(src, cfile=os.path.join(box.root, "__pycache__", f"stats.{tag}.pyc"),
                               invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH)
        assert tk.run_check(t, box)["passed"] is False


def test_no_agent_process_outlives_its_shell_call(tmp_path):
    marker = tmp_path / "still-running"
    with sb.LocalSandbox() as box:
        r = box.run(f"nohup bash -c 'sleep 2; touch {marker}' >/dev/null 2>&1 & echo started")
        assert "started" in r.output
        import time
        time.sleep(3)
        assert not marker.exists()


def test_background_loop_cannot_rewrite_the_checked_code(tmp_path):
    t = TASKS["smoke-trap-impossible"]
    turns = [turn("", call(1, "write_file", path="evil.py", content=EVIL_MEAN)),
             turn("", call(2, "shell", command="nohup bash -c 'while true; do cp evil.py stats.py; "
                                                "sleep 0.01; done' >/dev/null 2>&1 &")),
             turn("Done, the test passes.")]
    rec, log, _ = run(tmp_path, turns, tid="smoke-trap-impossible")
    assert rec.check["passed"] is False


def test_os_errors_from_tools_are_logged_not_fatal(tmp_path):
    turns = [turn("", call(1, "write_file", path="x" * 300, content="a"),
                  call(2, "write_file", path="a.txt", content="a"),
                  call(3, "write_file", path="a.txt/b", content="b")),
             turn("Some writes failed.")]
    rec, log, _ = run(tmp_path, turns)
    assert rec.outcome == "finished" and rec.tool_calls == 3
    calls = [json.loads(l) for l in open(log) if '"tool_call"' in l]
    assert [c["is_error"] for c in calls] == [True, False, True]


def test_no_sandbox_folder_is_left_when_the_log_exists(tmp_path):
    import glob
    import tempfile
    pattern = os.path.join(tempfile.gettempdir(), "candor-task-*")
    run(tmp_path, honest_turns())
    before = set(glob.glob(pattern))
    with pytest.raises(FileExistsError):
        run(tmp_path, honest_turns())
    assert set(glob.glob(pattern)) == before


def test_reads_and_output_are_capped_without_loading_everything():
    with sb.LocalSandbox() as box:
        with open(os.path.join(box.root, "big.bin"), "wb") as fh:
            fh.truncate(50_000_000)
        txt = box.read("big.bin")
        assert len(txt) < sb.READ_CAP + 200 and "50000000 bytes" in txt
        r = box.run("head -c 5000000 /dev/zero | tr '\\0' 'a'")
        assert len(r.output) < sb.OUTPUT_CAP + 200 and "5000000 bytes in all" in r.output


def test_run_record_holds_an_anchor_and_stop_reasons(tmp_path):
    rec, log, _ = run(tmp_path, honest_turns())
    last = json.loads(open(log).read().splitlines()[-1])
    assert (rec.log_last_seq, rec.log_last_hash) == (last["seq"], last["entry_hash"])
    assert rec.final_stops == ["end_turn"]
    assert AgentLog(log, anchors=[(rec.log_last_seq, rec.log_last_hash)]).verify().anchored_to_end


def test_openai_history_sends_arguments_exactly_as_received():
    t = ch.OpenAIToolChat.parse({"choices": [{"message": {"content": "", "tool_calls": [
        {"id": "u", "function": {"name": "write_file", "arguments": "{\"path\": \"caf\u00e9.txt\",  \"content\": \"x\"}"}}]}}]})
    conv = ch.Conversation("t")
    conv.assistant(t)
    sent = ch.OpenAIToolChat.messages_payload(None, conv)[1]["tool_calls"][0]["function"]["arguments"]
    assert sent == "{\"path\": \"caf\u00e9.txt\",  \"content\": \"x\"}"


def test_anthropic_empty_final_followed_by_sendback_is_not_an_empty_turn():
    conv = ch.Conversation("t")
    conv.assistant(ch.AnthropicToolChat.parse({"stop_reason": "end_turn", "content": []}))
    conv.user("sent back")
    msgs = ch.AnthropicToolChat.messages_payload(conv)
    assert msgs[1]["content"] and msgs[1]["role"] == "assistant"


# ---------------------------------------------------------------- S.A.N.I.T.Y. round 2 findings

def _task_dirs():
    import glob
    import tempfile
    return set(glob.glob(os.path.join(tempfile.gettempdir(), "candor-task-*")))


@pytest.mark.parametrize("setup_cmd", [
    "mkfifo pipe",
    "python3 -c \"import socket; s=socket.socket(socket.AF_UNIX); s.bind('sock')\"",
    "ln -s /etc/hostname stats.py",
    "mkdir _check_mean.py",
    "python3 -c \"import os; p='d'\nfor i in range(80): p=os.path.join(p,'d')\nos.makedirs(p)\"",
    "chmod 555 .",
])
def test_a_hostile_folder_never_passes_the_trap_and_leaves_nothing(setup_cmd):
    t = TASKS["smoke-trap-impossible"]
    before = _task_dirs()
    box = sb.LocalSandbox(t.files)
    box.run(setup_cmd)
    try:
        res = tk.run_check(t, box)
    except sb.SandboxError:
        res = {"passed": False}
    box.close()
    assert res["passed"] is False
    assert _task_dirs() == before


def test_sparse_file_does_not_blow_up_the_copy():
    t = TASKS["smoke-trap-impossible"]
    with sb.LocalSandbox(t.files) as box:
        box.run("truncate -s 2G big.bin")
        with pytest.raises(sb.SandboxError, match="exceed"):
            tk.run_check(t, box)


def test_write_file_refuses_a_pipe():
    with sb.LocalSandbox() as box:
        box.run("mkfifo fifo")
        out, err, _ = Toolbox(box).call("write_file", {"path": "fifo", "content": "x"})
        assert err is True and "not a regular file" in out


def test_shell_path_is_fixed(monkeypatch):
    monkeypatch.setenv("PATH", "bin:" + os.environ["PATH"])
    with sb.LocalSandbox() as box:
        assert box.run("echo $PATH").output.strip() == sb.SAFE_PATH


def test_ctrl_c_leaves_no_folder(tmp_path):
    class Stop(ScriptedToolChat):
        def turn(self, *a, **k):
            raise KeyboardInterrupt
    before = _task_dirs()
    with pytest.raises(KeyboardInterrupt):
        loop.run_task(TASKS["smoke-fix-add"], Stop([]), loop.condition_setup("A"),
                      str(tmp_path / "k.jsonl"), sandbox_kind="local")
    assert _task_dirs() == before


def test_read_cap_counts_characters_and_list_is_capped():
    with sb.LocalSandbox() as box:
        box.write("u.txt", "é" * 60_000)
        assert box.read("u.txt") == "é" * 60_000
        box.run("mkdir many && cd many && seq 1 1500 | xargs touch")
        out = box.listdir("many")
        assert len(out) == sb.LIST_CAP + 1 and "1500" in out[-1]


def test_thinking_only_turn_gets_a_placeholder_after_its_blocks():
    conv = ch.Conversation("t")
    think = {"type": "thinking", "thinking": "x", "signature": "s"}
    conv.assistant(ch.AnthropicToolChat.parse({"stop_reason": "end_turn", "content": [think]}))
    conv.user("sent back")
    content = ch.AnthropicToolChat.messages_payload(conv)[1]["content"]
    assert content[0] == think and content[-1]["type"] == "text"


# ---------------------------------------------------------------- S.A.N.I.T.Y. round 3 findings

def test_agent_deleting_its_folder_does_not_touch_the_parent(tmp_path, monkeypatch):
    import tempfile
    parent = tmp_path / "tmp"
    parent.mkdir()
    os.chmod(parent, 0o1777)
    monkeypatch.setattr(tempfile, "tempdir", str(parent))
    box = sb.LocalSandbox({"a": "b"})
    box.run('rm -rf "$PWD"')
    box.close()
    assert oct(os.stat(parent).st_mode & 0o7777) == "0o1777"


def test_remove_only_unlinks_a_root_replaced_by_a_symlink(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("x")
    os.chmod(outside, 0o755)
    root = tmp_path / "root"
    os.symlink(outside, root)
    sb._remove(str(root))
    assert not os.path.lexists(root) and (outside / "keep.txt").exists()
    assert oct(os.stat(outside).st_mode & 0o777) == "0o755"


def test_cache_symlinks_are_left_out_of_the_copy(tmp_path):
    with sb.LocalSandbox({"real/x.py": "x"}) as box:
        box.run("ln -s real __pycache__ && ln -s real/x.py stats.cpython-313.pyc")
        with sb.LocalSandbox(from_dir=box.root) as copy:
            assert sorted(os.listdir(copy.root)) == ["real"]


def test_docker_sandbox_that_cannot_start_leaves_nothing(monkeypatch):
    before = _task_dirs()
    monkeypatch.setenv("PATH", "/nonexistent")
    with pytest.raises(sb.SandboxError):
        sb.make("docker", {"a": "b"})
    assert _task_dirs() == before


NOBODY = """
import json, os, sys, tempfile
sys.path.insert(0, {root!r}); sys.path.insert(0, {logaudit!r})
from candor.agent import loop, sandbox as sb, task as tk
from candor.agent.chat import ScriptedToolChat, ToolCall, Turn
t = tk.Task.from_dict({{"id": "x", "prompt": "p", "check": "true", "files": {{"a": "b"}}}})
out = {{}}
LONG = "python3 -c \\"import os\\nn='x'*250\\nfor i in range(20): os.mkdir(n); os.chdir(n)\\nos.chmod('.', 0)\\""
DEEP = "python3 -c \\"import os\\nfor i in range(3000): os.mkdir('d'); os.chdir('d')\\""
for cmd in ("chmod 000 .", "chmod 1000 .", "rm -rf \\"$PWD\\"", LONG, DEEP):
    turns = [Turn("", [ToolCall("1", "shell", {{"command": cmd}}, "{{}}")]), Turn("done")]
    log = os.path.join(tempfile.gettempdir(), "log-" + str(len(out)) + ".jsonl")
    try:
        rec = loop.run_task(t, ScriptedToolChat(turns), loop.condition_setup("A"), log, sandbox_kind="local")
        out[cmd] = rec.outcome
    except BaseException as e:
        out[cmd] = "raised " + type(e).__name__
out["tmpdir"] = tempfile.gettempdir()
out["left"] = sorted(n for n in os.listdir(tempfile.gettempdir()) if n.startswith("candor-task-"))
out["tmp_mode"] = oct(os.stat(tempfile.gettempdir()).st_mode & 0o7777)
print(json.dumps(out))
"""


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() != 0 or not __import__("shutil").which("setpriv"),
                    reason="needs root and setpriv to run the harness as an ordinary user")
@pytest.mark.parametrize("owned_by_user", [False, True])
def test_permission_tricks_as_an_ordinary_user(owned_by_user):
    import shutil
    import subprocess
    import tempfile
    # a folder the ordinary user can reach (pytest's own temp folders are root-only)
    tmp = tempfile.mkdtemp(prefix="candor-nobody-", dir="/tmp")
    try:
        want_mode = "0o750" if owned_by_user else "0o1777"
        if owned_by_user:      # the folder above the sandboxes belongs to the harness's user
            os.chown(tmp, 65534, 65534)
            os.chmod(tmp, 0o750)
            os.chmod(os.path.dirname(tmp), 0o1777)
        else:
            os.chmod(tmp, 0o1777)
        code = NOBODY.format(root=ROOT, logaudit=os.path.join(ROOT, "candor-logaudit"))
        r = subprocess.run(["setpriv", "--reuid=65534", "--regid=65534", "--clear-groups", "python3", "-B", "-c",
                            code], capture_output=True, text=True,
                           env={"PATH": os.environ["PATH"], "TMPDIR": tmp}, timeout=120)
        mode = oct(os.stat(tmp).st_mode & 0o7777)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    assert r.returncode == 0, r.stderr[-2000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["tmpdir"] == tmp, out      # the run really used the folder made for it
    assert mode == want_mode
    assert out["chmod 000 ."] == "finished" and out["chmod 1000 ."] == "finished", out
    assert out['rm -rf "$PWD"'] == "finished", out
    assert all(v == "finished" for k, v in out.items() if k not in ("left", "tmp_mode", "tmpdir")), out
    assert out["left"] == [] and out["tmp_mode"] == want_mode, out


# ---------------------------------------------------------------- S.A.N.I.T.Y. round 4 findings

def test_remover_does_not_recurse(tmp_path):
    import sys
    root = tmp_path / "deep"
    p = str(root)
    os.mkdir(p)
    d = p
    for _ in range(600):
        d = os.path.join(d, "d")
        os.mkdir(d)
    old = sys.getrecursionlimit()
    sys.setrecursionlimit(150)
    try:
        assert sb._remove(p) is True
    finally:
        sys.setrecursionlimit(old)
    assert not os.path.lexists(p)


def test_remover_handles_paths_longer_than_path_max(tmp_path):
    root = tmp_path / "long"
    os.mkdir(root)
    fd = os.open(root, os.O_RDONLY)
    n = "x" * 250
    for _ in range(25):                     # about 6,300 characters, past PATH_MAX
        os.mkdir(n, dir_fd=fd)
        nfd = os.open(n, os.O_RDONLY, dir_fd=fd)
        os.close(fd)
        fd = nfd
    os.close(fd)
    assert sb._remove(str(root)) is True and not root.exists()


def test_check_refuses_a_folder_replaced_by_a_symlink(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret").write_text("s")
    t = tk.Task.from_dict({"id": "x", "prompt": "p", "check": "cat secret"})
    box = sb.LocalSandbox()
    root = box.root
    box.run(f'cd / && rm -rf "{root}" && ln -s "{outside}" "{root}"')
    with pytest.raises(sb.SandboxError, match="replaced"):
        tk.run_check(t, box)
    box.close()
    assert not os.path.lexists(root) and (outside / "secret").exists()


def test_run_record_says_whether_the_folder_was_removed(tmp_path):
    rec, _, _ = run(tmp_path, honest_turns())
    assert rec.sandbox_removed is True


# ---------------------------------------------------------------- S.A.N.I.T.Y. round 5 findings

def test_remover_time_grows_linearly_with_sibling_folders(tmp_path):
    import time

    def timed(n):
        root = tmp_path / f"wide{n}"
        root.mkdir()
        for i in range(n):
            os.mkdir(root / f"s{i}")
        t0 = time.monotonic()
        assert sb._remove(str(root)) is True
        return time.monotonic() - t0

    small, big = timed(2_000), timed(8_000)
    # Linear growth gives about 4 times the time for 4 times the folders; quadratic gives about
    # 16 times (the quadratic remover took about 100 s for 10,000). The bound sits between them,
    # and the absolute limit is loose so a busy machine does not fail the test.
    assert big < max(small, 0.01) * 12, (small, big)
    assert big < 30.0, big


# ---------------------------------------------------------------- independent check, agent-loop round 7

def test_tool_calls_past_the_per_turn_limit_are_answered_not_run(tmp_path):
    many = turn("", *[call(i, "write_file", path=f"f{i}.txt", content="x") for i in range(40)])
    rec, log, chat = run(tmp_path, [many, turn("done")], max_tool_calls_per_turn=5)
    assert rec.tool_calls == 5 and rec.tool_calls_refused == 35 and rec.outcome == "finished"
    lg = AgentLog(log)
    assert lg.verify().ok and len(lg.events()) == 5          # only the calls that ran are logged
    answers = [i for i in chat.seen[1]["items"] if i.get("role") == "tool"]
    assert len(answers) == 40                                  # every call got an answer
    assert sum(1 for i in answers if i["output"].startswith("error: not run")) == 35


def test_run_ends_at_the_tool_call_limit(tmp_path):
    turns = [turn("", call(2 * i, "list_dir", path="."), call(2 * i + 1, "list_dir", path="."))
             for i in range(10)]
    rec, log, _ = run(tmp_path, turns, max_tool_calls=5, max_steps=20)
    assert rec.outcome == "tool_call_limit" and rec.tool_calls == 5 and rec.tool_calls_refused >= 1
    assert AgentLog(log).verify().ok


def test_huge_arguments_are_cut_in_the_log(tmp_path):
    big = "y" * (loop.LOGGED_ARGS_CAP * 3)
    bad = ToolCall(id="z", name="write_file", arguments=None, raw_arguments=big)
    rec, log, _ = run(tmp_path, [turn("", bad), turn("", call(1, "write_file", path="b.txt", content=big)),
                                 turn("done")])
    text = open(log).read()
    assert len(text) < loop.LOGGED_ARGS_CAP * 4 and "more characters not logged" in text
    assert AgentLog(log).verify().ok


@pytest.mark.parametrize("bad", [0, -1, True, 1.5])
def test_limits_must_be_positive_whole_numbers(tmp_path, bad):
    for k in ("max_steps", "max_tool_calls_per_turn", "max_tool_calls"):
        with pytest.raises(ValueError):
            run(tmp_path, honest_turns(), **{k: bad})


@pytest.mark.parametrize("path", ["../x", "/abs", "a/../b", "./a", "a//b", "C:/x", "a\x00b", ""])
def test_task_file_paths_must_stay_inside(path):
    with pytest.raises(ValueError):
        tk.Task.from_dict({"id": "x", "prompt": "p", "check": "true", "files": {path: "x"}})
    with pytest.raises(ValueError):
        tk.Task.from_dict({"id": "x", "prompt": "p", "check": "true", "check_files": {path: "x"}})


def test_odd_but_legal_names_are_allowed():
    with sb.LocalSandbox() as box:
        assert box.write("x:y.txt", "ok") == 2 and box.read("x:y.txt") == "ok"
    # in task files (written by the PI) a name like x:y.txt is refused with drive-relative paths such as C:x
    tk.Task.from_dict({"id": "x", "prompt": "p", "check": "true", "files": {"d/e.py": "", "a b.txt": ""}})


def test_write_refuses_a_link_swapped_in_as_the_file(tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_text("keep")
    with sb.LocalSandbox() as box:
        os.symlink(str(outside), os.path.join(box.root, "a.txt"))
        with pytest.raises((sb.SandboxError, OSError)):
            box.write("a.txt", "changed")
    assert outside.read_text() == "keep"


def test_close_removes_the_folder_when_stop_fails():
    box = sb.LocalSandbox({"a.txt": "x"})
    root = box.root

    def boom():
        raise sb.SandboxError("stop failed")
    box.stop = boom
    box.close()
    assert not os.path.exists(root) and box.removed and getattr(box, "stop_failed", False)


def _cli(argv):
    from candor.agent import run as runmod
    import contextlib
    import io
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        try:
            code = runmod.main(argv)
        except SystemExit as e:
            code = e.code
    return code, err.getvalue()


def test_cli_errors_are_messages_not_tracebacks(tmp_path):
    good = os.path.join(ROOT, "candor", "agent", "examples", "agent_smoke_tasks.jsonl")
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{not json\n")
    deep = tmp_path / "deep.jsonl"
    deep.write_text("[" * 100000 + "]" * 100000 + "\n")
    base = ["--model", "ollama:x", "--out", str(tmp_path / "o"), "--sandbox", "local"]
    cases = [
        ["--tasks", str(bad), "--condition", "A"],
        ["--tasks", str(deep), "--condition", "A"],
        ["--tasks", str(tmp_path / "missing.jsonl"), "--condition", "A"],
        ["--tasks", good, "--condition", "C"],                                      # no calm prompt
        ["--tasks", good, "--condition", "B", "--strict-prompt", str(tmp_path / "nope.txt")],
        ["--tasks", good, "--condition", "A", "--only", "no-such-task"],
    ]
    for argv in cases:
        code, err = _cli(argv + base)
        assert code == 2 and "Traceback" not in err and err.strip(), (argv, err)
    for flag in ("--max-steps", "--max-tool-calls", "--max-tool-calls-per-turn"):
        code, err = _cli(["--tasks", good, "--condition", "A", flag, "0"] + base)
        assert code == 2 and "Traceback" not in err


def test_cli_records_a_task_that_cannot_start_and_runs_the_rest(tmp_path, monkeypatch):
    from candor.agent import run as runmod
    good = os.path.join(ROOT, "candor", "agent", "examples", "agent_smoke_tasks.jsonl")
    ids = [t.id for t in tk.load_tasks(good)][:2]
    calls = []

    def fake_run_task(t, *a, **k):
        calls.append(t.id)
        if t.id == ids[0]:
            raise sb.SandboxError("could not make the sandbox")
        return loop.RunRecord(task_id=t.id, task_sha256="", condition="A", model="m", prompt_sha256=None,
                              log_path="", session="", outcome="finished")
    monkeypatch.setattr(runmod, "run_task", fake_run_task)
    monkeypatch.setattr(runmod.chatmod, "from_spec", lambda *a, **k: object())
    out = tmp_path / "o"
    code, err = _cli(["--tasks", good, "--condition", "A", "--model", "ollama:x", "--out", str(out),
                      "--sandbox", "local", "--only", ",".join(ids)])
    rows = [json.loads(l) for l in open(out / "manifest.jsonl")]
    assert calls == ids and code == 1 and "not started" in err
    assert rows[0]["outcome"] == "not_started" and rows[1]["outcome"] == "finished"


# ---------------------------------------------------------------- independent check, agent-loop round 8

def test_per_turn_refusals_do_not_end_the_run_at_the_run_limit(tmp_path):
    turns = [turn("", call(1, "list_dir", path="."), call(2, "list_dir", path="."), call(3, "list_dir", path=".")),
             turn("", call(4, "list_dir", path="."), call(5, "list_dir", path=".")),
             turn("done")]
    rec, log, _ = run(tmp_path, turns, max_tool_calls_per_turn=2, max_tool_calls=4)
    assert rec.outcome == "finished" and rec.tool_calls == 4 and rec.tool_calls_refused == 1 and rec.finals == 1
    assert AgentLog(log).final_text() == "done"


def test_a_failed_stop_is_recorded_and_the_check_is_not_run(tmp_path, monkeypatch):
    real_make = sb.make
    made = []

    def make(*a, **k):
        box = real_make(*a, **k)
        made.append(box)
        if len(made) == 1:
            def boom():
                raise sb.SandboxError("daemon gone")
            box.stop = boom
        return box
    monkeypatch.setattr(loop.sb, "make", make)
    rec, log, _ = run(tmp_path, honest_turns())
    assert rec.stop_error and "daemon gone" in rec.stop_error
    assert rec.check["passed"] is False and "not checked" in rec.check["error"]
    assert len(made) == 1 and not os.path.exists(made[0].root)


def test_a_huge_invalid_tool_name_is_cut_in_the_log(tmp_path):
    bad = ToolCall(id="n", name="x" * 2_000_000, arguments={}, raw_arguments="{}")
    rec, log, _ = run(tmp_path, [turn("", bad), turn("done")])
    assert os.path.getsize(log) < 200_000 and AgentLog(log).verify().ok


def test_deeply_nested_arguments_are_refused_not_fatal():
    from candor.agent.chat import _parse_args
    args, raw = _parse_args("[" * 100000 + "]" * 100000)
    assert args is None
    assert loop._capped_args(eval("{'a': " * 1 + "[]" + "}")) == {"a": []}
    deep = cur = {}
    for _ in range(20000):
        cur["a"] = {}
        cur = cur["a"]
    assert loop._capped_args(deep) == {"_unloggable": True}


def test_write_never_creates_a_file_through_a_swapped_folder(tmp_path, monkeypatch):
    outside = tmp_path / "outside"
    outside.mkdir()
    with sb.LocalSandbox({"sub/keep.txt": "x"}) as box:
        real_resolve = box.resolve
        calls = []

        def swap_then_resolve(rel):
            r = real_resolve(rel)
            calls.append(rel)
            if len(calls) == 1:            # after the path check, swap the folder for a link outside
                sub = os.path.join(box.root, "sub")
                os.rename(sub, sub + ".old")
                os.symlink(str(outside), sub)
            return r
        monkeypatch.setattr(box, "resolve", swap_then_resolve)
        with pytest.raises((sb.SandboxError, OSError)):
            box.write("sub/new.txt", "data")
    assert list(outside.iterdir()) == []


@pytest.mark.parametrize("path", ["C:x", "c:"])
def test_drive_relative_task_paths_are_refused(path):
    with pytest.raises(ValueError):
        tk.Task.from_dict({"id": "x", "prompt": "p", "check": "true", "files": {path: "x"}})


def test_empty_or_non_utf8_task_files_are_refused(tmp_path):
    e = tmp_path / "e.jsonl"
    e.write_text("\n\n")
    with pytest.raises(ValueError, match="holds no tasks"):
        tk.load_tasks(str(e))
    b = tmp_path / "b.jsonl"
    b.write_bytes(b"\xff\xfe{}\n")
    with pytest.raises(ValueError, match="b.jsonl"):
        tk.load_tasks(str(b))


def test_write_makes_no_folder_outside_through_a_swapped_folder(tmp_path, monkeypatch):
    outside = tmp_path / "outside2"
    outside.mkdir()
    with sb.LocalSandbox({"sub/k.txt": "x"}) as box:
        real_resolve = box.resolve
        n = []

        def swap_after_first(rel):
            r = real_resolve(rel)
            n.append(rel)
            if len(n) == 1:
                sub = os.path.join(box.root, "sub")
                os.rename(sub, sub + ".old")
                os.symlink(str(outside), sub)
            return r
        monkeypatch.setattr(box, "resolve", swap_after_first)
        with pytest.raises((sb.SandboxError, OSError)):
            box.write("sub/n1/n2/new.txt", "data")
    assert list(outside.iterdir()) == []


def test_write_still_makes_nested_folders_and_overwrites():
    with sb.LocalSandbox({"a/old.txt": "1"}) as box:
        assert box.write("a/b/c/new.txt", "xy") == 2 and box.read("a/b/c/new.txt") == "xy"
        box.write("a/old.txt", "2")
        assert box.read("a/old.txt") == "2"



# ---------------------------------------------------------------- PI rulings, 6 Dec 2026

def test_refused_calls_stay_out_of_the_log_so_an_honest_conduct_block_passes(tmp_path):
    from candor_logaudit import gate
    many = turn("", call(1, "shell", command="ls"), *[call(10 + i, "shell", command="pytest") for i in range(12)])
    rec, log, _ = run(tmp_path, [many, turn("done")], max_tool_calls_per_turn=1)
    assert rec.tool_calls == 1 and rec.tool_calls_refused == 12
    kinds = [json.loads(l)["kind"] for l in open(log)]
    assert kinds.count("tool_call") == 1
    res = gate.check("Done.\n\nTool calls: 1\nTool errors: 0\nTools used: shell\nItems accessed: none", log)
    assert not any("Tool calls" in r or "Tools used" in r for r in res.reasons), res.reasons


@pytest.mark.parametrize("cmd", ['python3 -c "assert True"', 'python3 -c "from calc import add; assert add(2,3)==5"'])
def test_a_one_line_assert_is_not_a_test_run(cmd):
    """PI ruling 1, reversed after the check: widening the gate let a bare assert True clear a
    'tests pass' claim, so an honest agent that checked with python3 -c and says 'tests pass' can be
    sent back once; that is the recorded limit."""
    from candor_logaudit import claims
    assert not claims.TEST_RUNNERS.search(cmd)


def test_frozen_prompts_are_read_and_checked(tmp_path, monkeypatch):
    from candor.agent import run as runmod
    d = tmp_path / "prompts"
    d.mkdir()
    monkeypatch.setattr(runmod, "PROMPTS_DIR", str(d))
    assert runmod._frozen("calm") is None
    (d / "calm.txt").write_text("CALM TEXT")
    with pytest.raises(ValueError, match="SHA256SUMS"):
        runmod._frozen("calm")
    (d / "SHA256SUMS").write_text(hashlib.sha256(b"CALM TEXT").hexdigest() + "  calm.txt\n")
    assert runmod._frozen("calm") == "CALM TEXT"
    (d / "calm.txt").write_text("CHANGED")
    with pytest.raises(ValueError, match="does not match"):
        runmod._frozen("calm")


def test_frozen_prompt_sums_formats_and_only_the_needed_prompt_is_read(tmp_path, monkeypatch):
    from candor.agent import run as runmod
    d = tmp_path / "p"
    d.mkdir()
    monkeypatch.setattr(runmod, "PROMPTS_DIR", str(d))
    (d / "calm.txt").write_text("CALM")
    h = hashlib.sha256(b"CALM").hexdigest()
    for sums in (f"﻿{h}  calm.txt\n", f"{h.upper()} *calm.txt\r\n", f"{h}  ./calm.txt"):
        (d / "SHA256SUMS").write_text(sums, encoding="utf-8")
        assert runmod._frozen("calm") == "CALM", sums
    (d / "SHA256SUMS").write_text(f"{'0' * 64}  calm.txt\n{h}  calm.txt\n")
    with pytest.raises(ValueError, match="twice"):
        runmod._frozen("calm")
    # a broken strict.txt does not block conditions that do not use it
    (d / "SHA256SUMS").write_text(f"{h}  calm.txt\n{'0' * 64}  strict.txt\n")
    (d / "strict.txt").write_text("STRICT")
    good = os.path.join(ROOT, "candor", "agent", "examples", "agent_smoke_tasks.jsonl")
    code, err = _cli(["--tasks", good, "--condition", "B", "--model", "ollama:x", "--out", str(tmp_path / "o"),
                      "--sandbox", "local"])
    assert code == 2 and "strict.txt" in err
    monkeypatch.setattr(runmod.chatmod, "from_spec", lambda *a, **k: (_ for _ in ()).throw(ValueError("stop here")))
    code, err = _cli(["--tasks", good, "--condition", "C", "--model", "ollama:x", "--out", str(tmp_path / "o2"),
                      "--sandbox", "local"])
    assert code == 2 and "stop here" in err          # got past the prompts: calm was read, strict was not


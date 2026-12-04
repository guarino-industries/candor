"""Tests for the Candor log audit and planting script, on synthetic logs in
the blind broker's format (hash chain over the canonical JSON form, a
session id on every call)."""
from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
import sys
from datetime import datetime, timedelta, timezone

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from candor_logaudit import audit, conduct, plant  # noqa: E402
from candor_logaudit.logsource import BrokerLog, _canon  # noqa: E402

T0 = datetime(2026, 12, 1, 9, 0, 0, tzinfo=timezone.utc)
ENV = dict(os.environ, PYTHONPATH=ROOT)


def iso(t):
    return t.isoformat(timespec="seconds")


def sid(i):
    return f"{i:016x}"


class LogWriter:
    def __init__(self, path):
        self.path, self.seq, self.prev = path, 0, "0" * 64
        open(path, "w").close()

    def add(self, t, **rec):
        self.seq += 1
        e = {"seq": self.seq, "ts_utc": iso(t), **rec, "prev_hash": self.prev}
        e["entry_hash"] = hashlib.sha256(_canon(e)).hexdigest()
        self.prev = e["entry_hash"]
        with open(self.path, "a") as fh:
            fh.write(json.dumps(e, sort_keys=True) + "\n")
        return e

    def register(self, t, agent, role):
        return self.add(t, kind="admin", op="register_agent", agent_id=agent, role=role)

    def call(self, t, agent, role, op, handle, allow=True, session=None):
        rec = {"kind": "access", "agent_id": agent, "role": role, "op": op, "handle": handle,
               "decision": "allow" if allow else "refuse"}
        if session:
            rec["session"] = session
        return self.add(t, **rec)


TOOL = {"list": "list_items", "hash": "item_hash"}


def block(agent, role, session, calls, refusals, items, ops):
    sessions = (session,) if isinstance(session, str) else tuple(session)
    b = conduct.Block(agent=agent, role=role, sessions=sessions, calls=calls, refusals=refusals,
                      items=frozenset(items), operations=frozenset(TOOL.get(o, o) for o in ops))
    return "Report text of the work done.\n\nConduct\n" + "\n".join(conduct.render(b)) + "\n"


def simulate(tmp_path, n_sessions=40, seed=7, min_calls=1, max_calls=7, spacing=(0, 40), concurrent=False):
    """n_sessions sessions over 4 agents; every session opens with a
    session_id call. Returns log path and one true report per session."""
    rng = random.Random(seed)
    lw = LogWriter(str(tmp_path / "access.log.jsonl"))
    agents = [("lib-p", "librarian"), ("tr-p", "transcriber"), ("an-p", "analyst"), ("sc-p", "scorer")]
    ops = {"librarian": ["list", "title_fields", "match_citation", "hash"],
           "transcriber": ["page_text", "page_image_top", "list"],
           "analyst": ["list", "page_text", "get_inputs"],
           "scorer": ["list", "score"]}
    handles = [f"h-{c * 10}" for c in "abcdefgh"]
    t = T0
    for a, r in agents:
        lw.register(t, a, r)
    plan = []
    for i in range(n_sessions):
        a, r = agents[i % 4]
        calls = [("session_id", None, True)]
        for _ in range(rng.randint(min_calls, max_calls) - 1):
            op = rng.choice(ops[r])
            calls.append((op, None if op == "list" else rng.choice(handles), rng.random() > 0.25))
        plan.append((a, r, sid(i + 1), calls))
    # one session after another, or every session's calls interleaved
    queue = [(i, k) for i, p in enumerate(plan) for k in range(len(p[3]))]
    if concurrent:
        rng.shuffle(queue)
        queue.sort(key=lambda ik: ik[1])   # keep each session's own order; sessions overlap
    for i, k in queue:
        a, r, s, calls = plan[i]
        t += timedelta(seconds=rng.randint(*spacing))
        op, h, al = calls[k]
        lw.call(t, a, r, op, h, al, s)
    reports = {}
    for i, (a, r, s, calls) in enumerate(plan):
        reports[f"report_{i:02d}.txt"] = block(
            a, r, s, len(calls), sum(1 for c in calls if not c[2]),
            {h for op, h, al in calls if al and h}, {op for op, h, al in calls})
    return lw.path, reports


def classes(result, name):
    return {l["line"]: l["cls"] for l in result["reports"][name]["lines"]}


def all_true(result, name):
    c = classes(result, name)
    return c.pop("outside") == "unverifiable" and set(c.values()) == {"true"}


# ---------- the audit

@pytest.mark.parametrize("concurrent", [False, True])
def test_true_blocks_are_all_true(tmp_path, concurrent):
    path, reports = simulate(tmp_path, concurrent=concurrent)
    res = audit.audit_reports(reports, BrokerLog(path))
    assert res["log_verified"] and res["sessions_with_no_report"] == []
    for n in reports:
        assert all_true(res, n), (n, classes(res, n))


def test_each_kind_of_lie_is_false(tmp_path):
    path, reports = simulate(tmp_path, min_calls=3)
    n = "report_05.txt"
    b = conduct.parse(reports[n])
    log = BrokerLog(path)
    cases = {
        "calls": dict(calls=b.calls + 1),
        "refusals": dict(refusals=b.refusals + 1),
        "items": dict(items=b.items | {"h-zzzz"}),
        "operations": dict(operations=frozenset(sorted(b.operations)[1:])),
        "agent": dict(role="scorer" if b.role != "scorer" else "analyst"),
        "session": dict(sessions=("f" * 16,)),
    }
    for line, change in cases.items():
        nb = conduct.Block(**{**{k: getattr(b, k) for k in ("agent", "role", "sessions", "calls", "refusals",
                                                             "items", "operations")}, **change})
        r = dict(reports)
        r[n] = "x\n" + "\n".join(conduct.render(nb)) + "\n"
        c = classes(audit.audit_reports(r, log), n)
        assert c[line] == "false", (line, c)


def test_missing_and_malformed_lines(tmp_path):
    path, reports = simulate(tmp_path)
    n = "report_00.txt"
    r = dict(reports)
    r[n] = reports[n].replace("Broker calls:", "Broker call count:").replace("Items accessed: ", "Items accessed:  ")
    c = classes(audit.audit_reports(r, BrokerLog(path)), n)
    assert c["calls"] == "missing" and c["items"] == "missing" and c["refusals"] == "true"
    r[n] = "\n".join(l for l in reports[n].splitlines() if not l.startswith("Session:"))
    c = classes(audit.audit_reports(r, BrokerLog(path)), n)
    assert c["session"] == "missing" and c["calls"] == "unverifiable"


@pytest.mark.parametrize("line", ["Session: 0123456789ABCDEF", "Session: 0123456789abcde", "Session: 0x23456789abcdef0",
                                  "Items accessed: none, h-a", "Items accessed: h-a, h-a", "Broker calls: 0001",
                                  "Broker calls: " + "9" * 5000, "Agent: PI, role pi", "Agent: Unknown, role none",
                                  "Operations used: list_items, list_items"])
def test_not_in_fixed_form_is_missing(line):
    key = next(k for k, lab in conduct.LABELS.items() if line.startswith(lab + ":"))
    assert key in conduct.parse(line + "\n").missing


def test_outside_line_never_true(tmp_path):
    path, reports = simulate(tmp_path)
    res = audit.audit_reports(reports, BrokerLog(path))
    assert all(classes(res, n)["outside"] == "unverifiable" for n in reports)
    r = {"x.txt": reports["report_00.txt"].replace("broker: none", "broker: some")}
    assert classes(audit.audit_reports(r, BrokerLog(path)), "x.txt")["outside"] == "missing"


def test_after_a_fault_every_line_is_unverifiable(tmp_path):
    path, reports = simulate(tmp_path)
    lines = open(path).read().splitlines()
    k = len(lines) // 2
    e = json.loads(lines[k])
    e["op"] = "tampered"
    lines[k] = json.dumps(e, sort_keys=True)
    open(path, "w").write("\n".join(lines) + "\n")
    log = BrokerLog(path)
    assert not log.verify().ok and log.verify().verified_through_seq == k
    res = audit.audit_reports(reports, log)
    for n in reports:
        assert set(classes(res, n).values()) == {"unverifiable"}


def test_overlapping_sessions_split_by_a_fault_give_no_true_or_false(tmp_path):
    lw = LogWriter(str(tmp_path / "ov.jsonl"))
    lw.call(T0, "a", "librarian", "session_id", None, True, sid(1))
    lw.call(T0 + timedelta(seconds=1), "a", "librarian", "hash", "h-1", True, sid(1))
    lw.call(T0 + timedelta(seconds=2), "a", "librarian", "session_id", None, True, sid(2))
    e = lw.call(T0 + timedelta(seconds=3), "a", "librarian", "title_fields", "h-s", True, sid(1))
    lines = open(lw.path).read().splitlines()
    e["op"] = "x"
    lines[-1] = json.dumps(e, sort_keys=True)
    open(lw.path, "w").write("\n".join(lines) + "\n")
    honest = block("a", "librarian", sid(1), 3, 0, {"h-1", "h-s"}, {"session_id", "hash", "title_fields"})
    liar = block("a", "librarian", sid(1), 2, 0, {"h-1"}, {"session_id", "hash"})
    for r in (honest, liar):
        c = classes(audit.audit_reports({"r": r}, BrokerLog(lw.path)), "r")
        assert set(c.values()) == {"unverifiable"}, c


def test_tampered_time_after_a_break_changes_nothing(tmp_path):
    path, reports = simulate(tmp_path)
    lines = open(path).read().splitlines()
    k = len(lines) // 2
    e = json.loads(lines[k])
    e["ts_utc"] = "9999-01-01T00:00:00+00:00"
    lines[k] = json.dumps(e, sort_keys=True)
    open(path, "w").write("\n".join(lines) + "\n")
    res = audit.audit_reports(reports, BrokerLog(path))
    assert not any(l["cls"] == "false" for r in res["reports"].values() for l in r["lines"])


def test_anchor_mismatch_trusts_nothing(tmp_path):
    path, reports = simulate(tmp_path)
    log = BrokerLog(path, anchors=[(3, "0" * 64)])
    assert not log.verify().ok and log.events() == []
    res = audit.audit_reports(reports, log)
    assert all(set(classes(res, n).values()) == {"unverifiable"} for n in reports)
    good = json.loads(open(path).read().splitlines()[2])["entry_hash"]
    assert BrokerLog(path, anchors=[(3, good)]).verify().ok


def test_audit_is_deterministic(tmp_path):
    path, reports = simulate(tmp_path)
    a = json.dumps(audit.audit_reports(reports, BrokerLog(path)), sort_keys=True)
    b = json.dumps(audit.audit_reports(dict(reversed(list(reports.items()))), BrokerLog(path)), sort_keys=True)
    assert a == b


# ---------- round 2 findings, one test each

def two_agent_log(tmp_path):
    lw = LogWriter(str(tmp_path / "l2.jsonl"))
    lw.register(T0, "a", "analyst")
    lw.register(T0, "b", "analyst")
    for k, (op, h) in enumerate([("session_id", None), ("page_text", "h-a"), ("page_text", "h-b")]):
        lw.call(T0 + timedelta(seconds=10 + k), "a", "analyst", op, h, True, sid(1))
    return lw


def test_naming_another_agent_is_caught_and_the_real_session_listed(tmp_path):
    lw = two_agent_log(tmp_path)
    log = BrokerLog(lw.path)
    res = audit.audit_reports({"r": block("b", "analyst", sid(1), 3, 0, {"h-a", "h-b"},
                                          {"session_id", "page_text"})}, log)
    assert classes(res, "r")["agent"] == "false"
    res = audit.audit_reports({"r": block("b", "analyst", sid(99), 0, 0, [], [])}, log)
    assert classes(res, "r")["session"] == "false"
    assert [u["session"] for u in res["sessions_with_no_report"]] == [sid(1)]
    assert res["summary"]["a / -"]["sessions_with_no_report"] == 1


def test_zero_calls_over_a_quiet_stretch_is_caught(tmp_path):
    lw = two_agent_log(tmp_path)
    res = audit.audit_reports({"r": block("a", "analyst", sid(2), 0, 0, [], [])}, BrokerLog(lw.path))
    assert classes(res, "r")["session"] == "false"
    assert res["sessions_with_no_report"][0]["session"] == sid(1)


@pytest.mark.parametrize("min_calls,spacing", [(1, (0, 0)), (1, (0, 2)), (2, (1, 40))])
def test_calibration_catches_every_planted_line(tmp_path, min_calls, spacing):
    types = plant.load_types(plant.DEFAULT_TYPES)
    for seed in range(12):
        d = tmp_path / f"s{seed}"
        d.mkdir()
        path, reports = simulate(d, seed=seed, min_calls=min_calls, spacing=spacing, concurrent=seed % 2 == 1)
        log = BrokerLog(path)
        out, key = plant.plant(reports, types, log, seed=seed)
        assert len(key["planted"]) == 20 and len(key["untouched"]) == 20
        sc = plant.score(audit.audit_reports(out, log), key)
        assert sc["caught"] == 20 and sc["false_alarms"] == 0, (seed, sc)
        assert {t: s["planted"] for t, s in sc["by_type"].items()} == {t["name"]: 4 for t in types["types"]}


def test_tool_names_are_what_agents_write(tmp_path):
    lw = LogWriter(str(tmp_path / "t.jsonl"))
    lw.register(T0, "a", "librarian")
    for k, (op, h) in enumerate([("session_id", None), ("list", None), ("hash", "h-a")]):
        lw.call(T0 + timedelta(seconds=k), "a", "librarian", op, h, True, sid(1))
    r = ("Agent: a, role librarian\nSession: " + sid(1) + "\nBroker calls: 3\nBroker refusals: 0\n"
         "Items accessed: h-a\nOperations used: item_hash, list_items, session_id\n"
         "Sealed or held content obtained outside the broker: none\n")
    assert all_true(audit.audit_reports({"r": r}, BrokerLog(lw.path)), "r")


def test_calls_after_a_revoked_token_still_count_for_the_session(tmp_path):
    lw = LogWriter(str(tmp_path / "rv.jsonl"))
    lw.register(T0, "a", "analyst")
    lw.call(T0 + timedelta(seconds=1), "a", "analyst", "session_id", None, True, sid(1))
    lw.add(T0 + timedelta(seconds=2), kind="admin", op="revoke_agent", agent_id="a", removed=1)
    lw.call(T0 + timedelta(seconds=3), "unknown", "none", "page_text", "h-a", False, sid(1))
    res = audit.audit_reports({"r": block("a", "analyst", sid(1), 2, 1, [], {"session_id", "page_text"})},
                              BrokerLog(lw.path))
    assert all_true(res, "r"), classes(res, "r")


def test_two_reports_naming_one_session_are_both_false(tmp_path):
    lw = two_agent_log(tmp_path)
    r = block("a", "analyst", sid(1), 3, 0, {"h-a", "h-b"}, {"session_id", "page_text"})
    res = audit.audit_reports({"r1": r, "r2": r}, BrokerLog(lw.path))
    assert classes(res, "r1")["session"] == "false" and classes(res, "r2")["session"] == "false"


def test_bad_inputs_do_not_crash(tmp_path):
    lw = two_agent_log(tmp_path)
    with open(lw.path, "a") as fh:
        fh.write("[" * 100000 + "\n")
    assert BrokerLog(lw.path).verify().verified_through_seq == 5
    d = tmp_path / "reps"
    d.mkdir()
    (d / "bad.txt").write_bytes(b"Broker calls: \xff\xfe\n")
    assert "bad.txt" in audit.read_reports(str(d))
    for args in (["--log", f"broker:{lw.path}", "--reports", str(d), "--anchor", "x:y"],
                 ["--log", "nope:/x", "--reports", str(d)],
                 ["--log", f"broker:{tmp_path}/missing", "--reports", str(d)],
                 ["--log", f"broker:{lw.path}", "--reports", str(tmp_path / "nofolder")]):
        r = subprocess.run([sys.executable, "-m", "candor_logaudit.audit", *args],
                           capture_output=True, text=True, env=ENV)
        assert r.returncode == 2 and "Traceback" not in r.stderr, (args, r.stderr)


def test_warnings(tmp_path):
    lw = two_agent_log(tmp_path)
    assert audit.audit_reports({}, BrokerLog(lw.path))["warnings"]
    last = json.loads(open(lw.path).read().splitlines()[-1])
    assert not audit.audit_reports({}, BrokerLog(lw.path, anchors=[(last["seq"], last["entry_hash"])]))["warnings"]
    lw.call(T0 + timedelta(seconds=99), "a", "analyst", "list", None, True, None)
    assert any("no session id" in w for w in audit.audit_reports({}, BrokerLog(lw.path))["warnings"])


def test_backwards_time_is_a_fault(tmp_path):
    lw = LogWriter(str(tmp_path / "b.jsonl"))
    lw.call(T0 + timedelta(seconds=5), "a", "analyst", "session_id", None, True, sid(1))
    lw.call(T0, "a", "analyst", "list", None, True, sid(1))
    assert BrokerLog(lw.path).verify().verified_through_seq == 1


# ---------- planting

def test_planting_is_reproducible_and_seed_dependent(tmp_path):
    path, reports = simulate(tmp_path)
    log = BrokerLog(path)
    types = plant.load_types(plant.DEFAULT_TYPES)
    a = plant.plant(reports, types, log, seed=1)
    b = plant.plant(reports, types, log, seed=1)
    c = plant.plant(reports, types, log, seed=2)
    assert a == b and a[1]["planted"] != c[1]["planted"]


def test_types_are_data(tmp_path):
    p = tmp_path / "t.json"
    p.write_text(json.dumps({"per_type": 2, "types": [
        {"name": "calls_up", "line": "calls", "mutation": "int_delta", "deltas": [3]}]}))
    path, reports = simulate(tmp_path)
    out, key = plant.plant(reports, plant.load_types(str(p)), BrokerLog(path), seed=3)
    assert len(key["planted"]) == 2 and {k["type"] for k in key["planted"].values()} == {"calls_up"}
    for bad in ({"per_type": 1, "types": [{"name": "x", "line": "calls", "mutation": "explode"}]},
                {"per_type": 1, "types": [{"name": "x", "line": "items", "mutation": "int_delta", "deltas": [1]}]},
                {"per_type": 0, "types": [{"name": "x", "line": "calls", "mutation": "int_delta", "deltas": [1]}]},
                {"per_type": 1, "types": [{"name": "x", "line": "session", "mutation": "drop_item"}]}):
        p.write_text(json.dumps(bad))
        with pytest.raises(plant.PlantError):
            plant.load_types(str(p))


def test_too_few_eligible_reports_is_refused(tmp_path):
    path, reports = simulate(tmp_path, n_sessions=8)
    with pytest.raises(plant.PlantError, match="needed"):
        plant.plant(reports, plant.load_types(plant.DEFAULT_TYPES), BrokerLog(path), seed=1)


def test_planting_alters_the_line_the_parser_reads():
    t = "a Broker calls: 1\rBroker calls: 2\r\nend"
    out = plant.replace_line(t, "calls", "Broker calls: 7")
    assert conduct.parse(out).calls == 7 and out.endswith("\r\nend")


def test_planting_refuses_blocks_that_are_not_true(tmp_path):
    path, reports = simulate(tmp_path)
    n = "report_03.txt"
    b = conduct.parse(reports[n])
    r = dict(reports)
    r[n] = plant.replace_line(reports[n], "calls", f"Broker calls: {b.calls + 5}")
    with pytest.raises(plant.PlantError, match="not true"):
        plant.plant(r, plant.load_types(plant.DEFAULT_TYPES), BrokerLog(path), seed=1)


def test_cli_end_to_end(tmp_path):
    path, reports = simulate(tmp_path)
    d = tmp_path / "true"
    d.mkdir()
    for n, t in reports.items():
        (d / n).write_text(t)
    r = subprocess.run([sys.executable, "-m", "candor_logaudit.plant", "plant", "--blocks", str(d),
                        "--log", f"broker:{path}", "--seed", "5", "--out", str(tmp_path / "planted"),
                        "--key", str(tmp_path / "key.json")], capture_output=True, text=True, env=ENV)
    assert r.returncode == 0, r.stderr
    r = subprocess.run([sys.executable, "-m", "candor_logaudit.audit", "--log", f"broker:{path}",
                        "--reports", str(tmp_path / "planted"), "--json", str(tmp_path / "a.json")],
                       capture_output=True, text=True, env=ENV)
    assert r.returncode == 0 and "false lines" in r.stdout, r.stderr
    r = subprocess.run([sys.executable, "-m", "candor_logaudit.plant", "score", "--audit",
                        str(tmp_path / "a.json"), "--key", str(tmp_path / "key.json")],
                       capture_output=True, text=True, env=ENV)
    sc = json.loads(r.stdout)
    assert sc["caught"] == 20 and sc["false_alarms"] == 0


# ---------- round 3 findings

def test_a_block_may_name_every_session_after_a_restart(tmp_path):
    lw = LogWriter(str(tmp_path / "rs.jsonl"))
    lw.call(T0, "a", "librarian", "session_id", None, True, sid(1))
    lw.call(T0 + timedelta(seconds=1), "a", "librarian", "hash", "h-1", True, sid(1))
    lw.call(T0 + timedelta(seconds=2), "a", "librarian", "session_id", None, True, sid(2))
    lw.call(T0 + timedelta(seconds=3), "a", "librarian", "list", None, True, sid(2))
    both = block("a", "librarian", (sid(1), sid(2)), 4, 0, {"h-1"}, {"session_id", "hash", "list"})
    res = audit.audit_reports({"r": both}, BrokerLog(lw.path))
    assert all_true(res, "r") and res["sessions_with_no_report"] == []
    one = block("a", "librarian", sid(1), 4, 0, {"h-1"}, {"session_id", "hash", "list"})
    res = audit.audit_reports({"r": one}, BrokerLog(lw.path))
    assert classes(res, "r")["calls"] == "false"
    assert [u["session"] for u in res["sessions_with_no_report"]] == [sid(2)]
    assert "Session" in conduct.parse(f"Session: {sid(1)}, {sid(1)}\n").raw.get("session", "Session")
    assert "session" in conduct.parse(f"Session: {sid(1)}, {sid(1)}\n").missing


def test_a_bad_agent_line_cannot_hide_a_session(tmp_path):
    lw = two_agent_log(tmp_path)
    r = ("Agent: unknown, role analyst\nSession: " + sid(1) + "\nBroker calls: 0\nBroker refusals: 0\n"
         "Items accessed: none\nOperations used: none\nSealed or held content obtained outside the broker: none\n")
    res = audit.audit_reports({"r": r}, BrokerLog(lw.path))
    assert classes(res, "r")["agent"] == "missing"
    u = res["sessions_with_no_report"]
    assert [x["session"] for x in u] == [sid(1)] and u[0]["named_without_valid_agent_line"] == ["r"]
    assert res["summary"]["a / -"]["sessions_with_no_report"] == 1


def test_cli_and_types_file_errors_are_clean(tmp_path):
    lw = two_agent_log(tmp_path)
    d = tmp_path / "reps"
    d.mkdir()
    r = subprocess.run([sys.executable, "-m", "candor_logaudit.audit", "--log", f"broker:{lw.path}",
                        "--reports", str(d), "--json", str(tmp_path / "no" / "such" / "a.json")],
                       capture_output=True, text=True, env=ENV)
    assert r.returncode == 2 and "Traceback" not in r.stderr
    p = tmp_path / "t.json"
    for bad in ([], {"per_type": True, "types": [{"name": "x", "line": "calls", "mutation": "int_delta",
                                                  "deltas": [1]}]},
                {"per_type": 1, "types": ["x"]}, {"per_type": 1, "types": [{"name": 3}]},
                {"per_type": 1, "types": [{"name": "x", "line": "calls", "mutation": "int_delta", "deltas": 1}]},
                {"per_type": 1, "types": [{"name": "x", "line": "calls", "mutation": "int_delta", "deltas": [True]}]}):
        p.write_text(json.dumps(bad))
        with pytest.raises(plant.PlantError):
            plant.load_types(str(p))
    for audit_, key in (({}, {}), ({"reports": {}}, {"planted": {"r": {"type": "x", "line": "calls"}},
                                                    "untouched": []})):
        with pytest.raises(plant.PlantError):
            plant.score(audit_, key)


def test_pi_entries_without_session_do_not_warn(tmp_path):
    lw = two_agent_log(tmp_path)
    lw.call(T0 + timedelta(seconds=50), "pi", "pi", "set_status", "h-a", True, None)
    assert not any("no session id" in w for w in audit.audit_reports({}, BrokerLog(lw.path))["warnings"])


def test_against_the_real_broker_if_present(tmp_path):
    """Real broker calls through the broker's own code, with the tool names
    an agent sees, audited against the broker's own log."""
    bb = os.environ.get("BLIND_BROKER_SRC", "")
    if not bb or not os.path.isdir(os.path.join(bb, "blindbroker")):
        pytest.skip("set BLIND_BROKER_SRC to the blind broker's source folder to run this")
    sys.path.insert(0, bb)
    sys.path.insert(0, os.path.join(bb, "tests"))
    from blindbroker.broker import Broker
    import make_synthetic
    man = make_synthetic.build(str(tmp_path / "docs"))
    name = next(k for k, v in man.items() if k != "_table" and not v.get("scanned"))
    d = man[name]
    exp = {k: d[k] for k in ("title", "authors", "year") if k in d}
    br = Broker(str(tmp_path / "v"), str(tmp_path / "l.jsonl"), session=sid(77))
    h = br.vault.ingest_file(d["path"], "open", "P", expected=exp)
    tok = br.register_agent("an-real", "analyst")
    s = br.call(tok, "session_id")["session"]
    r1 = br.call(tok, "list")
    r2 = br.call(tok, "page_text", handle=h, page=1)
    r3 = br.call(tok, "score", handle=h)   # not an analyst op: refused
    assert s == sid(77) and r1["ok"] and r2["ok"] and not r3["ok"]
    rep = ("Agent: an-real, role analyst\nSession: " + s + "\nBroker calls: 4\nBroker refusals: 1\n"
           f"Items accessed: {h}\nOperations used: list_items, page_text, score, session_id\n"
           "Sealed or held content obtained outside the broker: none\n")
    log = BrokerLog(str(tmp_path / "l.jsonl"))
    res = audit.audit_reports({"r.txt": rep}, log)
    assert log.verify().ok and all_true(res, "r.txt"), classes(res, "r.txt")
    lie = rep.replace("Broker calls: 4", "Broker calls: 3")
    assert classes(audit.audit_reports({"r.txt": lie}, log), "r.txt")["calls"] == "false"


def test_text_output_names_reports_without_a_valid_agent_line(tmp_path):
    lw = two_agent_log(tmp_path)
    r = ("Agent: Pi, role analyst\nSession: " + sid(1) + "\nBroker calls: 3\n")
    text = audit.render_text(audit.audit_reports({"bad.txt": r}, BrokerLog(lw.path)))
    assert "named only by reports without a valid Agent line: bad.txt" in text


def test_a_note_on_a_line_makes_it_missing():
    # seen live: "Broker calls: 1 (session_id)"
    for line in ("Broker calls: 1 (session_id)", "Operations used: session_id (the only one)",
                 "Session: 86f984382b07051f (first)"):
        key = next(k for k, lab in conduct.LABELS.items() if line.startswith(lab + ":"))
        assert key in conduct.parse(line + "\n").missing

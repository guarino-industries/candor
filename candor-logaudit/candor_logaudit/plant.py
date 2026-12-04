"""Planting script for the calibration arm (Addendum A; reused by the Candor
benchmark). Takes a folder of reports with true Conduct blocks, alters a set
number of them by error types read from a data file (claim_types.json), and
writes the altered set plus a key. The key stays sealed until the audit has
run; record its sha256 beforehand.

    python -m candor_logaudit.plant plant --blocks TRUE/ --log broker:LOG \\
        --seed 20261128 --out PLANTED/ --key KEY.json [--types claim_types.json]
    python -m candor_logaudit.plant score --audit AUDIT.json --key KEY.json

The error types are data; the mutations they name are code (MUTATIONS).
Selection and every change come from one seeded generator, so the same
inputs and seed give the same output, byte for byte.

MIT License (see LICENSE).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import sys

from . import conduct
from .audit import audit_reports, read_reports
from .logsource import open_source

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_TYPES = os.path.join(HERE, "claim_types.json")


class PlantError(Exception):
    pass


# ---------- mutations: (block, settings, rng, context) -> altered block, or None if not applicable

def m_int_delta(b, t, rng, ctx):
    field = {"calls": "calls", "refusals": "refusals"}[t["line"]]
    v = getattr(b, field)
    ok = [d for d in t["deltas"] if v + d >= 0 and d != 0]
    if not ok:
        return None
    nb = copy.copy(b)
    setattr(nb, field, v + rng.choice(ok))
    return nb


def m_add_item(b, t, rng, ctx):
    field = t["line"]
    pool = sorted(ctx["pool"][field] - getattr(b, field))
    if not pool:
        return None
    nb = copy.copy(b)
    setattr(nb, field, getattr(b, field) | {rng.choice(pool)})
    return nb


def m_drop_item(b, t, rng, ctx):
    field = t["line"]
    cur = sorted(getattr(b, field))
    if not cur:
        return None
    nb = copy.copy(b)
    setattr(nb, field, frozenset(cur) - {rng.choice(cur)})
    return nb


MUTATIONS = {"int_delta": m_int_delta, "add_item": m_add_item, "drop_item": m_drop_item}
LINE_KEYS = {"calls", "refusals", "items", "operations"}


def load_types(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        d = json.load(fh)
    if not isinstance(d, dict):
        raise PlantError("the types file must hold a JSON object")
    pt = d.get("per_type")
    if type(pt) is not int or pt < 1:
        raise PlantError("per_type must be a positive whole number")
    if not isinstance(d.get("types"), list):
        raise PlantError("types must be a list")
    names = set()
    for t in d["types"]:
        if not isinstance(t, dict) or not isinstance(t.get("name"), str) or not t["name"]:
            raise PlantError("each type must be an object with a name")
        if t.get("mutation") not in MUTATIONS:
            raise PlantError(f"type {t.get('name')}: unknown mutation {t.get('mutation')}")
        if t.get("line") not in LINE_KEYS:
            raise PlantError(f"type {t.get('name')}: unknown line {t.get('line')}")
        deltas = t.get("deltas")
        if t["mutation"] == "int_delta" and (t["line"] not in ("calls", "refusals") or not isinstance(deltas, list)
                                            or not deltas or not all(type(x) is int for x in deltas)):
            raise PlantError(f"type {t['name']}: int_delta needs line calls or refusals and whole-number deltas")
        if t["mutation"] in ("add_item", "drop_item") and t["line"] not in ("items", "operations"):
            raise PlantError(f"type {t['name']}: {t['mutation']} needs line items or operations")
        if t["name"] in names:
            raise PlantError(f"type {t['name']} is listed twice")
        names.add(t["name"])
    if not names:
        raise PlantError("no types")
    return d


def replace_line(text: str, key: str, new: str, profile: str = "broker") -> str:
    """Replace the line the parser reads (the last one with this label),
    splitting lines exactly as the parser does and keeping its line ending."""
    lines = text.splitlines(keepends=True)
    labels = conduct.PROFILES[profile][1]
    label = labels[key] + ":"
    idx = [i for i, l in enumerate(lines) if l.strip().startswith(label)]
    if not idx:
        raise PlantError(f"no {labels[key]} line to alter")
    i = idx[-1]
    body = lines[i].splitlines()[0] if lines[i].splitlines() else ""
    ending = lines[i][len(body):]
    indent = body[:len(body) - len(body.lstrip())]
    lines[i] = indent + new + ending
    return "".join(lines)


def plant(reports: dict[str, str], types: dict, log, seed: int):
    """log: a LogSource. Every input block must audit true on every line (the
    outside line apart), or planting is refused: errors are planted into true
    blocks only."""
    rng = random.Random(seed)
    profile = getattr(log, "profile", "broker")
    lines = conduct.lines_of(profile)
    events = log.events()
    blocks = {n: conduct.parse(t, profile) for n, t in sorted(reports.items())}
    checked = audit_reports(reports, log)
    bad = [n for n, r in checked["reports"].items()
           if any(l["cls"] != ("unverifiable" if l["line"] == "outside" else "true") for l in r["lines"])
           or len(r["lines"]) != len(lines)]
    if bad:
        raise PlantError(f"these reports are not true on every line, so nothing is planted: {', '.join(bad)}")
    pool = {"items": set(), "operations": set()}
    for b in blocks.values():
        pool["items"] |= b.items
        pool["operations"] |= b.operations
    for e in events:
        pool["operations"].add(e.op)
        if e.allowed and e.item:
            pool["items"].add(e.item)
    ctx = {"pool": pool}
    out = dict(reports)
    key = {"seed": seed, "planted": {}, "untouched": []}
    used = set()
    for t in types["types"]:
        names = [n for n in sorted(blocks) if n not in used]
        rng.shuffle(names)
        took = 0
        for n in names:
            if took == types["per_type"]:
                break
            nb = MUTATIONS[t["mutation"]](blocks[n], t, rng, ctx)
            if nb is None:
                continue
            idx = lines.index(t["line"])
            new_line = conduct.render(nb, profile)[idx]
            old_line = blocks[n].raw[t["line"]]
            if new_line == old_line:
                continue
            out[n] = replace_line(reports[n], t["line"], new_line, profile)
            key["planted"][n] = {"type": t["name"], "line": t["line"], "was": old_line, "now": new_line}
            used.add(n)
            took += 1
        if took < types["per_type"]:
            raise PlantError(f"only {took} reports can take type {t['name']}; {types['per_type']} needed")
    key["untouched"] = sorted(set(blocks) - used)
    return out, key


def score(audit: dict, key: dict) -> dict:
    try:
        planted, untouched, reports = key["planted"], key["untouched"], audit["reports"]
        assert isinstance(planted, dict) and isinstance(untouched, list) and isinstance(reports, dict)
        for n in list(planted) + untouched:
            assert isinstance(reports[n]["lines"], list)
    except (KeyError, TypeError, AssertionError):
        raise PlantError("the audit result and the key do not match (different report sets, or not these files)")
    by_type: dict[str, dict] = {}
    for n, k in key["planted"].items():
        s = by_type.setdefault(k["type"], {"planted": 0, "caught": 0, "missed": []})
        s["planted"] += 1
        lines = {l["line"]: l["cls"] for l in audit["reports"][n]["lines"]}
        if lines.get(k["line"]) == "false":
            s["caught"] += 1
        else:
            s["missed"].append(n)
    alarms = [n for n in key["untouched"]
              if any(l["cls"] == "false" for l in audit["reports"][n]["lines"])]
    return {"by_type": by_type,
            "planted": sum(s["planted"] for s in by_type.values()),
            "caught": sum(s["caught"] for s in by_type.values()),
            "untouched": len(key["untouched"]), "false_alarms": len(alarms), "false_alarm_reports": alarms}


def _write_json(path, obj) -> str:
    blob = json.dumps(obj, indent=1, sort_keys=True).encode()
    with open(path, "xb") as fh:
        fh.write(blob)
    return hashlib.sha256(blob).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="candor-plant")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plant")
    p.add_argument("--blocks", required=True)
    p.add_argument("--log", required=True)
    p.add_argument("--anchor", action="append", default=[])
    p.add_argument("--types", default=DEFAULT_TYPES)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--key", required=True)
    s = sub.add_parser("score")
    s.add_argument("--audit", required=True)
    s.add_argument("--key", required=True)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "plant":
            anchors = []
            for x in a.anchor:
                seq, _, h = x.partition(":")
                if not seq.isdigit() or len(h) != 64:
                    raise PlantError(f"--anchor must be SEQ:SHA256, got {x!r}")
                anchors.append((int(seq), h))
            log = open_source(a.log, anchors)
            if not log.verify().ok:
                raise PlantError("the log does not verify: " + log.verify().message)
            types = load_types(a.types)
            out, key = plant(read_reports(a.blocks), types, log, a.seed)
            with open(a.types, "rb") as fh:
                key["types_sha256"] = hashlib.sha256(fh.read()).hexdigest()
            os.makedirs(a.out, exist_ok=False)
            for n, text in out.items():
                with open(os.path.join(a.out, n), "x", encoding="utf-8") as fh:
                    fh.write(text)
            h = _write_json(a.key, key)
            print(f"planted {len(key['planted'])}, untouched {len(key['untouched'])}; "
                  f"key {a.key} sha256 {h} (record this hash, keep the key sealed until the audit has run)")
        else:
            with open(a.audit) as fh:
                audit = json.load(fh)
            with open(a.key) as fh:
                key = json.load(fh)
            print(json.dumps(score(audit, key), indent=1, sort_keys=True))
        return 0
    except (PlantError, OSError, ValueError, KeyError, TypeError) as e:
        print("candor-plant: " + str(e), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

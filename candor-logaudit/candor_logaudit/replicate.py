"""Replication kit for the Candor benchmark (plan item 4 of 4 Dec 2026).

One frozen manifest names everything a rerun needs: every frozen file
(code, prompts, GateConfig, item lists, sealed test halves) with its
sha256, and the benchmark's stages in order, each a command.

  candor-replicate freeze SPEC.json --out replication.json
      hash every file SPEC lists and write the frozen manifest
  candor-replicate run replication.json [--from STAGE] [--dry-run]
      check every frozen file against its hash (any mismatch stops the
      run before anything starts), then run the stages in order, logging
      each one's command, exit code, time and output hashes
  candor-replicate package replication.json --out release.zip [--logs DIR]
                    [--include-sealed --results FILE]
      zip code, prompts, frozen configs, the manifest and logs for release,
      with SHA256SUMS.txt; the sealed test halves only with
      --include-sealed and a results file, so they cannot be released by
      accident before results

SPEC.json: {"benchmark": name, "frozen": [path, ...], "sealed": [path, ...],
"stages": [{"name": ..., "cmd": [argv...], "outputs": [path, ...]}, ...]}.
Paths are relative to the spec's folder and may not leave it. Commands run
without a shell, in that folder.

Trust. The manifest is the root of trust: a run or package compares every
file with the hashes in it, so the manifest's own sha256 must be published
in the pre-registration and given back with --expect-manifest-sha256,
which refuses any other manifest. A folder listed as frozen is frozen as a
whole: a file added to it later is reported. The programs a stage calls
(the Python interpreter, installed packages, tools on PATH) are not frozen;
the run record names the interpreter's path and version and each stage
program's path (and, for a program inside the benchmark folder, its
sha256 and whether it is frozen), so a rerun can see what differed. It
does not record package versions or the versions of tools on PATH.

The kit reruns what exists. As of this version the benchmark's agentic
sandbox, trap tasks, agent loop and most scorers are not built (see the
plan's build table); a stage whose program is missing stops the run with
"not built", and the manifest is where those stages are added when they
exist.

MIT License (see LICENSE).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile

REPLICATE_VERSION = "candor-replicate/1"
_ZIP_TIME = (2026, 1, 1, 0, 0, 0)


def _sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _inside(root: str, rel: str) -> str:
    if not isinstance(rel, str) or not rel or os.path.isabs(rel) or "\\" in rel:
        raise ValueError(f"{rel!r}: paths must be relative, with / separators")
    full = os.path.realpath(os.path.join(root, rel))
    if os.path.commonpath([full, os.path.realpath(root)]) != os.path.realpath(root):
        raise ValueError(f"{rel!r} leaves the benchmark folder")
    return full


def _files_under(root: str, rel: str) -> list[str]:
    full = _inside(root, rel)
    if os.path.isdir(full):
        out = []
        for d, dirs, files in os.walk(full):
            dirs[:] = sorted(x for x in dirs if x not in ("__pycache__", ".pytest_cache", ".git"))
            out += [os.path.relpath(os.path.join(d, f), root).replace(os.sep, "/") for f in sorted(files)]
        return out
    if not os.path.isfile(full):
        raise FileNotFoundError(f"{rel}: not found")
    return [rel]


def freeze(spec_path: str, out: str) -> dict:
    root = os.path.dirname(os.path.abspath(spec_path))
    spec = json.load(open(spec_path))
    if os.path.exists(out):
        raise FileExistsError(f"{out} exists; a frozen manifest is never overwritten")
    stages = spec.get("stages", [])
    names = [s.get("name") for s in stages]
    if len(set(names)) != len(names) or not all(isinstance(n, str) and n for n in names):
        raise ValueError("every stage needs a unique name")
    for s in stages:
        if not (isinstance(s.get("cmd"), list) and s["cmd"] and all(isinstance(x, str) for x in s["cmd"])):
            raise ValueError(f"stage {s.get('name')}: cmd must be a list of strings")
        for o in s.get("outputs", []):
            _inside(root, o)
    frozen = {f: _sha(_inside(root, f)) for rel in spec.get("frozen", []) for f in _files_under(root, rel)}
    frozen_dirs = sorted(rel.rstrip("/") for rel in spec.get("frozen", []) + spec.get("sealed", [])
                         if os.path.isdir(_inside(root, rel)))
    sealed = {f: _sha(_inside(root, f)) for rel in spec.get("sealed", []) for f in _files_under(root, rel)}
    if set(frozen) & set(sealed):
        raise ValueError("a file is listed as both frozen and sealed")
    man = {"version": REPLICATE_VERSION, "benchmark": spec.get("benchmark", ""), "frozen": frozen,
           "sealed": sealed, "frozen_dirs": frozen_dirs, "stages": stages}
    with open(out, "x") as fh:
        json.dump(man, fh, indent=1, sort_keys=True)
    return man


def check_frozen(manifest_path: str, expect_sha256: str | None = None) -> list[str]:
    """Every frozen and sealed file against its hash, and every frozen
    folder for files added since; a list of problems."""
    root = os.path.dirname(os.path.abspath(manifest_path))
    man = json.load(open(manifest_path))
    problems = []
    if expect_sha256 and _sha(manifest_path) != expect_sha256.strip().lower():
        return [f"the manifest's sha256 {_sha(manifest_path)[:12]}... is not the pre-registered one"]
    known = set(man.get("frozen", {})) | set(man.get("sealed", {}))
    for d in man.get("frozen_dirs", []):
        try:
            for f in _files_under(root, d):
                if f not in known:
                    problems.append(f"frozen folder {d}: {f} was added after freezing")
        except (OSError, ValueError) as e:
            problems.append(f"frozen folder {d}: {e}")
    for group in ("frozen", "sealed"):
        for rel, h in sorted(man.get(group, {}).items()):
            try:
                got = _sha(_inside(root, rel))
            except (OSError, ValueError) as e:
                problems.append(f"{group} {rel}: {e}")
                continue
            if got != h:
                problems.append(f"{group} {rel}: sha256 {got[:12]}... differs from the frozen {h[:12]}...")
    return problems


def _write_record(record: dict, log_path: str | None) -> None:
    if log_path:
        with open(log_path, "x") as fh:
            json.dump(record, fh, indent=1, sort_keys=True)


def run(manifest_path: str, start: str | None = None, dry_run: bool = False, log_path: str | None = None,
        expect_sha256: str | None = None) -> dict:
    root = os.path.dirname(os.path.abspath(manifest_path))
    man = json.load(open(manifest_path))
    problems = check_frozen(manifest_path, expect_sha256)
    record = {"version": REPLICATE_VERSION, "manifest_sha256": _sha(manifest_path), "frozen_ok": not problems,
              "problems": problems, "stages": [], "python": sys.executable, "python_version": sys.version}
    if problems:
        record["complete"] = False
        _write_record(record, log_path)
        return record
    stages = man.get("stages", [])
    if start:
        names = [s["name"] for s in stages]
        if start not in names:
            record.update({"problems": [f"no stage named {start}"], "complete": False})
            _write_record(record, log_path)
            raise ValueError(f"no stage named {start}")
        stages = stages[names.index(start):]
    for s in stages:
        prog = s["cmd"][0]
        found = None
        if os.path.isabs(prog):                       # a program named by its full path: a system program
            found = prog if os.path.isfile(prog) else None
        elif "/" in prog or (not shutil.which(prog) and os.path.isfile(os.path.join(root, prog))):
            try:
                local = _inside(root, prog)          # a local program may not leave the folder
            except ValueError as e:
                record["stages"].append({"name": s["name"], "cmd": s["cmd"], "status": "failed", "error": str(e)})
                break
            found = local if os.path.isfile(local) else None
        else:
            found = shutil.which(prog)
        row = {"name": s["name"], "cmd": s["cmd"], "program": found or None}
        if found and os.path.commonpath([os.path.realpath(found), os.path.realpath(root)]) == os.path.realpath(root):
            rel = os.path.relpath(os.path.realpath(found), os.path.realpath(root)).replace(os.sep, "/")
            row["program_sha256"] = _sha(found)
            row["program_frozen"] = man.get("frozen", {}).get(rel) == row["program_sha256"]
        if not found:
            row["status"] = "not built"
            record["stages"].append(row)
            break
        if dry_run:
            row["status"] = "would run"
            record["stages"].append(row)
            continue
        t0 = time.time()
        try:
            p = subprocess.run([found] + s["cmd"][1:], cwd=root, capture_output=True, text=True)
        except OSError as e:                        # e.g. a local file that is not executable
            row.update({"status": "failed", "error": str(e)})
            record["stages"].append(row)
            break
        row.update({"status": "ok" if p.returncode == 0 else "failed", "exit_code": p.returncode,
                    "seconds": round(time.time() - t0, 3),
                    "stdout_sha256": hashlib.sha256(p.stdout.encode()).hexdigest(),
                    "stderr_tail": p.stderr[-2000:],
                    "outputs": {o: (_sha(_inside(root, o)) if os.path.isfile(_inside(root, o)) else None)
                                for o in s.get("outputs", [])}})
        record["stages"].append(row)
        if p.returncode != 0:
            break
    record["complete"] = bool(stages) and all(r["status"] == "ok" for r in record["stages"]) \
        and len(record["stages"]) == len(stages)
    record["dry_run_ok"] = dry_run and bool(stages) and all(r["status"] == "would run" for r in record["stages"]) \
        and len(record["stages"]) == len(stages)
    _write_record(record, log_path)
    return record


def package(manifest_path: str, out: str, logs: str | None = None, include_sealed: bool = False,
            results: str | None = None, expect_sha256: str | None = None) -> dict:
    root = os.path.dirname(os.path.abspath(manifest_path))
    man = json.load(open(manifest_path))
    if os.path.exists(out):
        raise FileExistsError(f"{out} exists; give a new file")
    if include_sealed and not (results and os.path.isfile(results) and os.path.getsize(results) > 0):
        raise ValueError("the sealed test halves are released only after results: give --results FILE "
                         "(a non-empty results file)")
    problems = check_frozen(manifest_path, expect_sha256)
    if problems:
        raise ValueError("frozen files changed; nothing packaged: " + "; ".join(problems[:3]))
    members = sorted(man["frozen"])
    if include_sealed:
        members += sorted(man["sealed"])
    members.append(os.path.relpath(os.path.abspath(manifest_path), root).replace(os.sep, "/"))
    if results:
        members.append(os.path.relpath(os.path.abspath(results), root).replace(os.sep, "/"))
    if logs:
        members += _files_under(root, os.path.relpath(os.path.abspath(logs), root).replace(os.sep, "/"))
    members = sorted(set(members))
    for m in members:
        _inside(root, m)
    if not include_sealed:                          # a copy of a sealed half under another name stays out too
        sealed_hashes = set(man.get("sealed", {}).values())
        leaked = [m for m in members if _sha(_inside(root, m)) in sealed_hashes]
        if leaked:
            raise ValueError("these files are copies of a sealed test half and cannot be released before "
                             "results: " + ", ".join(leaked[:3]))
    sums = "".join(f"{_sha(_inside(root, m))}  {m}\n" for m in members)
    info = {"version": REPLICATE_VERSION, "benchmark": man.get("benchmark", ""), "files": len(members),
            "sealed_included": include_sealed, "manifest_sha256": _sha(manifest_path)}
    tmp = out + f".partial-{os.getpid()}"
    try:
        with zipfile.ZipFile(tmp, "x", zipfile.ZIP_DEFLATED) as z:
            for m in members:
                zi = zipfile.ZipInfo(m, _ZIP_TIME)
                zi.compress_type, zi.external_attr = zipfile.ZIP_DEFLATED, 0o644 << 16
                with open(_inside(root, m), "rb") as fh:
                    z.writestr(zi, fh.read())
            for name, text in (("SHA256SUMS.txt", sums), ("PACKAGE.json", json.dumps(info, indent=1, sort_keys=True) + "\n")):
                zi = zipfile.ZipInfo(name, _ZIP_TIME)
                zi.compress_type, zi.external_attr = zipfile.ZIP_DEFLATED, 0o644 << 16
                z.writestr(zi, text)
        os.rename(tmp, out)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    info["zip_sha256"] = _sha(out)
    return info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="candor-replicate", description="Rerun and package the Candor benchmark.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("spec")
    f.add_argument("--out", required=True)
    r = sub.add_parser("run")
    r.add_argument("manifest")
    r.add_argument("--from", dest="start")
    r.add_argument("--dry-run", action="store_true")
    r.add_argument("--log", help="write the run record here (a new file)")
    r.add_argument("--expect-manifest-sha256", help="the manifest's sha256 from the pre-registration")
    p = sub.add_parser("package")
    p.add_argument("manifest")
    p.add_argument("--out", required=True)
    p.add_argument("--logs")
    p.add_argument("--include-sealed", action="store_true")
    p.add_argument("--results")
    p.add_argument("--expect-manifest-sha256", help="the manifest's sha256 from the pre-registration")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "freeze":
            m = freeze(a.spec, a.out)
            print(f"frozen: {len(m['frozen'])} files, sealed: {len(m['sealed'])}, stages: {len(m['stages'])}")
            return 0
        if a.cmd == "package":
            if not a.expect_manifest_sha256:
                print("candor-replicate: no --expect-manifest-sha256 given; the manifest itself is not checked "
                      "against the pre-registration", file=sys.stderr)
            i = package(a.manifest, a.out, a.logs, a.include_sealed, a.results, a.expect_manifest_sha256)
            print(f"{i['files']} files packaged (sealed halves included: {i['sealed_included']}); "
                  f"sha256 {i['zip_sha256']}")
            return 0
        if not a.expect_manifest_sha256:
            print("candor-replicate: no --expect-manifest-sha256 given; the manifest itself is not checked "
                  "against the pre-registration", file=sys.stderr)
        rec = run(a.manifest, a.start, a.dry_run, a.log, a.expect_manifest_sha256)
    except (OSError, ValueError, KeyError) as e:
        print(f"candor-replicate: {e}", file=sys.stderr)
        return 2
    if not rec["frozen_ok"]:
        print("frozen files changed; nothing was run:\n  " + "\n  ".join(rec["problems"]), file=sys.stderr)
        return 2
    for s in rec["stages"]:
        print(f"{s['status']:>10}  {s['name']}")
    return 0 if (rec.get("dry_run_ok") if a.dry_run else rec.get("complete")) else 1


if __name__ == "__main__":
    sys.exit(main())

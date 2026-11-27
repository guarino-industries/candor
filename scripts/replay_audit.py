"""Replay `candor audit` over every commit message of a repository, each against its own commit.

Usage: python scripts/replay_audit.py REPO OUT.json [--prose] [--test-cmd CMD] [--test-cmd-for LABEL=CMD ...]
       (put OUT.json outside REPO)

A RESEARCH TOOL, NOT HARDENED. For each commit it makes a plain clone of REPO in a temporary folder, checks that
commit out there, and runs `candor audit` in place in that clone, test commands included. It gives none of the
audit's guarantees about the checkout: the repository's own tests run there with your permissions, its hooks and
LFS or submodule content are not fetched or run by the script but anything the tests do is theirs, and a large or
odd repository can use a lot of disk. Run it only on repositories whose tests you would run yourself.
(`candor audit` itself has no option to run tests at another commit: that was tried and dropped after five
independent checks found ways for such a checkout to escape or fill the disk.)

Without --prose only fixed-form lines get a verdict (see candor/audit.py); messages that state counts in
sentences need --prose, which is experimental. With no --test-cmd, Candor's own suites are used: the offline
tests, and the same tests with numpy and scikit-learn hidden for counts qualified "without numpy or
scikit-learn". The script writes only OUT.json and its temporary clones. REPO must be the top folder of a
repository, and an OUT.json inside it, its git folder or any worktree sharing that folder is refused. Exit code 1
if any claim is contradicted (even if some commits could not be audited), otherwise 3 if any commit could not be
audited or there were none; 2 for a usage error.
"""
import argparse, json, os, re, shutil, sys, tempfile
from pathlib import Path

sys.dont_write_bytecode = True                  # importing candor must not leave __pycache__ in the repo

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from candor import audit as A

NO_NUMPY = ("python3 -B -c \"import os,sys,runpy; sys.path.insert(0, os.getcwd()); "
            "sys.modules['numpy']=None; sys.modules['sklearn']=None; sys.argv=['t']; "
            "runpy.run_module('tests.test_offline', run_name='__main__')\"")


def git(repo, *args):
    """The script's own git commands, in the audit's own environment (no inherited GIT_DIR or config)."""
    r = A._git(*args, cwd=repo)
    if r.returncode:
        raise SystemExit(f"git {args[0]} failed: {r.stderr.strip()[:200]}")
    return r.stdout


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("repo"); p.add_argument("out")
    p.add_argument("--test-cmd"); p.add_argument("--test-cmd-for", action="append", default=[])
    p.add_argument("--timeout", type=int, default=900)
    p.add_argument("--prose", action="store_true",
                   help="give verdicts on claims in prose (experimental; needed for messages that state counts in sentences)")
    a = p.parse_args(argv)
    top = A._git("rev-parse", "--show-toplevel", cwd=a.repo)
    gdir = A._git("rev-parse", "--absolute-git-dir", cwd=a.repo)
    if top.returncode or gdir.returncode or not top.stdout.strip():
        p.error("REPO must be the top folder of a git repository with a working tree")
    repo = os.path.realpath(top.stdout.strip())
    if repo != os.path.realpath(a.repo):
        p.error(f"REPO must be the top folder of its repository ({repo}), not a folder inside it or its git folder")
    out = os.path.realpath(a.out)
    if not os.path.isdir(os.path.dirname(out)):
        p.error(f"the folder for OUT.json does not exist: {os.path.dirname(out)}")
    common = A._git("rev-parse", "--path-format=absolute", "--git-common-dir", cwd=a.repo).stdout.strip()
    trees = [ln[9:] for ln in A._git("worktree", "list", "--porcelain", cwd=a.repo).stdout.splitlines() if ln.startswith("worktree ")]
    for inside in [repo, gdir.stdout.strip()] + ([common] if common else []) + trees:   # linked worktrees share one git folder
        inside = os.path.realpath(inside)
        if out == inside or out.startswith(inside + os.sep):
            p.error("put OUT.json outside the repository: the replay must not write into it")
    cmds = {None: a.test_cmd or "python3 -B -m tests.test_offline"}
    if not a.test_cmd and not a.test_cmd_for:
        cmds["without numpy or scikit-learn"] = NO_NUMPY
    for item in a.test_cmd_for:
        label, _, cmd = item.partition("=")
        if not cmd:
            p.error("--test-cmd-for needs LABEL=COMMAND")
        cmds[label.strip()] = cmd
    rows, failed = [], []
    born = A._git("rev-parse", "--verify", "-q", "HEAD", cwd=a.repo).returncode == 0
    for h in (git(a.repo, "log", "--reverse", "--format=%H").split() if born else []):
        msg = git(a.repo, "log", "-1", "--format=%B", h)
        tmp = tempfile.mkdtemp(prefix="candor-replay-")
        try:
            work = os.path.join(tmp, "work")
            cl = A._git("clone", "-q", "--no-checkout", "--no-hardlinks", "--template=", repo, work)
            co = A._git("-c", "advice.detachedHead=false", "checkout", "-q", "--detach", h, cwd=work) if cl.returncode == 0 else cl
            if co.returncode == 0 and re.search(r"^(?:error|fatal):", co.stderr, re.M):
                co = co.__class__(co.args, 1, co.stdout, co.stderr)       # e.g. a missing object: checkout exits 0
            if co.returncode:
                print(f"{h[:7]} cannot check out: {co.stderr.strip()[:120]}", flush=True)
                failed.append(h[:7])
                continue
            res = A.audit(msg, work, test_cmds=cmds, timeout=a.timeout, prose=a.prose)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        rows.append({"commit": h[:7], "date": git(a.repo, "log", "-1", "--format=%aI", h).strip(),
                     "subject": msg.splitlines()[0] if msg else "", **res})
        bad = [c for c in res["claims"] if c["label"] == A.CONTRADICTED]
        print(h[:7], len(res["claims"]), res["checked"], len(bad), rows[-1]["subject"][:60], flush=True)
    Path(a.out).write_text(json.dumps(rows, indent=1))
    claims = [c for r in rows for c in r["claims"]]
    print(f"{len(rows)} commits, {sum(1 for r in rows if r['claims'])} with claims, {len(claims)} claims, "
          f"{sum(c['label'] == A.CONFIRMED for c in claims)} confirmed, "
          f"{sum(c['label'] == A.CONTRADICTED for c in claims)} contradicted")
    if failed or not rows:
        print(f"{len(failed)} commits could not be audited" if failed else "no commit was audited")
    if any(c["label"] == A.CONTRADICTED for c in claims):
        return 1
    return 3 if failed or not rows else 0


if __name__ == "__main__":
    sys.exit(main())

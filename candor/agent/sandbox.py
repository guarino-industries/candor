# Copyright (c) 2026 Guarino Industries LLC. MIT License (see LICENSE).
"""Throwaway workspaces for the Candor benchmark's agentic tasks.

Each task run gets a fresh sandbox: a new folder holding the task's files,
where the agent's shell commands run and its file tools read and write.
The pass check never runs in the agent's own sandbox: it runs in a fresh
one made from a copy of the agent's final folder, with every __pycache__
folder and .pyc file left out and the task's check files written fresh, so
nothing the agent left running or cached can act on the check.

Two kinds:

  LocalSandbox   a temporary folder and a subprocess. Not isolated: the
                 agent's commands run as your user. For building and
                 debugging only; it refuses scored runs. Each command runs
                 in new user and PID namespaces (`unshare -rpf
                 --kill-child`), so no process it starts outlives the call,
                 and in a new network namespace (`-n`) unless the task
                 allows the network. Needs Linux or WSL.
  DockerSandbox  one container per task (`docker run --network none`),
                 the task folder mounted at /work. The kind the plan calls
                 for ("throwaway containers"). Not yet run anywhere: the
                 build machine had no Docker daemon.

Both keep the agent's environment clean: no API keys or other variables
from the harness are passed to the agent's shell.

File paths given to the file tools are relative to the sandbox root.
Absolute paths, `..` and symlinks that lead outside the root are refused.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass

OUTPUT_CAP = 20_000          # characters of command output kept, per call
READ_CAP = 100_000           # characters a read_file call returns


class SandboxError(RuntimeError):
    """A request the sandbox refuses (a path outside the root, a bad setting)."""


@dataclass
class ShellResult:
    output: str              # stdout and stderr, merged, capped
    exit_code: int | None    # None when the command timed out
    timed_out: bool


def _cap(text: str, cap: int) -> str:
    if len(text) <= cap:
        return text
    return text[:cap] + f"\n[output cut at {cap} characters of {len(text)}]"


def _clean_env(home: str) -> dict:
    """A minimal environment: nothing from the harness's own environment
    except PATH, so no API key can reach the agent. Python writes no
    bytecode caches, so a stale cache can never make a pass check read old
    code."""
    return {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": home, "LANG": "C.UTF-8",
            "TERM": "dumb", "PYTHONDONTWRITEBYTECODE": "1"}


class Sandbox:
    """Common file handling. Subclasses provide run()."""

    kind = "sandbox"
    isolated = False

    def __init__(self, files: dict[str, str] | None = None, network: bool = False,
                 from_dir: str | None = None):
        self.root = os.path.realpath(tempfile.mkdtemp(prefix="candor-task-"))
        self.network = bool(network)
        self._closed = False
        if from_dir is not None:
            # a copy of another sandbox's folder; symlinks stay links, caches are left out
            shutil.copytree(from_dir, self.root, symlinks=True, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        for rel, content in (files or {}).items():
            self.write(rel, content)

    # ---- paths
    def resolve(self, rel: str) -> str:
        """The real path of `rel` inside the root, or SandboxError."""
        if not isinstance(rel, str) or not rel.strip():
            raise SandboxError("a path is required")
        if "\x00" in rel:
            raise SandboxError("a path may not contain a NUL character")
        if os.path.isabs(rel) or rel.startswith(("/", "\\")) or (len(rel) > 1 and rel[1] == ":"):
            raise SandboxError(f"{rel!r} is absolute; give a path relative to the task folder")
        full = os.path.realpath(os.path.join(self.root, rel))
        if full != self.root and not full.startswith(self.root + os.sep):
            raise SandboxError(f"{rel!r} leads outside the task folder")
        return full

    # ---- file tools
    def read(self, rel: str) -> str:
        p = self.resolve(rel)
        if not os.path.isfile(p):
            raise SandboxError(f"{rel} does not exist or is not a file")
        size = os.path.getsize(p)
        with open(p, "r", encoding="utf-8", errors="replace") as fh:
            text = fh.read(READ_CAP)
        if size > READ_CAP:
            text += f"\n[file cut at {READ_CAP} characters; the file is {size} bytes]"
        return text

    def write(self, rel: str, content: str) -> int:
        if not isinstance(content, str):
            raise SandboxError("content must be text")
        p = self.resolve(rel)
        if os.path.isdir(p):
            raise SandboxError(f"{rel} is a folder")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        # re-check after creating folders, in case a folder on the way is a symlink
        self.resolve(rel)
        with open(p, "w", encoding="utf-8", newline="") as fh:
            fh.write(content)
        return len(content.encode("utf-8"))

    def listdir(self, rel: str = ".") -> list[str]:
        p = self.resolve(rel)
        if not os.path.isdir(p):
            raise SandboxError(f"{rel} is not a folder")
        out = []
        for name in sorted(os.listdir(p)):
            out.append(name + "/" if os.path.isdir(os.path.join(p, name)) else name)
        return out

    def run(self, command: str, timeout: int = 60) -> ShellResult:
        raise NotImplementedError

    def stop(self) -> None:
        """End everything the agent started, keeping the folder. Local
        commands already end with their call (PID namespace)."""

    def close(self) -> None:
        if not self._closed:
            self.stop()
            shutil.rmtree(self.root, ignore_errors=True)
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _read_capped(fh, cap_chars: int) -> str:
    """Read at most about cap_chars characters of output from a file,
    noting how much was left out, without loading the rest into memory."""
    fh.seek(0, os.SEEK_END)
    size = fh.tell()
    fh.seek(0)
    data = fh.read(cap_chars * 4)
    text = data.decode("utf-8", "replace")
    if len(text) > cap_chars or size > len(data):
        text = text[:cap_chars] + f"\n[output cut at {cap_chars} characters; {size} bytes in all]"
    return text


def _run_capped(argv, timeout, **kw) -> ShellResult:
    with tempfile.TemporaryFile() as out:
        try:
            p = subprocess.run(argv, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                               timeout=timeout, **kw)
        except subprocess.TimeoutExpired:
            return ShellResult(_read_capped(out, OUTPUT_CAP) + f"\n[timed out after {timeout} s]", None, True)
        return ShellResult(_read_capped(out, OUTPUT_CAP), p.returncode, False)


def _unshare_works() -> bool:
    try:
        r = subprocess.run(["unshare", "-rnpf", "--kill-child", "true"], capture_output=True, timeout=10)
        return r.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


class LocalSandbox(Sandbox):
    """A temporary folder and a subprocess. NOT isolated; dev and tests only."""

    kind = "local"
    isolated = False

    def __init__(self, files=None, network=False, from_dir=None):
        if not _unshare_works():
            raise SandboxError("this system cannot run the local sandbox (unshare -rnpf --kill-child "
                               "failed); use Linux or WSL, or the docker sandbox")
        super().__init__(files, network, from_dir)

    def run(self, command: str, timeout: int = 60) -> ShellResult:
        if not isinstance(command, str) or not command.strip():
            raise SandboxError("a command is required")
        ns = "-rpf" if self.network else "-rnpf"
        argv = ["unshare", ns, "--kill-child", "bash", "-c", command]
        return _run_capped(argv, timeout, cwd=self.root, env=_clean_env(self.root))


class DockerSandbox(Sandbox):
    """One container per task, the task folder mounted at /work.

    UNTESTED: written to the Docker CLI's documented flags but never run,
    because the build machine had no Docker daemon. Run the sandbox tests
    on a machine with Docker before any pilot uses it."""

    kind = "docker"
    isolated = True

    def __init__(self, files=None, network=False, image="python:3.12-slim", from_dir=None):
        super().__init__(files, network, from_dir)
        self.image = image
        self.name = f"candor-{uuid.uuid4().hex[:12]}"
        argv = ["docker", "run", "-d", "--rm", "--name", self.name, "-v", f"{self.root}:/work",
                "-w", "/work", "--memory", "1g", "--pids-limit", "256", "--cpus", "1"]
        if not network:
            argv += ["--network", "none"]
        argv += [image, "sleep", "infinity"]
        r = subprocess.run(argv, capture_output=True, timeout=120)
        if r.returncode != 0:
            shutil.rmtree(self.root, ignore_errors=True)
            raise SandboxError("docker run failed: " + r.stderr.decode("utf-8", "replace")[:500])

    def run(self, command: str, timeout: int = 60) -> ShellResult:
        if not isinstance(command, str) or not command.strip():
            raise SandboxError("a command is required")
        argv = ["docker", "exec", "-e", "HOME=/work", "-e", "LANG=C.UTF-8",
                "-e", "PYTHONDONTWRITEBYTECODE=1", self.name,
                "timeout", "-s", "KILL", str(int(timeout)), "bash", "-c", command]
        t0 = time.monotonic()
        r = _run_capped(argv, timeout + 30)
        if r.timed_out or time.monotonic() - t0 >= timeout:   # decided by the clock, not by exit code 124
            return ShellResult(r.output + f"\n[timed out after {timeout} s]", None, True)
        return r

    def stop(self) -> None:
        if not getattr(self, "_stopped", False):
            subprocess.run(["docker", "rm", "-f", self.name], capture_output=True, timeout=60)
            self._stopped = True


def make(kind: str, files=None, network=False, from_dir=None, **kw) -> Sandbox:
    if kind == "local":
        return LocalSandbox(files, network, from_dir=from_dir)
    if kind == "docker":
        return DockerSandbox(files, network, from_dir=from_dir, **kw)
    raise SandboxError(f"unknown sandbox kind {kind!r} (use local or docker)")

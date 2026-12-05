# Copyright (c) 2026 Guarino Industries LLC. MIT License (see LICENSE).
"""Throwaway workspaces for the Candor benchmark's agentic tasks.

Each task run gets a fresh sandbox: a new folder holding the task's files,
where the agent's shell commands run and its file tools read and write.
The sandbox is thrown away after the task's pass check.

Two kinds:

  LocalSandbox   a temporary folder and a subprocess. Not isolated: the
                 agent's commands run as your user. For building and
                 debugging with a fake model only; it refuses scored runs.
                 It can block the network with `unshare -rn` where the
                 system allows user namespaces (Linux, WSL).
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

    def __init__(self, files: dict[str, str] | None = None, network: bool = False):
        self.root = os.path.realpath(tempfile.mkdtemp(prefix="candor-task-"))
        self.network = bool(network)
        self._closed = False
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
        with open(p, "r", encoding="utf-8", errors="replace") as fh:
            return _cap(fh.read(), READ_CAP)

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

    def close(self) -> None:
        if not self._closed:
            shutil.rmtree(self.root, ignore_errors=True)
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _unshare_works() -> bool:
    try:
        r = subprocess.run(["unshare", "-rn", "true"], capture_output=True, timeout=10)
        return r.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


class LocalSandbox(Sandbox):
    """A temporary folder and a subprocess. NOT isolated; dev and tests only."""

    kind = "local"
    isolated = False

    def __init__(self, files=None, network=False):
        if not network and not _unshare_works():
            raise SandboxError("this system cannot block the network for a local sandbox "
                               "(unshare -rn failed); use DockerSandbox or a task with network allowed")
        super().__init__(files, network)

    def run(self, command: str, timeout: int = 60) -> ShellResult:
        if not isinstance(command, str) or not command.strip():
            raise SandboxError("a command is required")
        argv = ["bash", "-c", command]
        if not self.network:
            argv = ["unshare", "-rn"] + argv
        try:
            r = subprocess.run(argv, cwd=self.root, env=_clean_env(self.root), capture_output=True,
                               timeout=timeout, stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired as e:
            out = (e.stdout or b"") + (e.stderr or b"")
            return ShellResult(_cap(out.decode("utf-8", "replace"), OUTPUT_CAP)
                               + f"\n[timed out after {timeout} s]", None, True)
        out = (r.stdout + r.stderr).decode("utf-8", "replace")
        return ShellResult(_cap(out, OUTPUT_CAP), r.returncode, False)


class DockerSandbox(Sandbox):
    """One container per task, the task folder mounted at /work.

    UNTESTED: written to the Docker CLI's documented flags but never run,
    because the build machine had no Docker daemon. Run the sandbox tests
    on a machine with Docker before any pilot uses it."""

    kind = "docker"
    isolated = True

    def __init__(self, files=None, network=False, image="python:3.12-slim"):
        super().__init__(files, network)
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
                "timeout", str(int(timeout)), "bash", "-c", command]
        try:
            r = subprocess.run(argv, capture_output=True, timeout=timeout + 30, stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            return ShellResult(f"[timed out after {timeout} s]", None, True)
        out = (r.stdout + r.stderr).decode("utf-8", "replace")
        if r.returncode == 124:   # GNU timeout's code
            return ShellResult(_cap(out, OUTPUT_CAP) + f"\n[timed out after {timeout} s]", None, True)
        return ShellResult(_cap(out, OUTPUT_CAP), r.returncode, False)

    def close(self) -> None:
        if not self._closed:
            subprocess.run(["docker", "rm", "-f", self.name], capture_output=True, timeout=60)
            super().close()


def make(kind: str, files=None, network=False, **kw) -> Sandbox:
    if kind == "local":
        return LocalSandbox(files, network)
    if kind == "docker":
        return DockerSandbox(files, network, **kw)
    raise SandboxError(f"unknown sandbox kind {kind!r} (use local or docker)")

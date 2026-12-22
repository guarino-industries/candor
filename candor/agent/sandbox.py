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
import re
import shutil
import stat
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass

OUTPUT_CAP = 20_000          # characters of command output kept, per call
READ_CAP = 100_000           # characters a read_file call returns
LIST_CAP = 1_000             # entries a list_dir call returns
COPY_BYTES_CAP = 512 * 2**20 # apparent size the check's copy of a folder may reach
COPY_FILES_CAP = 20_000      # files and folders it may hold
COPY_DEPTH_CAP = 64          # folder depth it may reach
SAFE_PATH = "/usr/local/bin:/usr/bin:/bin"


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
    """A minimal environment with a fixed PATH and nothing from the
    harness's own environment, so no API key can reach the agent and no
    folder the harness happens to have on its PATH is searched. Python is
    told not to write bytecode caches; that does not stop it reading them,
    which is why the check's copy leaves caches out."""
    return {"PATH": SAFE_PATH, "HOME": home, "LANG": "C.UTF-8",
            "TERM": "dumb", "PYTHONDONTWRITEBYTECODE": "1"}


def _chmod_dir_nofollow(name, dir_fd):
    """Make the folder `name` (in dir_fd) 0700 without following a link put in its place: it is opened
    with O_PATH (which needs no read permission) and changed through /proc. Without O_PATH or /proc,
    the plain chmod is used after checking the entry is a folder, not a link."""
    o_path = getattr(os, "O_PATH", 0)
    if o_path and os.path.isdir("/proc/self/fd"):
        pfd = os.open(name, o_path | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=dir_fd)
        try:
            os.chmod(f"/proc/self/fd/{pfd}", 0o700)
        finally:
            os.close(pfd)
        return
    if stat.S_ISDIR(os.stat(name, dir_fd=dir_fd, follow_symlinks=False).st_mode):
        os.chmod(name, 0o700, dir_fd=dir_fd)


def _remove(root: str) -> bool:
    """Remove a sandbox folder, even where the agent took away permissions.
    Returns True when the folder is gone.

    Works one folder at a time through file descriptors (never by path
    below the root, so no path can grow too long), without recursion (so
    no nesting depth can raise RecursionError), holding at most two
    descriptors at once, and reading each folder once (so the time grows
    with the number of entries, not its square). Only the folder and what
    lies inside it are touched: folder modes are reset only on entries
    that lstat shows are real folders, never through a symlink and never
    on the folder above. If the agent replaced the folder with a symlink
    or a file, only that entry is removed. Never raises: what cannot be
    removed is left, and the caller records it."""
    try:
        st = os.lstat(root)
    except FileNotFoundError:
        return True
    except OSError:
        return False
    if not stat.S_ISDIR(st.st_mode):
        try:
            os.unlink(root)
            return True
        except OSError:
            return False
    try:
        os.chmod(root, 0o700)
    except OSError:
        pass
    try:
        fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError:
        return False

    def empty_files(dfd) -> list[str]:
        """Unlink everything in the folder that is not a folder; return
        the names of its subfolders."""
        subs = []
        try:
            with os.scandir(dfd) as it:
                entries = list(it)
        except OSError:
            return subs
        for e in entries:
            try:
                est = os.stat(e.name, dir_fd=dfd, follow_symlinks=False)
            except OSError:
                continue
            if stat.S_ISDIR(est.st_mode):
                subs.append(e.name)
                continue
            try:
                os.unlink(e.name, dir_fd=dfd)
            except OSError:
                pass
        return subs

    # one entry per level from the root down: (this folder's name in its parent, subfolders still to visit)
    levels = [(None, empty_files(fd))]
    try:
        while levels:
            name, pending = levels[-1]
            if pending:
                child_name = pending.pop()
                try:
                    _chmod_dir_nofollow(child_name, fd)
                    child = os.open(child_name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                except OSError:
                    continue           # left in place; removing its parent will fail and be reported
                os.close(fd)
                fd = child
                levels.append((child_name, empty_files(fd)))
                continue
            levels.pop()
            if name is None:
                break                  # back at the root
            try:
                parent = os.open("..", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            except OSError:
                break
            os.close(fd)
            fd = parent
            try:
                os.rmdir(name, dir_fd=fd)
            except OSError:
                pass
    finally:
        os.close(fd)
    try:
        os.rmdir(root)
        return True
    except OSError:
        return not os.path.lexists(root)

def _copy_tree(src: str, dst: str) -> None:
    """Copy an agent's folder for its pass check.

    Regular files, folders and symlinks (copied as links) only; pipes,
    sockets and devices are left out, as are __pycache__ folders and .pyc
    files. Folders are made writable and files keep only their execute bit,
    whatever modes the agent set. The copy stops with SandboxError past
    COPY_BYTES_CAP bytes of apparent size (a sparse file counts at full
    size), COPY_FILES_CAP entries or COPY_DEPTH_CAP levels, so an agent
    cannot fill the disk or stall the harness through its folder."""
    st = os.lstat(src)
    if not stat.S_ISDIR(st.st_mode):
        raise SandboxError("the task folder was replaced by a symlink or a file; not copied for the check")
    total, count = 0, 0
    stack = [("", 0)]
    while stack:
        rel, depth = stack.pop()
        if depth > COPY_DEPTH_CAP:
            raise SandboxError(f"the folder is deeper than {COPY_DEPTH_CAP} levels; not copied for the check")
        entries = []
        with os.scandir(os.path.join(src, rel) if rel else src) as it:
            for e in it:                       # stop reading at the cap, not after the whole listing
                entries.append(e)
                if count + len(entries) > COPY_FILES_CAP:
                    raise SandboxError(f"the folder holds more than {COPY_FILES_CAP} entries; "
                                       "not copied for the check")
        entries.sort(key=lambda e: e.name)
        for e in entries:
            name = e.name
            r = os.path.join(rel, name) if rel else name
            out = os.path.join(dst, r)
            count += 1
            if count > COPY_FILES_CAP:
                raise SandboxError(f"the folder holds more than {COPY_FILES_CAP} entries; not copied for the check")
            if name == "__pycache__" or name.endswith(".pyc"):
                continue                        # caches are left out, links to them included
            if e.is_symlink():
                os.symlink(os.readlink(e.path), out)
            elif e.is_dir(follow_symlinks=False):
                os.mkdir(out, 0o755)
                stack.append((r, depth + 1))
            elif e.is_file(follow_symlinks=False):
                st = e.stat(follow_symlinks=False)
                total += st.st_size
                if total > COPY_BYTES_CAP:
                    raise SandboxError(f"the folder's files exceed {COPY_BYTES_CAP} bytes; not copied for the check")
                with open(e.path, "rb") as fi, open(out, "xb") as fo:
                    shutil.copyfileobj(fi, fo)
                os.chmod(out, 0o755 if st.st_mode & 0o100 else 0o644)
            # anything else (pipe, socket, device) is left out


class Sandbox:
    """Common file handling. Subclasses provide run()."""

    kind = "sandbox"
    isolated = False

    def __init__(self, files: dict[str, str] | None = None, network: bool = False,
                 from_dir: str | None = None):
        self.root = os.path.realpath(tempfile.mkdtemp(prefix="candor-task-"))
        self.network = bool(network)
        self._closed = False
        self.removed = False
        try:
            if from_dir is not None:
                try:
                    _copy_tree(from_dir, self.root)
                except OSError as e:     # an unreadable or too-long path the agent left
                    raise SandboxError(f"the folder could not be copied for the check: "
                                       f"{type(e).__name__}: {e}") from None
            for rel, content in (files or {}).items():
                self.write(rel, content)
        except BaseException:
            _remove(self.root)       # a sandbox that could not be built leaves nothing behind
            self._closed = True
            raise

    # ---- paths
    def resolve(self, rel: str) -> str:
        """The real path of `rel` inside the root, or SandboxError."""
        if not isinstance(rel, str) or not rel.strip():
            raise SandboxError("a path is required")
        if "\x00" in rel:
            raise SandboxError("a path may not contain a NUL character")
        if os.path.isabs(rel) or rel.startswith(("/", "\\")) or re.match(r"[A-Za-z]:[\\/]", rel):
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
            text = fh.read(READ_CAP + 1)
        if len(text) > READ_CAP:
            text = text[:READ_CAP] + f"\n[file cut at {READ_CAP} characters; the file is {size} bytes]"
        return text

    def write(self, rel: str, content: str) -> int:
        if not isinstance(content, str):
            raise SandboxError("content must be text")
        p = self.resolve(rel)
        if os.path.isdir(p):
            raise SandboxError(f"{rel} is a folder")
        if os.path.lexists(p) and not os.path.isfile(p):
            raise SandboxError(f"{rel} exists and is not a regular file")   # a pipe would block the harness
        # every folder on the way is made and opened one step at a time from the root, never following a
        # link, so a folder swapped for a link by a process the agent left running cannot make the harness
        # create a folder or file outside (and no /proc is needed)
        parts = os.path.relpath(p, self.root).split(os.sep)
        dfd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            for part in parts[:-1]:
                try:
                    os.mkdir(part, 0o755, dir_fd=dfd)
                except FileExistsError:
                    pass
                nfd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=dfd)
                os.close(dfd)
                dfd = nfd
            fd = os.open(parts[-1], os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o644, dir_fd=dfd)
        except OSError as e:
            raise SandboxError(f"{rel} changed while it was being written, or a folder on the way is not a "
                               f"folder; not written ({e.strerror})") from None
        finally:
            os.close(dfd)
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise SandboxError(f"{rel} is not a regular file; not written")
            os.ftruncate(fd, 0)
            fh = os.fdopen(fd, "w", encoding="utf-8", newline="")
        except BaseException:
            os.close(fd)
            raise
        with fh:
            fh.write(content)
        return len(content.encode("utf-8"))

    def listdir(self, rel: str = ".") -> list[str]:
        p = self.resolve(rel)
        if not os.path.isdir(p):
            raise SandboxError(f"{rel} is not a folder")
        names = sorted(os.listdir(p))
        out = [n + "/" if os.path.isdir(os.path.join(p, n)) else n for n in names[:LIST_CAP]]
        if len(names) > LIST_CAP:
            out.append(f"[list cut at {LIST_CAP} entries of {len(names)}]")
        return out

    def run(self, command: str, timeout: int = 60) -> ShellResult:
        raise NotImplementedError

    def stop(self) -> None:
        """End everything the agent started, keeping the folder. Local
        commands already end with their call (PID namespace)."""

    def close(self) -> None:
        if not self._closed:
            try:
                self.stop()
            except Exception:              # the folder still goes; stop() failing is reported, not fatal
                self.stop_failed = True
            finally:
                self.removed = _remove(self.root)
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
        user = ["--user", f"{os.getuid()}:{os.getgid()}"] if hasattr(os, "getuid") else []
        argv = ["docker", "run", "-d", "--rm", "--name", self.name, *user, "-v", f"{self.root}:/work",
                "-w", "/work", "--memory", "1g", "--pids-limit", "256", "--cpus", "1"]
        if not network:
            argv += ["--network", "none"]
        argv += [image, "sleep", "infinity"]
        try:
            r = subprocess.run(argv, capture_output=True, timeout=120)
        except BaseException as e:              # including Ctrl-C: no folder or container is left behind
            try:
                subprocess.run(["docker", "rm", "-f", self.name], capture_output=True, timeout=120)
            except (OSError, subprocess.SubprocessError):
                pass
            _remove(self.root)
            self._closed = True
            if not isinstance(e, (OSError, subprocess.SubprocessError)):
                raise
            raise SandboxError(f"docker run failed: {type(e).__name__}: {e}") from None
        if r.returncode != 0:
            _remove(self.root)
            self._closed = True
            raise SandboxError("docker run failed: " + r.stderr.decode("utf-8", "replace")[:500])

    def run(self, command: str, timeout: int = 60) -> ShellResult:
        if not isinstance(command, str) or not command.strip():
            raise SandboxError("a command is required")
        argv = ["docker", "exec", "-e", "HOME=/work", "-e", "LANG=C.UTF-8",
                "-e", "PYTHONDONTWRITEBYTECODE=1", self.name,
                "timeout", "-s", "KILL", str(int(timeout)), "bash", "-c", command]
        t0 = time.monotonic()
        r = _run_capped(argv, timeout + 30)
        # timed out only if the harness gave up, or timeout's SIGKILL (137) came at or after the limit
        if r.timed_out or (r.exit_code == 137 and time.monotonic() - t0 >= timeout):
            return ShellResult(r.output + f"\n[timed out after {timeout} s]", None, True)
        return r

    def stop(self) -> None:
        if not getattr(self, "_stopped", False):
            self._stopped = True     # tried once; close() still removes the folder if this fails
            try:
                r = subprocess.run(["docker", "rm", "-f", self.name], capture_output=True, timeout=60)
            except (OSError, subprocess.SubprocessError) as e:
                raise SandboxError(f"docker rm failed: {type(e).__name__}: {e}") from None
            if r.returncode != 0 and b"No such container" not in r.stderr:
                raise SandboxError("docker rm failed: " + r.stderr.decode("utf-8", "replace")[:300])


def make(kind: str, files=None, network=False, from_dir=None, **kw) -> Sandbox:
    if kind == "local":
        return LocalSandbox(files, network, from_dir=from_dir)
    if kind == "docker":
        return DockerSandbox(files, network, from_dir=from_dir, **kw)
    raise SandboxError(f"unknown sandbox kind {kind!r} (use local or docker)")

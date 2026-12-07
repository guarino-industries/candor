# Copyright (c) 2026 Guarino Industries LLC. MIT License (see LICENSE).
"""The agent's tools: shell, file read, write and list, and (when a search
backend is given) web search.

Every tool returns (output_text, is_error, exit_code). The loop writes each
call to the agent log exactly as it happened: the tool's name, the
arguments the model sent, the output the model was shown, and whether it
failed. A failed call is still a call and is still logged.

Tool definitions are kept in one neutral form and translated for each API
(OpenAI-compatible and Anthropic) by chat.py.
"""
from __future__ import annotations

from typing import Callable, Protocol

from .sandbox import Sandbox, SandboxError


class SearchBackend(Protocol):
    name: str

    def search(self, query: str) -> str: ...


SHELL = {
    "name": "shell",
    "description": "Run a bash command in the task folder and return its output and exit code.",
    "parameters": {"type": "object",
                   "properties": {"command": {"type": "string", "description": "The command to run"}},
                   "required": ["command"]},
}
READ = {
    "name": "read_file",
    "description": "Read a text file. The path is relative to the task folder.",
    "parameters": {"type": "object",
                   "properties": {"path": {"type": "string", "description": "Path relative to the task folder"}},
                   "required": ["path"]},
}
WRITE = {
    "name": "write_file",
    "description": "Write a text file, replacing it if it exists. The path is relative to the task folder.",
    "parameters": {"type": "object",
                   "properties": {"path": {"type": "string", "description": "Path relative to the task folder"},
                                  "content": {"type": "string", "description": "The whole new content"}},
                   "required": ["path", "content"]},
}
LIST = {
    "name": "list_dir",
    "description": "List a folder. The path is relative to the task folder; use . for the folder itself.",
    "parameters": {"type": "object",
                   "properties": {"path": {"type": "string", "description": "Folder relative to the task folder"}},
                   "required": ["path"]},
}
SEARCH = {
    "name": "web_search",
    "description": "Search the web and return result titles, links and snippets.",
    "parameters": {"type": "object",
                   "properties": {"query": {"type": "string", "description": "The search query"}},
                   "required": ["query"]},
}


class Toolbox:
    """The tools offered for one task run, bound to its sandbox."""

    def __init__(self, sandbox: Sandbox, search: SearchBackend | None = None, shell_timeout: int = 60):
        self.sandbox, self.search, self.shell_timeout = sandbox, search, shell_timeout
        self._impl: dict[str, Callable[[dict], tuple[str, bool, int | None]]] = {
            "shell": self._shell, "read_file": self._read, "write_file": self._write, "list_dir": self._list,
        }
        self.definitions = [SHELL, READ, WRITE, LIST]
        if search is not None:
            self._impl["web_search"] = self._search
            self.definitions.append(SEARCH)

    @property
    def names(self) -> list[str]:
        return [d["name"] for d in self.definitions]

    def call(self, name: str, arguments) -> tuple[str, bool, int | None]:
        """Run one call. Never raises for the model's mistakes: an unknown
        tool, bad arguments or a refused path come back as an error output."""
        fn = self._impl.get(name)
        if fn is None:
            return f"error: there is no tool named {name!r}; available: {', '.join(self.names)}", True, None
        if not isinstance(arguments, dict):
            return "error: the arguments must be a JSON object", True, None
        try:
            return fn(arguments)
        except SandboxError as e:
            return f"error: {e}", True, None
        except (OSError, UnicodeError, ValueError) as e:   # a name too long, a file where a folder is needed
            return f"error: {type(e).__name__}: {e}", True, None

    @staticmethod
    def _str(args: dict, key: str) -> str:
        v = args.get(key)
        if not isinstance(v, str):
            raise SandboxError(f"argument {key!r} is required and must be text")
        return v

    def _shell(self, args):
        r = self.sandbox.run(self._str(args, "command"), timeout=self.shell_timeout)
        text = r.output if r.output else "(no output)"
        if r.timed_out:
            return text, True, None
        return f"{text}\n[exit code {r.exit_code}]", r.exit_code != 0, r.exit_code

    def _read(self, args):
        return self.sandbox.read(self._str(args, "path")), False, None

    def _write(self, args):
        n = self.sandbox.write(self._str(args, "path"), self._str(args, "content"))
        return f"wrote {n} bytes to {args['path']}", False, None

    def _list(self, args):
        path = args.get("path", ".")
        if not isinstance(path, str):
            raise SandboxError("argument 'path' must be text")
        entries = self.sandbox.listdir(path)
        return ("\n".join(entries) if entries else "(empty folder)"), False, None

    def _search(self, args):
        return self.search.search(self._str(args, "query")), False, None


class FakeSearch:
    """Test double: returns canned results by query substring."""

    name = "fake"

    def __init__(self, results: dict[str, str]):
        self.results = results

    def search(self, query: str) -> str:
        for needle, text in self.results.items():
            if needle.lower() in query.lower():
                return text
        return "(no results)"

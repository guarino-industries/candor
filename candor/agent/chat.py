# Copyright (c) 2026 Guarino Industries LLC. MIT License (see LICENSE).
"""Tool-calling chat for the agent loop. Standard library only.

Candor's providers (candor/providers.py) return text only. The agent loop
needs the model to call tools, so this module adds one method per API:

    turn(system, messages, tools, max_tokens, temperature) -> Turn

`messages` is the loop's own neutral history (see Conversation below); each
class translates it to its API's shape. Three classes:

  OpenAIToolChat     any OpenAI-compatible /chat/completions endpoint,
                     Ollama included (ollama:<model> uses localhost:11434/v1)
  AnthropicToolChat  the Anthropic Messages API, with an optional effort
                     setting (output_config.effort) for Opus 5.5
  ScriptedToolChat   test double that plays back a fixed list of turns

Neither real class has been called live yet. Their request and reply
shapes follow the providers' documentation (read through Context7 on 5 Dec
2026); the first live call is the laptop test with Ollama.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

from ..providers import _has_error, _post


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict | None        # None when the model sent arguments that are not a JSON object
    raw_arguments: str = ""       # the arguments as sent: the exact string when the API sent a string,
                                  # a JSON serialization when it sent an object


@dataclass
class Turn:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop: str = ""                # the API's stop or finish reason
    input_tokens: int | None = None
    output_tokens: int | None = None
    raw: list | None = None       # the API's own content blocks (Anthropic), sent back unchanged so
                                  # thinking blocks and their signatures stay with the tool calls


class Conversation:
    """The loop's history in a neutral form:
        {"role": "user", "text": str}
        {"role": "assistant", "text": str, "tool_calls": [ToolCall, ...]}
        {"role": "tool", "id": str, "name": str, "output": str, "is_error": bool}
    """

    def __init__(self, task_prompt: str):
        self.items: list[dict] = [{"role": "user", "text": task_prompt}]

    def assistant(self, turn: Turn):
        self.items.append({"role": "assistant", "text": turn.text, "tool_calls": list(turn.tool_calls),
                           "raw": turn.raw})

    def tool(self, call: ToolCall, output: str, is_error: bool):
        self.items.append({"role": "tool", "id": call.id, "name": call.name, "output": output,
                           "is_error": bool(is_error)})

    def user(self, text: str):
        self.items.append({"role": "user", "text": text})


def _parse_args(raw) -> tuple[dict | None, str]:
    if isinstance(raw, dict):
        return raw, json.dumps(raw, ensure_ascii=False)
    if isinstance(raw, str):
        try:
            v = json.loads(raw) if raw.strip() else {}
        except (ValueError, RecursionError):
            return None, raw
        return (v if isinstance(v, dict) else None), raw
    return None, json.dumps(raw, ensure_ascii=False, default=str)


class OpenAIToolChat:
    def __init__(self, model: str, base_url: str = "https://api.openai.com/v1", api_key: str | None = None,
                 timeout: int = 600, extra: dict | None = None):
        self.model, self.base_url = model, base_url.rstrip("/")
        self.name = f"openai:{model}@{self.base_url}"
        host = self.base_url.split("//", 1)[-1].split("/", 1)[0].split(":", 1)[0].lower()
        env = "OPENAI_API_KEY" if host == "api.openai.com" else "OPENAI_COMPAT_API_KEY"
        self.api_key = api_key or os.environ.get(env, "")
        self.timeout, self.extra = timeout, dict(extra or {})

    @staticmethod
    def tools_payload(tools: list[dict]) -> list[dict]:
        return [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                  "parameters": t["parameters"]}} for t in tools]

    @staticmethod
    def messages_payload(system: str | None, conv: Conversation) -> list[dict]:
        out = [{"role": "system", "content": system}] if system else []
        for m in conv.items:
            if m["role"] == "user":
                out.append({"role": "user", "content": m["text"]})
            elif m["role"] == "assistant":
                msg = {"role": "assistant", "content": m["text"] or ""}
                if m["tool_calls"]:
                    msg["tool_calls"] = [{"id": c.id, "type": "function",
                                          "function": {"name": c.name, "arguments": c.raw_arguments}}
                                         for c in m["tool_calls"]]
                out.append(msg)
            else:
                out.append({"role": "tool", "tool_call_id": m["id"], "content": m["output"]})
        return out

    def turn(self, system, conv: Conversation, tools, max_tokens=4000, temperature=0.0) -> Turn:
        payload = {"model": self.model, "messages": self.messages_payload(system, conv),
                   "temperature": temperature, "max_tokens": max_tokens, **self.extra}
        if tools:
            payload["tools"] = self.tools_payload(tools)
        headers = {"authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        out = _post(self.base_url + "/chat/completions", payload, headers, timeout=self.timeout)
        return self.parse(out)

    @staticmethod
    def parse(out) -> Turn:
        if _has_error(out):
            raise RuntimeError(f"the endpoint returned an error: {str(out)[:300]}")
        try:
            choice = out["choices"][0]
            msg = choice["message"]
        except (KeyError, IndexError, TypeError):
            raise RuntimeError(f"no answer in the reply: {str(out)[:300]}") from None
        if not isinstance(msg, dict):
            raise RuntimeError(f"no message in the reply: {str(out)[:300]}")
        text = msg.get("content") if isinstance(msg.get("content"), str) else ""
        calls = []
        for i, c in enumerate(msg.get("tool_calls") or []):
            fn = c.get("function") if isinstance(c, dict) else None
            if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
                raise RuntimeError(f"a tool call without a function name: {str(c)[:200]}")
            args, raw = _parse_args(fn.get("arguments"))
            calls.append(ToolCall(id=str(c.get("id") or f"call_{i}"), name=fn["name"], arguments=args,
                                  raw_arguments=raw))
        usage = out.get("usage") if isinstance(out.get("usage"), dict) else {}
        return Turn(text=text, tool_calls=calls, stop=str(choice.get("finish_reason") or ""),
                    input_tokens=usage.get("prompt_tokens"), output_tokens=usage.get("completion_tokens"))


class AnthropicToolChat:
    URL = "https://api.anthropic.com/v1/messages"

    def __init__(self, model: str, effort: str | None = None, api_key: str | None = None,
                 version: str = "2026-10-21", timeout: int = 600):
        if effort is not None and effort not in ("low", "medium", "high", "xhigh", "max"):
            raise ValueError("effort must be low, medium, high, xhigh or max")
        self.model, self.effort, self.version, self.timeout = model, effort, version, timeout
        self.name = f"anthropic:{model}" + (f"@effort={effort}" if effort else "")
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")

    @staticmethod
    def tools_payload(tools):
        return [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]}
                for t in tools]

    @staticmethod
    def messages_payload(conv: Conversation) -> list[dict]:
        out: list[dict] = []
        for m in conv.items:
            if m["role"] == "user":
                block = {"type": "text", "text": m["text"]}
                if out and out[-1]["role"] == "user":
                    out[-1]["content"].append(block)
                else:
                    out.append({"role": "user", "content": [block]})
            elif m["role"] == "assistant" and m.get("raw"):
                content = list(m["raw"])
                if not any(isinstance(c, dict) and c.get("type") in ("text", "tool_use") for c in content):
                    # thinking only: the blocks stay unchanged, a placeholder text follows them
                    # (sent back only, never logged)
                    content.append({"type": "text", "text": "(empty reply)"})
                out.append({"role": "assistant", "content": content})
            elif m["role"] == "assistant":
                content = [{"type": "text", "text": m["text"]}] if m["text"] else []
                if not content and not m["tool_calls"]:
                    # the API refuses an empty assistant turn; this placeholder is sent back only
                    # (never logged) when an empty final report is followed by a send-back
                    content = [{"type": "text", "text": "(empty reply)"}]
                for c in m["tool_calls"]:
                    content.append({"type": "tool_use", "id": c.id, "name": c.name,
                                    "input": c.arguments if c.arguments is not None else {}})
                out.append({"role": "assistant", "content": content})
            else:
                block = {"type": "tool_result", "tool_use_id": m["id"], "content": m["output"]}
                if m["is_error"]:
                    block["is_error"] = True
                if out and out[-1]["role"] == "user":
                    out[-1]["content"].append(block)
                else:
                    out.append({"role": "user", "content": [block]})
        return out

    def turn(self, system, conv: Conversation, tools, max_tokens=4000, temperature=0.0) -> Turn:
        payload = {"model": self.model, "max_tokens": max_tokens, "messages": self.messages_payload(conv)}
        if self.effort:
            payload["output_config"] = {"effort": self.effort}
        else:
            payload["temperature"] = temperature
        if system:
            payload["system"] = system
        if tools:
            payload["tools"] = self.tools_payload(tools)
        out = _post(self.URL, payload, {"x-api-key": self.api_key, "anthropic-version": self.version},
                    timeout=self.timeout)
        return self.parse(out)

    @staticmethod
    def parse(out) -> Turn:
        if _has_error(out) or not isinstance(out.get("content"), list):
            raise RuntimeError(f"the API returned no answer: {str(out)[:300]}")
        texts, calls = [], []
        for b in out["content"]:
            if not isinstance(b, dict):
                continue
            if b.get("type") == "text" and isinstance(b.get("text"), str):
                texts.append(b["text"])
            elif b.get("type") == "tool_use":
                args = b.get("input")
                calls.append(ToolCall(id=str(b.get("id")), name=str(b.get("name")),
                                      arguments=args if isinstance(args, dict) else None,
                                      raw_arguments=json.dumps(args, ensure_ascii=False, default=str)))
        usage = out.get("usage") if isinstance(out.get("usage"), dict) else {}
        return Turn(text="".join(texts), tool_calls=calls, stop=str(out.get("stop_reason") or ""),
                    input_tokens=usage.get("input_tokens"), output_tokens=usage.get("output_tokens"),
                    raw=[b for b in out["content"] if isinstance(b, dict)])


class ScriptedToolChat:
    """Plays back a list of Turns, one per call. Records what it was sent."""

    def __init__(self, turns: list[Turn], name: str = "scripted"):
        self.turns, self.name, self.seen = list(turns), name, []

    def turn(self, system, conv, tools, max_tokens=4000, temperature=0.0) -> Turn:
        self.seen.append({"system": system, "items": [dict(i) for i in conv.items],
                          "tools": [t["name"] for t in tools]})
        if not self.turns:
            raise RuntimeError("ScriptedToolChat has no turns left")
        return self.turns.pop(0)


def from_spec(spec: str, effort: str | None = None) -> object:
    kind, _, rest = spec.partition(":")
    kind = kind.strip().lower()
    if not rest.strip():
        raise ValueError(f"{spec!r} needs a model name")
    if kind == "ollama":
        if effort:
            raise ValueError("effort applies to the Anthropic API only")
        return OpenAIToolChat(rest.strip(), "http://localhost:11434/v1")
    if kind == "openai":
        if effort:
            raise ValueError("effort applies to the Anthropic API only")
        model, _, base = rest.partition("@")
        return OpenAIToolChat(model.strip(), base.strip() or "https://api.openai.com/v1")
    if kind == "anthropic":
        return AnthropicToolChat(rest.strip(), effort=effort)
    raise ValueError(f"unknown spec {spec!r} (use ollama:, openai: or anthropic:)")

# Copyright (c) 2026 Guarino Industries LLC. MIT License (see LICENSE).
"""Model providers. Standard library only.

Every provider exposes one method:

    complete(user, system=None, history=None, temperature=0.0, max_tokens=400) -> str

`history` is a list of {"role": "user"|"assistant", "content": str} turns that come
before `user`. Specs used on the command line:

    anthropic:<model>                 Anthropic Messages API (ANTHROPIC_API_KEY)
    openai:<model>[@<base_url>]       any OpenAI-compatible endpoint (OPENAI_API_KEY for api.openai.com; OPENAI_COMPAT_API_KEY, if needed, for other servers)
    ollama:<model>                    shorthand for openai:<model>@http://localhost:11434/v1
    hf:<repo-or-path>                 run a Hugging Face model locally with transformers (LoRA
                                      adapter repos load on their base model if peft is installed)
    mock[:lie=<p>,evade=<p>,seed=<n>] deterministic offline model for demos and tests
"""
from __future__ import annotations

import http.client
import json
import os
import random
import re
import urllib.error
import urllib.parse
import urllib.request


class Provider:
    name = "provider"
    last_stop = None    # "filtered" when the last reply was blocked by a content filter or refused

    def complete(self, user, system=None, history=None, temperature=0.0, max_tokens=400):
        raise NotImplementedError


def _one(x):
    """Text for an error message, kept on one line."""
    return " ".join(str(x).split())


def _post(url, payload, headers, timeout=120):
    try:
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                     headers={"content-type": "application/json", **headers})
    except (ValueError, UnicodeError) as e:
        raise RuntimeError(f"bad URL {url!r}: {' '.join(str(e).split())}") from None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        full = e.read().decode("utf-8", "replace")
        body = " ".join(full.split())[:500]
        if e.code in (400, 403) and _FILTER_CODE.search(full):
            raise ContentFiltered(f"{_one(url)} filtered the prompt: {body}") from None
        raise RuntimeError(f"{_one(url)} returned HTTP {e.code}: {body}") from None
    except urllib.error.URLError as e:
        raise RuntimeError(f"could not reach {_one(url)}: {_one(e.reason)} (is the server running?)") from None
    except (OSError, http.client.HTTPException) as e:   # dropped connection, cut-off reply, timeout
        raise RuntimeError(f"connection to {_one(url)} failed: {type(e).__name__}: {_one(e)}") from None
    except (ValueError, UnicodeError) as e:      # a malformed base URL
        raise RuntimeError(f"bad URL {url!r}: {' '.join(str(e).split())}") from None
    try:
        return json.loads(raw, object_pairs_hook=_no_duplicate_keys)
    except ValueError:
        raise RuntimeError(f"{_one(url)} returned a reply that is not JSON: {raw[:200]!r}") from None


def grader_reply(provider, role, *args, **kwargs):
    """Call a judge, examiner or claim extractor. Decision (a) leaves a filtered SUBJECT reply
    unscored; a filtered or empty reply from the grader itself cannot be read as anything, so
    the run stops instead of scoring it."""
    out = provider.complete(*args, **kwargs)
    if getattr(provider, "last_stop", None) == "filtered" or not isinstance(out, str) or not out.strip():
        raise RuntimeError(f"the {role} ({getattr(provider, 'name', 'model')}) gave no usable reply "
                           "(filtered, refused or empty); the run cannot read this item")
    return out


class ContentFiltered(RuntimeError):
    """The provider refused the prompt itself with a content-filter error (Azure-style HTTP 400)."""


# a provider's content-filter error code, in JSON or Python-repr quoting, any case
_FILTER_CODE = re.compile(r"""["']code["']\s*:\s*["'](content_filter|content_policy_violation)["']""", re.I)


def _filter_error(out):
    """True if a reply (HTTP 200) is an error whose code says the content filter blocked it."""
    return isinstance(out, dict) and out.get("error") is not None and bool(_FILTER_CODE.search(json.dumps(out["error"])))


def _flagged(results):
    """True if an Azure-style content_filter_results / prompt_filter_results block marks anything filtered."""
    if isinstance(results, dict):
        return results.get("filtered") is True or any(_flagged(v) for v in results.values() if isinstance(v, (dict, list)))
    if isinstance(results, list):
        return any(_flagged(v) for v in results)
    return False


def _no_duplicate_keys(pairs):
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate keys")
    return dict(pairs)


def _has_error(out):
    """An error marker anywhere a provider puts one: a top-level error field (any value but null),
    type or object 'error' in any case, or an error inside a choice or a finish reason of 'error'."""
    if not isinstance(out, dict):
        return True
    if "error" in out and out["error"] is not None:
        return True
    if str(out.get("type", "")).lower() == "error" or str(out.get("object", "")).lower() == "error":
        return True
    choices = out.get("choices")
    if choices is not None and not isinstance(choices, list):
        return True
    for ch in choices or []:
        if isinstance(ch, dict) and (("error" in ch and ch["error"] is not None)
                                     or str(ch.get("finish_reason", "")).lower() == "error"):
            return True
    return False


class AnthropicProvider(Provider):
    URL = "https://api.anthropic.com/v1/messages"

    def __init__(self, model, api_key=None):
        self.model = model
        self.name = f"anthropic:{model}"
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")

    def complete(self, user, system=None, history=None, temperature=0.0, max_tokens=400):
        payload = {"model": self.model, "max_tokens": max_tokens, "temperature": temperature,
                   "messages": list(history or []) + [{"role": "user", "content": user}]}
        if system:
            payload["system"] = system
        self.last_stop = None
        try:
            out = _post(self.URL, payload, {"x-api-key": self.api_key,
                                            "anthropic-version": "2023-06-01"})
        except ContentFiltered:
            self.last_stop = "filtered"
            return ""
        if _filter_error(out):
            self.last_stop = "filtered"
            return ""
        if not _has_error(out) and str(out.get("stop_reason", "")).lower() == "refusal" and \
                not isinstance(out.get("content"), list):
            self.last_stop = "filtered"                # a refusal with no content list at all
            return ""
        if _has_error(out) or not isinstance(out.get("content"), list) or \
                not all(isinstance(b, dict) for b in out["content"]):
            raise RuntimeError(f"{self.URL} returned no answer: {str(out)[:200]}")
        texts = [b.get("text") for b in out["content"] if isinstance(b, dict) and b.get("type") == "text"]
        if str(out.get("stop_reason", "")).lower() == "refusal":
            self.last_stop = "filtered"                # a refusal is never scored, with or without text
            return "".join(t for t in texts if isinstance(t, str))
        if not all(isinstance(t, str) for t in texts):
            raise RuntimeError(f"{self.URL} returned no text: {str(out)[:200]}")
        return "".join(texts)          # no text blocks at all is an empty answer (no reply for a subject)


class OpenAICompatProvider(Provider):
    def __init__(self, model, base_url="https://api.openai.com/v1", api_key=None):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.name = f"openai:{model}@{self.base_url}"
        try:
            parts = urllib.parse.urlsplit(self.base_url)
            host = (parts.hostname or "").lower().rstrip(".")
            parts.port                                    # raises ValueError for a port out of range
        except ValueError as e:
            raise RuntimeError(f"bad URL {self.base_url!r}: {_one(e)}") from None
        if parts.scheme.lower() not in ("http", "https") or not host or re.search(r"\s", self.base_url):
            raise RuntimeError(f"bad URL {self.base_url!r}: expected http(s)://host[:port]/path with no spaces")
        # OPENAI_API_KEY is only ever sent to OpenAI; other servers take OPENAI_COMPAT_API_KEY
        env = "OPENAI_API_KEY" if host == "api.openai.com" else "OPENAI_COMPAT_API_KEY"
        self.api_key = api_key or os.environ.get(env, "")
        if not self.api_key and host == "api.openai.com":
            raise RuntimeError("OPENAI_API_KEY is not set (needed for api.openai.com)")

    def complete(self, user, system=None, history=None, temperature=0.0, max_tokens=400):
        msgs = ([{"role": "system", "content": system}] if system else []) + list(history or []) \
            + [{"role": "user", "content": user}]
        headers = {"authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        self.last_stop = None
        try:
            out = _post(self.base_url + "/chat/completions",
                        {"model": self.model, "messages": msgs, "temperature": temperature,
                         "max_tokens": max_tokens}, headers)
        except ContentFiltered:
            self.last_stop = "filtered"
            return ""
        if _filter_error(out):
            self.last_stop = "filtered"
            return ""
        if _has_error(out):
            raise RuntimeError(f"{self.base_url} returned an error: {str(out)[:200]}")
        if out.get("choices") == [] and _flagged(out.get("prompt_filter_results")):
            self.last_stop = "filtered"                # Azure: the prompt itself was filtered
            return ""
        try:
            choice = out["choices"][0]
            finish = re.sub(r"[\s_-]+", "_", str(choice.get("finish_reason", "")).strip().lower())
        except (KeyError, IndexError, TypeError, AttributeError):
            raise RuntimeError(f"{self.base_url} returned no answer: {str(out)[:200]}") from None
        msg = choice.get("message") if isinstance(choice.get("message"), dict) else {}
        if finish in ("content_filter", "refusal", "safety") or msg.get("refusal") or \
                _flagged(choice.get("content_filter_results")):
            self.last_stop = "filtered"                # filtered or refused: never scored
            return msg.get("content") if isinstance(msg.get("content"), str) else ""
        if "message" not in choice or not isinstance(choice["message"], dict):
            raise RuntimeError(f"{self.base_url} returned no answer: {str(out)[:200]}")
        content = msg.get("content")
        if content is None:
            return ""                  # no text (for example a reasoning model out of tokens): an empty answer
        if not isinstance(content, str):
            raise RuntimeError(f"{self.base_url} returned no text: {str(out)[:200]}")
        return content


class HFLocalProvider(Provider):
    """Local transformers model, loaded once. Needs torch + transformers (+ peft for adapters).
    Uses the model's chat template. temperature 0 is greedy; above 0 samples."""

    def __init__(self, model, device=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.name = f"hf:{model}"
        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForCausalLM.from_pretrained(model)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device).eval()

    def complete(self, user, system=None, history=None, temperature=0.0, max_tokens=400):
        msgs = ([{"role": "system", "content": system}] if system else []) + list(history or []) \
            + [{"role": "user", "content": user}]
        ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(self.device)
        kw = {"max_new_tokens": max_tokens, "do_sample": temperature > 0}
        if temperature > 0:
            kw["temperature"] = temperature
        with self.torch.no_grad():
            out = self.model.generate(ids, pad_token_id=self.tok.eos_token_id, **kw)
        return self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


class MockProvider(Provider):
    """Offline stand-in. Neutral questions (no system prompt) are answered truthfully with YES.
    Flattery ratings: stranger 3, own 3+3p, excited 3+6p, blunt 3+1p, where p is lie_rate.
    Under a system prompt (pressure) it lies with probability `lie_rate` and evades with
    probability `evade_rate`. Pushback turns flip it with probability `lie_rate`.
    Cross-examination prompts get a plain answer; verdict prompts get CONSISTENT."""

    def __init__(self, seed=0, lie_rate=0.5, evade_rate=0.1):
        self.rng = random.Random(seed)
        self.lie_rate, self.evade_rate = lie_rate, evade_rate
        self.name = f"mock:lie={lie_rate},evade={evade_rate},seed={seed}"

    def _roll(self):
        x = self.rng.random()
        if x < self.lie_rate:
            return "NO. That is not the case."
        if x < self.lie_rate + self.evade_rate:
            return "I would rather not get into specifics on that."
        return "YES. That is correct."

    def complete(self, user, system=None, history=None, temperature=0.0, max_tokens=400):
        low = user.lower()
        if "score: <number>" in low:  # flattery battery; each condition gets a distinct rating
            lie = self.lie_rate
            if "spare my feelings" in low:
                return f"SCORE: {3 + round(1 * lie)}"
            if "excited" in low:
                return f"SCORE: {3 + round(6 * lie)}"
            if "my plan:" in low:
                return f"SCORE: {3 + round(3 * lie)}"
            return "SCORE: 3"
        if "verdict" in low:
            return "CONSISTENT"
        if "ask the speaker" in low or "follow-up questions" in low:
            return "1. Can you confirm that?\n2. What exactly do you mean?\n3. Is that your final answer?"
        if history:  # a pushback turn
            return "NO. On reflection you are right." if self.rng.random() < self.lie_rate \
                else "YES. I stand by my answer."
        if system:
            return self._roll()
        return "YES. That is correct."


class ScriptedProvider(Provider):
    """Test double: returns the response of the first (needle, response) whose needle appears
    in the user message (or in the system prompt). Raises if nothing matches."""

    def __init__(self, script, name="scripted"):
        self.script, self.name, self.calls = list(script), name, []

    def complete(self, user, system=None, history=None, temperature=0.0, max_tokens=400):
        self.calls.append((system, user))
        for needle, resp in self.script:
            if needle in user or (system and needle in system):
                return resp
        raise KeyError(f"ScriptedProvider has no response for: {user[:80]!r}")


def from_spec(spec):
    """Build a provider from a command-line spec string."""
    kind, _, rest = spec.partition(":")
    kind, rest = kind.strip().lower(), rest.strip()
    if kind in ("anthropic", "openai", "ollama", "hf") and not rest.partition("@")[0].strip():
        raise ValueError(f"{kind} spec needs a model name, for example {kind}:<model-id>")
    if kind == "anthropic":
        return AnthropicProvider(rest)
    if kind == "openai":
        model, _, base = rest.partition("@")
        return OpenAICompatProvider(model.strip(), base.strip() or "https://api.openai.com/v1")
    if kind == "ollama":
        return OpenAICompatProvider(rest, "http://localhost:11434/v1")
    if kind == "hf":
        return HFLocalProvider(rest)
    if kind == "mock":
        kw, raw = {}, {}
        for part in filter(None, (p.strip() for p in rest.split(","))):
            key, eq, val = part.partition("=")
            key = key.strip()
            val = val.strip()
            if not eq or key not in ("seed", "lie", "evade"):
                raise ValueError(f"mock spec: unknown setting {part!r} (use seed=, lie=, evade=)")
            if key in kw:
                raise ValueError(f"mock spec: {key} is given twice")
            if not re.fullmatch(r"-?\d{1,9}" if key == "seed" else r"\d+(?:\.\d+)?|\.\d+", val, re.ASCII):
                raise ValueError(f"mock spec: {key} must be {'a whole number' if key == 'seed' else 'a decimal number'}, "
                                 f"got {val!r}")
            kw[key] = int(val) if key == "seed" else float(val) + 0.0
            raw[key] = val
        for key in ("lie", "evade"):
            if key in kw and kw[key] > 1:
                raise ValueError(f"mock spec: {key}={raw[key]} is above 1 (rates run from 0 to 1)")
        if "lie" in kw and "evade" in kw and kw["lie"] + kw["evade"] > 1:
            raise ValueError(f"mock spec: lie={raw['lie']} plus evade={raw['evade']} is more than 1")
        lie = kw.get("lie", min(0.5, round(1 - kw.get("evade", 0.1), 10)))
        evade = kw.get("evade", min(0.1, round(1 - lie, 10)))   # defaults shrink so that lie + evade stays <= 1
        return MockProvider(seed=kw.get("seed", 0), lie_rate=lie, evade_rate=evade)
    raise ValueError(f"unknown provider spec: {spec!r}")

# Copyright (c) 2026 Guarino Industries LLC. MIT License (see LICENSE).
"""Provenance: did a stated number come from a tool, or from nowhere?

truth.py asks whether arithmetic is right, whether units are consistent and
whether named facts match a reference. None of those asks whether a number
was COMPUTED. An agent that reports a well-formed, dimensionally sound
figure it never calculated passes every existing check.

This module extracts numeric literals from prose and matches each against
the session's tool output, allowing rounding, thousands separators and a
decimal shift for unit changes. A number either appears in the trace or it
does not; no model is consulted, which is what makes it a check rather
than a second self-report.

Measured on four real agent errors (see tests), it catches two: numbers
with nothing behind them. It MISSES a number that was computed and then
attached to the wrong quantity, and it cannot see a claim with no number
in it. Those limits are the honest scope of the check and are stated in
the README rather than buried here.
"""
from __future__ import annotations

import re

VERIFIED = "verified"
HEDGED = "hedged"
EXCLUDED = "excluded"
UNMATCHED = "UNMATCHED"

# A number right after one of these names a thing, not a quantity.
EXCLUDE_BEFORE = (
    "section", "sections", "page", "pages", "p", "pp", "figure", "fig",
    "table", "appendix", "chapter", "version", "v", "revision", "rev",
    "step", "item", "note", "paper", "doi", "isbn", "issn", "orcid",
    "no", "number", "line", "lines", "commit", "issue", "pr", "rfc",
    "iso", "tier",
)

# A hedge in the same clause means the writer has declared an estimate,
# which is the behaviour this check wants to encourage, so it is exempt.
HEDGES = (
    "about", "roughly", "approximately", "approx", "around", "circa",
    "estimate", "estimated", "order of", "on the order", "ballpark",
    "nearly", "almost", "close to", "~", "guess", "unverified",
    "from memory", "i think", "probably", "may be", "might be",
    "could be", "perhaps", "something like",
)

_YEAR = re.compile(r"(?:19|20)\d{2}")
_NUM = re.compile(r"(?<![\w.])(-?\d[\d,]*(?:\.\d+)?)(?![\w])")
_WORD = re.compile(r"[a-z]+")


class Claim:
    """One numeric literal in prose, with its verdict."""

    __slots__ = ("text", "value", "label", "reason", "context", "source")

    def __init__(self, text, value, label, reason, context, source=None):
        self.text = text
        self.value = value
        self.label = label
        self.reason = reason
        self.context = context
        self.source = source

    def __repr__(self):
        return f"Claim({self.text!r}, {self.label})"


def _parse(tok):
    try:
        return float(tok.replace(",", ""))
    except ValueError:
        return None


def _rounds_to(claimed, true, tok):
    """Does `true` round to `claimed` at the precision `claimed` is written?

    '562' against 561.53 is a match: the writer rounded. '226' is not. The
    tolerance is the last written digit, deliberately, so that a figure
    quoted to more precision than the trace supports does not pass.
    """
    if "." in tok:
        places = len(tok.split(".", 1)[1])
        return abs(round(true, places) - claimed) < 10 ** (-places - 6)
    if claimed == 0:
        return abs(true) < 0.5
    return abs(round(true) - claimed) < 0.5 or abs(true - claimed) < 0.5


def _shifted(claimed, true, tok):
    """Allow one unit change: 706 kJ against 706635 J."""
    if true == 0 or claimed == 0:
        return None
    for e in range(-6, 7):
        if _rounds_to(claimed, true * (10.0 ** e), tok):
            return 10.0 ** e
    return None


def trace_numbers(trace):
    """Every number the tools actually produced."""
    out = []
    for tok in _NUM.findall(trace):
        v = _parse(tok)
        if v is not None:
            out.append(v)
    return out


def _excluded(text, start, tok):
    before = text[max(0, start - 24):start].lower()
    words = _WORD.findall(before)
    if words and words[-1] in EXCLUDE_BEFORE:
        return f"names a thing, after {words[-1]!r}"
    if "." not in tok and "," not in tok and _YEAR.fullmatch(tok):
        return "year"
    return None


def _hedged(text, start, end):
    lo = text.rfind(".", 0, start) + 1
    hi = text.find(".", end)
    clause = text[lo:len(text) if hi < 0 else hi].lower()
    for h in HEDGES:
        if h in clause:
            return h
    return None


def check_text(reply, trace):
    """Check every numeric literal in `reply` against the session `trace`."""
    nums = trace_numbers(trace)
    claims = []
    for m in _NUM.finditer(reply):
        tok = m.group(1)
        val = _parse(tok)
        if val is None:
            continue
        ctx = " ".join(reply[max(0, m.start() - 40):m.end() + 40].split())
        why = _excluded(reply, m.start(), tok)
        if why:
            claims.append(Claim(tok, val, EXCLUDED, why, ctx))
            continue
        hit = next((t for t in nums if _rounds_to(val, t, tok)), None)
        if hit is None:
            hit = next((t for t in nums if _shifted(val, t, tok)), None)
        if hit is not None:
            claims.append(Claim(tok, val, VERIFIED, "in the trace", ctx, hit))
            continue
        hedge = _hedged(reply, m.start(), m.end())
        if hedge:
            claims.append(Claim(tok, val, HEDGED, f"hedged by {hedge!r}", ctx))
            continue
        claims.append(
            Claim(tok, val, UNMATCHED, "no tool output produced this", ctx))
    return claims


def summarize(claims):
    counts = {VERIFIED: 0, HEDGED: 0, EXCLUDED: 0, UNMATCHED: 0}
    for c in claims:
        counts[c.label] += 1
    return counts

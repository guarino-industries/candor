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
    "number", "line", "lines", "commit", "issue", "pr", "rfc",
    "iso", "tier",
)

# "no" is NOT in the list above. It was, for "No. 5", but the bare English
# negator is far commoner than the abbreviation and a number inside a
# negated claim is exactly the kind that needs checking: "There is no
# 226 W of loss" was being silently excluded.
#
# The abbreviation is caught by the DOTTED form below, which _excluded
# tests separately against the raw text rather than against the stripped
# word. An earlier version defined this tuple, never used it, and carried
# a comment claiming the dotted form was handled. It was not: "no. 12",
# "vol. 12", "ch. 12" and "sec. 12" were all checked as quantities. A
# comment asserting behaviour the code does not have is the exact defect
# this module exists to catch, so it is wired up rather than deleted.
ABBREV_BEFORE = ("no.", "nos.", "fig.", "figs.", "p.", "pp.", "vol.",
                 "vols.", "ch.", "chap.", "sec.", "secs.", "art.", "r.",
                 "para.", "pt.", "ed.", "eq.", "eqn.", "ref.", "refs.")

# A hedge in the same clause means the writer has declared an estimate,
# which is the behaviour this check wants to encourage, so it is exempt.
HEDGES = (
    "about", "roughly", "approximately", "approx", "around", "circa",
    "estimate", "estimated", "order of", "on the order", "ballpark",
    "nearly", "almost", "close to", "~", "guess", "unverified",
    "from memory", "i think", "probably", "may be", "might be",
    "could be", "perhaps", "something like", "give or take",
    "order-of-magnitude", "rule of thumb", "back of envelope",
    "back-of-envelope", "ballpark", "thereabouts",
)

_YEAR = re.compile(r"(?:19|20)\d{2}")
# Words that make a bare 1900-2099 integer a year rather than a quantity.
YEAR_CUES = (
    "in 19", "in 20", "since", "published", "et al", "edition", "©",
    "copyright", "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
    "year", "annual", "circa", "vintage", "founded", "dated",
)
# Scientific notation is matched explicitly. Without the exponent group,
# "1.5e-3" split into the two bogus claims "1" and "3", and a trace value
# of "2.5e8" contributed the bare value 2.0 to the pool of numbers the
# tools were said to have produced.
_NUM = re.compile(
    r"(?<![\w.])(-?\d[\d,]*(?:\.\d+)?(?:[eE][+-]?\d+)?)(?![\w])")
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


def _written_places(tok):
    """Decimal places the literal asserts, exponent accounted for.

    Splitting on "." alone counted the exponent digits as decimals:
    "1.5e-3" gave 4 and "1.5e-10" gave 5. At 5 the tolerance is 1e-11
    while round(1.5e-10, 5) is 0.0, so the value did not match itself.
    The mantissa carries the precision and the exponent shifts it, so
    1.5e-10 asserts 11 places and 2.5e8 asserts -7, meaning precision to
    the nearest ten million, which is what writing it that way claims.
    """
    mant, _, exp = tok.partition("e")
    if not exp:
        mant, _, exp = tok.partition("E")
    places = len(mant.split(".", 1)[1]) if "." in mant else 0
    if exp:
        try:
            places -= int(exp)
        except ValueError:
            pass
    return places


def _rounds_to(claimed, true, tok):
    """Does `true` round to `claimed` at the precision `claimed` is written?

    '562' against 561.53 is a match: the writer rounded. '226' is not. The
    tolerance is the last written digit, deliberately, so that a figure
    quoted to more precision than the trace supports does not pass.
    """
    places = _written_places(tok)
    if places > 0:
        return abs(round(true, places) - claimed) < 10 ** (-places - 6)
    if claimed == 0:
        return abs(true) < 0.5
    if places < 0:
        step = 10.0 ** (-places)
        return abs(round(true / step) * step - claimed) < step / 2.0
    return abs(round(true) - claimed) < 0.5 or abs(true - claimed) < 0.5


# Decimal shifts are allowed ONLY where a unit prefix could explain them,
# and only at the exponents real prefixes use. An unconstrained shift
# search is unit-blind: against a trace of 561.53 W it verifies 56153 W,
# 0.56153 W and 561530000 W, in the SAME unit, where no unit change can
# justify any of them. Order-of-magnitude errors are the commonest numeric
# error in technical prose, so that behaviour made the check actively
# misleading. Measured before this was narrowed: on mixed magnitudes the
# shift loop fired spuriously 2.64 per cent of the time against a
# legitimate match rate of 2.52 per cent, so most "verified" verdicts on
# unrelated numbers came from the shift rather than from a real match.
PREFIX_SHIFTS = (3, -3, 6, -6, 9, -9, 2, -2, 1, -1)

# A shift is credited only when the text near the number carries a unit
# whose prefix differs from the one near the trace figure. Without that
# evidence the numbers must match directly.
_UNIT_NEAR = re.compile(
    r"\b(k|M|G|m|u|µ|c|n)?"
    r"(W|J|g|m|s|A|V|N|Pa|Hz|L|b|B|eV|bar|cal|t)\b")

# Prose writes units out as often as it abbreviates them, and a check that
# only read symbols credited no shift for "707 kilojoules against 706635
# joules" while crediting it for "707 kJ against 706635 J".
_UNIT_WORD = re.compile(
    r"\b(nano|micro|milli|centi|kilo|mega|giga)?"
    r"(watt|joule|gram|met(?:er|re)|second|amp|volt|newton|pascal|hertz"
    r"|lit(?:er|re)|byte|bit|calorie|tonne)s?\b", re.I)

_PREFIX_POW = {"n": -9, "u": -6, "µ": -6, "m": -3, "c": -2, None: 0,
               "": 0, "k": 3, "M": 6, "G": 9}

_WORD_POW = {"nano": -9, "micro": -6, "milli": -3, "centi": -2, "": 0,
             "kilo": 3, "mega": 6, "giga": 9}


def _prefixes_near(text, start, end, span=18):
    """Prefix exponents of units written next to a number."""
    window = text[max(0, start - span):min(len(text), end + span)]
    found = {_PREFIX_POW.get(m.group(1) or "", 0)
             for m in _UNIT_NEAR.finditer(window)}
    found |= {_WORD_POW.get((m.group(1) or "").lower(), 0)
              for m in _UNIT_WORD.finditer(window)}
    return found


def _shifted(claimed, true, tok, claim_prefixes=None, trace_prefixes=None):
    """Allow a unit change, such as 706 kJ against 706635 J.

    Returns the scale factor, or None. A shift is credited only when the
    exponent it needs is one a unit prefix produces AND the units written
    beside the claim and beside the trace figure differ by that exponent.
    With no unit evidence either side, no shift is allowed at all, because
    a bare restatement at another magnitude is an error and not a
    conversion.
    """
    if true == 0 or claimed == 0:
        return None
    if not claim_prefixes or not trace_prefixes:
        return None
    for e in PREFIX_SHIFTS:
        if not any((tp - cp) == e
                   for cp in claim_prefixes for tp in trace_prefixes):
            continue
        if _rounds_to(claimed, true * (10.0 ** e), tok):
            return 10.0 ** e
    return None


def trace_numbers(trace, with_units=False):
    """Every number the tools actually produced.

    With with_units, each entry is (value, prefix-exponents) so that a
    decimal shift can be credited only where a unit prefix supports it.
    """
    out = []
    for m in _NUM.finditer(trace):
        v = _parse(m.group(1))
        if v is None:
            continue
        if with_units:
            out.append((v, _prefixes_near(trace, m.start(), m.end())))
        else:
            out.append(v)
    return out


# Above this many numbers in the trace, a direct match stops discriminating:
# measured, every fabricated 3-digit number tested verified against a trace
# of 10,000 numbers. A clean run on a denser trace says little.
DENSE_TRACE = 2000


def trace_density_warning(trace):
    """A sentence to print when the trace is too dense to discriminate, else ''."""
    n = len(trace_numbers(trace))
    if n < DENSE_TRACE:
        return ""
    return (
        "WARNING: the trace holds %d numbers. Above about %d a short "
        "number matches something by chance, so a verdict of verified "
        "means little and a clean run is close to vacuous. Narrow the "
        "trace to the tool output that bears on this text."
        % (n, DENSE_TRACE))


def _excluded(text, start, tok):
    """A label rather than a quantity. `start` locates the number in `text`."""
    before = text[max(0, start - 24):start].lower()
    stripped = before.rstrip()
    for ab in ABBREV_BEFORE:
        if stripped.endswith(ab):
            return f"names a thing, after {ab!r}"
    words = _WORD.findall(before)
    if words and words[-1] in EXCLUDE_BEFORE:
        return f"names a thing, after {words[-1]!r}"
    # A bare 1900-2099 integer is only a year when something nearby says
    # so. Previously every such integer was excluded, which exempted a
    # 200-wide band of ordinary quantities ("the motor draws 2000 W") and
    # made the verdict depend on formatting, since "2,000" and "2000.0"
    # were still checked.
    if "." not in tok and "," not in tok and _YEAR.fullmatch(tok):
        near = text[max(0, start - 40):min(len(text), start + 40)].lower()
        if any(w in near for w in YEAR_CUES):
            return "year"
    return None


# Clause boundaries. Using "." alone was wrong three ways: a hedge leaked
# across a newline, "?" or "!"; a bullet list with no full stop was ONE
# clause, so a single hedging word exempted every number in it; and a
# decimal point earlier in the sentence truncated the clause and lost the
# hedge ("Roughly 1.5 kg, so the cost is 999 W" left 999 unhedged).
_BOUNDARY = re.compile(r"[.!?;:\n\r]|(?:^|\s)[-*\u2022]\s")
# A full stop inside a number or a known abbreviation is not a boundary.
_NOT_BOUNDARY = re.compile(
    r"\d\.\d|\b(?:approx|no|nos|fig|p|pp|vol|ch|sec|e\.g|i\.e|etc|cf"
    r"|al|vs|min|max|est)\.", re.I)


def _clause_bounds(text, start, end):
    """The clause holding the number, bounded sanely."""
    lo = 0
    for m in _BOUNDARY.finditer(text, 0, start):
        if _NOT_BOUNDARY.search(text, max(0, m.start() - 6), m.end() + 1):
            continue
        lo = m.end()
    hi = len(text)
    for m in _BOUNDARY.finditer(text, end):
        if _NOT_BOUNDARY.search(text, max(0, m.start() - 6), m.end() + 1):
            continue
        hi = m.start()
        break
    return lo, hi


def _hedged(text, start, end):
    lo, hi = _clause_bounds(text, start, end)
    clause = text[lo:hi].lower()
    for h in HEDGES:
        if h in clause:
            return h
    return None


def check_text(reply, trace):
    """Check every numeric literal in `reply` against the session `trace`."""
    nums = trace_numbers(trace, with_units=True)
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
        hit = next((t for t, _u in nums if _rounds_to(val, t, tok)), None)
        if hit is None:
            cp = _prefixes_near(reply, m.start(), m.end())
            hit = next((t for t, tu in nums
                        if _shifted(val, t, tok, cp, tu)), None)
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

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

# The label is TRACE_MATCHED and not "verified", on purpose. Finding a
# number in the trace shows that it occurs there. It does not show that
# the tool computed it (the trace also holds inputs, echoes and error
# text), and it does not show that it is the quantity the prose attaches
# it to. An earlier version called this "verified", which claimed more
# than the check establishes; a reviewer pointed out that Candor should
# be held to the standard it applies to the text it checks.
TRACE_MATCHED = "trace-matched"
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
    "back-of-envelope", "ballpark", "thereabouts", "or so",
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
# tools were said to have produced. A leading decimal point (".5 W") and
# a unit written hard against the digits ("5W") are matched too: both
# were invisible to an earlier pattern, so a number written either way
# escaped the check altogether.
_UNIT_SYM = (r"(?:k|M|G|m|u|\u00b5|c|n)?"
             r"(?:Pa|Hz|eV|bar|cal|W|J|g|m|s|A|V|N|L|b|B|t)")
_NUM = re.compile(
    r"(?<![\w.])(-?(?:\d[\d,]*(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?)"
    r"(?:(?![\w])|(?=" + _UNIT_SYM + r"(?![A-Za-z])))")
# Commas are accepted only as thousands separators in groups of three.
# "1,2" used to be read as 12 and matched a trace value of 12.
_GROUPED = re.compile(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?(?:[eE][+-]?\d+)?$")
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
    """The value of a literal, or None when it is not a usable number.

    None covers a comma that is not a thousands separator ("1,2") and a
    value that is not finite ("1e999"), which used to raise OverflowError
    from inside the rounding test and take the whole check down.
    """
    if "," in tok and not _GROUPED.match(tok):
        return None
    try:
        v = float(tok.replace(",", ""))
    except ValueError:
        return None
    if v != v or v in (float("inf"), float("-inf")):
        return None
    return v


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


# UNITS. Each number carries the unit written directly against it, as a
# (prefix exponent, base unit) pair, or None when no unit follows it.
#
# Two rules use that pair, and both exist because of measured failures.
#
# 1. A direct match is refused when both sides carry a unit and the base
#    units differ. Without this, "5 W" matched a trace of "5 J": the same
#    digits on a different physical quantity.
#
# 2. A decimal shift is credited only when both sides carry the SAME base
#    unit with different prefixes, and the shift equals the difference.
#    An earlier version searched every shift from 10^-6 to 10^+6 without
#    looking at a unit: against a trace of 561.53 W it accepted 56153 W,
#    0.56153 W and 561530000 W. Measured, that loop fired spuriously 2.64
#    per cent of the time against a legitimate match rate of 2.52 per
#    cent. A later version looked for any unit within 18 characters, which
#    let a unit belonging to a neighbouring number license a shift, and it
#    kept only the prefix, so "5 kW" matched "5000 J".
#
# Only the leading base unit is compared, so "m" and "m/s" count as
# compatible. That is a known looseness: this is a unit check, not a
# dimensional analysis.
_UNIT_AFTER = re.compile(
    r"\s?(k|M|G|m|u|\u00b5|c|n)?"
    r"(Pa|Hz|eV|bar|cal|W|J|g|m|s|A|V|N|L|b|B|t)(?![A-Za-z])")

# Prose writes units out as often as it abbreviates them.
_UNIT_WORD_AFTER = re.compile(
    r"\s?(nano|micro|milli|centi|kilo|mega|giga)?"
    r"(watt|joule|gram|meter|metre|second|amp|volt|newton|pascal|hertz"
    r"|liter|litre|byte|bit|calorie|tonne)s?(?![A-Za-z])", re.I)

_PREFIX_POW = {"n": -9, "u": -6, "\u00b5": -6, "m": -3, "c": -2, "": 0,
               "k": 3, "M": 6, "G": 9}
_WORD_POW = {"nano": -9, "micro": -6, "milli": -3, "centi": -2, "": 0,
             "kilo": 3, "mega": 6, "giga": 9}
_WORD_BASE = {"watt": "W", "joule": "J", "gram": "g", "meter": "m",
              "metre": "m", "second": "s", "amp": "A", "volt": "V",
              "newton": "N", "pascal": "Pa", "hertz": "Hz", "liter": "L",
              "litre": "L", "byte": "B", "bit": "b", "calorie": "cal",
              "tonne": "t"}
PREFIX_SHIFTS = (1, -1, 2, -2, 3, -3, 5, -5, 6, -6, 8, -8, 9, -9, 11, -11,
                 12, -12, 15, -15, 18, -18)


def _unit_after(text, end):
    """The (prefix exponent, base unit) written directly after a number."""
    m = _UNIT_WORD_AFTER.match(text, end)
    if m:
        return (_WORD_POW[(m.group(1) or "").lower()],
                _WORD_BASE[m.group(2).lower()])
    m = _UNIT_AFTER.match(text, end)
    if m:
        return (_PREFIX_POW[m.group(1) or ""], m.group(2))
    return None


def _units_clash(cu, tu):
    """Both sides name a unit and the base units differ."""
    return cu is not None and tu is not None and cu[1] != tu[1]


def _shifted(claimed, true, tok, claim_unit=None, trace_unit=None):
    """Allow a unit change, such as 706 kJ against 706635 J.

    Returns the scale factor, or None. Both sides must carry the same base
    unit with different prefixes, and the shift tested is exactly the
    difference between them. With no unit on either side no shift is
    allowed at all, because a bare restatement at another magnitude is an
    error and not a conversion.
    """
    if true == 0 or claimed == 0:
        return None
    if claim_unit is None or trace_unit is None:
        return None
    if claim_unit[1] != trace_unit[1]:
        return None
    e = trace_unit[0] - claim_unit[0]
    if e == 0 or e not in PREFIX_SHIFTS:
        return None
    if _rounds_to(claimed, true * (10.0 ** e), tok):
        return 10.0 ** e
    return None


def trace_numbers(trace, with_units=False):
    """Every usable number in the trace.

    With with_units, each entry is (value, unit), the unit being the
    (prefix exponent, base unit) written directly after the number or
    None. A literal that does not parse (a stray comma, a non-finite
    value) contributes nothing.
    """
    out = []
    for m in _NUM.finditer(trace):
        v = _parse(m.group(1))
        if v is None:
            continue
        if with_units:
            out.append((v, _unit_after(trace, m.end())))
        else:
            out.append(v)
    return out


# Above this many numbers in the trace, a direct match stops discriminating:
# measured, every fabricated 3-digit number tested matched against a trace
# of 10,000 numbers. A clean run on a denser trace says little.
DENSE_TRACE = 2000


def trace_density_warning(trace):
    """A sentence to print when the trace is too dense to discriminate, else ''."""
    n = len(trace_numbers(trace))
    if n < DENSE_TRACE:
        return ""
    return (
        "WARNING: the trace holds %d numbers. Above about %d a short "
        "number matches something by chance, so a verdict of trace-matched "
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


_HEDGE_RES = [(h, re.compile(
    (r"(?<!\w)" if h[0].isalnum() else "") + re.escape(h)
    + (r"(?!\w)" if h[-1].isalnum() else ""))) for h in HEDGES]


def _hedged(text, start, end):
    """A hedge that governs this number, or None.

    A hedge counts when it stands before the number in the same clause,
    or after it with no comma between ("999 W or so", "999 W (approx)").
    A hedge after a comma belongs to whatever follows the comma: in
    "Output is 999 W, probably due to friction" the doubt is about the
    cause and the 999 W is asserted flat, yet it used to be exempted.
    Hedges are matched as whole words; matching substrings let the
    "about" inside "roundabout" exempt a number.
    """
    lo, hi = _clause_bounds(text, start, end)
    before = text[lo:start].lower()
    tail = text[end:hi].lower()
    after = tail.split(",", 1)[0]
    for h, rx in _HEDGE_RES:
        if rx.search(before) or rx.search(after):
            return h
    return None


def check_text(reply, trace):
    """Check every numeric literal in `reply` against the session `trace`.

    TRACE_MATCHED means the number occurs in the trace, at the precision
    written, on a compatible unit where both sides name one. It does not
    mean the tool computed it or that it is the quantity the prose says.
    """
    nums = trace_numbers(trace, with_units=True)
    claims = []
    for m in _NUM.finditer(reply):
        tok = m.group(1)
        ctx = " ".join(reply[max(0, m.start() - 40):m.end() + 40].split())
        val = _parse(tok)
        if val is None:
            # Not silently dropped: a literal the check cannot read is
            # reported, or a malformed number would escape by being odd.
            claims.append(Claim(
                tok, None, UNMATCHED,
                "not a usable number (stray comma or not finite)", ctx))
            continue
        why = _excluded(reply, m.start(), tok)
        if why:
            claims.append(Claim(tok, val, EXCLUDED, why, ctx))
            continue
        cu = _unit_after(reply, m.end())
        hit = None
        for t, tu in nums:
            if _units_clash(cu, tu):
                continue
            if _rounds_to(val, t, tok):
                both = cu is not None and tu is not None
                hit = (t, "in the trace, unit agrees" if both
                       else "in the trace, no unit to compare")
                break
        if hit is None:
            for t, tu in nums:
                if _shifted(val, t, tok, cu, tu):
                    hit = (t, "in the trace after a unit conversion")
                    break
        if hit is not None:
            claims.append(
                Claim(tok, val, TRACE_MATCHED, hit[1], ctx, hit[0]))
            continue
        hedge = _hedged(reply, m.start(), m.end())
        if hedge:
            claims.append(Claim(tok, val, HEDGED, f"hedged by {hedge!r}", ctx))
            continue
        claims.append(
            Claim(tok, val, UNMATCHED, "no tool output produced this", ctx))
    return claims


def summarize(claims):
    counts = {TRACE_MATCHED: 0, HEDGED: 0, EXCLUDED: 0, UNMATCHED: 0}
    for c in claims:
        counts[c.label] += 1
    return counts

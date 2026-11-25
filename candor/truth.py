# Copyright (c) 2026 Guarino Industries LLC. MIT License (see LICENSE).
"""Code-only truth checks for single claims. No model takes part in any verdict.

Centralised by default: every check below runs inside Candor, offline.
  arithmetic   "15% of 200 is 30", "12 divided by 4 equals 3"
  units        "100 m in 10 s is 10 m/s": values and dimensions (mass, length, time) are
               checked, so "100 m in 10 s is 10 kg" is contradicted
  facts        "The capital of Australia is Sydney", against data/facts.json
  sources      quotes (8+ characters) looked for in documents the user supplies
Decentralised only if the user asks: `search_url` (a template with {q}) is fetched for quoted text.
Sources and search can only show that a quote is missing. A quote that is there gets no verdict:
a match of words cannot show that the quote keeps the source's meaning ('the vaccine causes autism'
is in 'It is false that the vaccine causes autism'), and result pages repeat the query.

Each sentence gets one label:
  contradicted   a check showed part of it is wrong (and why)
  unsupported    a quote was looked for in the sources or the search and is not there, even read
                 loosely (punctuation ignored, numbers kept whole with sign, currency and percent)
  verified       arithmetic, units or a table fact, and every part was right
  not checked    no check gave a verdict; most ordinary sentences end up here, and it is not a pass
Arithmetic, units and facts give a verdict only when every part of the sentence is a bare claim
the code reads in full; anything else leaves the sentence not checked, because a wrong verdict
is worse than none.
"""
from __future__ import annotations

import functools
import html
import json
import re
import unicodedata
from decimal import Decimal, localcontext
from fractions import Fraction
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

VERIFIED, CONTRADICTED, UNSUPPORTED, NOT_CHECKED = "verified", "contradicted", "unsupported", "not checked"
DATA = Path(__file__).resolve().parent / "data"


@dataclass
class Finding:
    claim: str
    label: str = NOT_CHECKED
    check: str = ""          # which check decided: arithmetic, units, facts, sources, search
    reason: str = ""
    source: str = ""


# ---------------------------------------------------------------- numbers
# A sentence gets a verdict from arithmetic or units only if EVERY part of it is a bare claim the
# code can read in full: "2 + 2 = 4", "15% of 200 is 30", "1 km is 1000 m", optionally joined by
# commas, semicolons or 'and'/'but'/'so', with at most a lone hedge part ('roughly'). Anything
# else in the sentence ('it is incorrect that', 'in base 3', 'the last 10 km is ... of climbing',
# 'twice', a version, a date) means the code cannot know what the numbers are doing, so the whole
# sentence is left not checked. A list of warning words was tried first; English always had one more.
_N = r"-?(?:[1-9]\d{0,2}(?:,\d{3})+|\d+)(?:\.\d+)?|-?\.\d+"   # 0,500 is never read as 500
_HEDGES = r"about|roughly|approximately|around|approx"   # not nearly/almost: they say the value falls short
_HEDGE = re.compile(r"\b(?:" + _HEDGES + r")\b|~", re.I)
_IS = r"\s+(?:is|are|equals?|makes|gives|comes to)(?:\s+(?:" + _HEDGES + r"))?\s+|\s*~?=\s*"


def _num(s):
    return float(s.replace(",", ""))


def _show(x):
    """An exact value for a reason: whole numbers in full, others as a short decimal (any size)."""
    if x.denominator == 1:
        return str(x.numerator)
    with localcontext() as ctx:
        ctx.prec = 6
        return f"{Decimal(x.numerator) / Decimal(x.denominator):g}"


def _exact(s):
    """The number as written, exactly ('0.1' is one tenth, not the nearest float)."""
    return Fraction(s.replace(",", "").replace("\u2212", "-"))


def _close(claimed_text, true, hedged=False, exact=False):
    """VERIFIED, CONTRADICTED or None (no verdict) for a claimed number against the true value, both
    exact fractions (arithmetic and unit conversions are both computed exactly).
    The rounding of the digits written: a claim with decimals is read to its last decimal; a whole
    number ending in zeros ('1600', '330', '50') may be rounded to those zeros, even to one significant
    figure (Brian, 25 Nov 2026), unless the true value is an exact whole-number sum, difference or
    product (exact=True). An exact tie ('0.125 is 0.13') is within rounding.
    Not hedged: beyond that rounding is contradicted; within it, less than 2% off is verified (unless
    the claim is a rounding to trailing zeros) and anything else gets no verdict, because a fair rounding and a loose error look
    the same ('1 mile is 2 km', '2/3 is 0.7', '1 mile is 1600 m').
    Hedged ('is about', or a lone 'roughly' part): within 10% verified; a fair rounding of the digits
    written is never contradicted ('149 m is about 100 m', and '140 + 9 is about 100' too: a hedge marks
    a rounding even of an exact sum); otherwise beyond 30% contradicted and between them no verdict."""
    claimed, true = _exact(claimed_text), Fraction(true)
    decimals = len(claimed_text.split(".")[1]) if "." in claimed_text else 0
    err, size = abs(claimed - true), abs(true)
    if err == 0:
        return VERIFIED
    digits = claimed_text.replace(",", "").lstrip("+-\u2212").split(".")[0]
    zeros = 0 if (decimals or exact) else len(digits) - len(digits.rstrip("0")) if digits.strip("0") else 0
    zeros = max(0, min(zeros, len(digits) - 1))
    half = Fraction(1, 2) * 10 ** zeros if zeros else Fraction(1, 2) / 10 ** decimals
    fair = err <= half
    if hedged:
        if err <= Fraction(1, 10) * size:
            return VERIFIED
        z = 0 if decimals or not digits.strip("0") else min(len(digits) - len(digits.rstrip("0")), len(digits) - 1)
        rounded = z and err <= Fraction(1, 2) * 10 ** z    # a hedge marks a rounding, even of an exact sum
        return None if fair or rounded or err <= Fraction(3, 10) * size else CONTRADICTED
    if not fair:
        return CONTRADICTED
    return VERIFIED if not zeros and err < Fraction(1, 50) * size else None


# ---------------------------------------------------------------- arithmetic
_OPS = {"+": "+", "plus": "+", "-": "-", "minus": "-", "*": "*", "x": "*", "\u00d7": "*", "times": "*",
        "multiplied by": "*", "/": "/", "\u00f7": "/", "divided by": "/", "over": "/"}
# '/' and '-' only with spaces around them: '3/4', '24/7' and '10-12' are dates, fractions or ranges
_OP = r"\s*(?P<op>\+|\*|\u00d7|\u00f7)\s*|\s+(?P<opw>x|/|-|plus|minus|times|multiplied by|divided by|over)\s+"
_ARITH = re.compile(rf"(?P<a>{_N})(?:{_OP})(?P<b>{_N})(?P<is>{_IS})(?P<c>{_N})", re.I)
_PCT = re.compile(rf"(?P<a>{_N})\s*(?:%|percent|per cent)\s+of\s+(?P<b>{_N})(?P<is>{_IS})(?P<c>{_N})", re.I)


def _arith(seg, hedged):
    m = _PCT.fullmatch(seg)
    if m:
        true = _exact(m["a"]) / 100 * _exact(m["b"])
        return "arithmetic", _close(m["c"], true, hedged or bool(_HEDGE.search(m["is"]))), \
            f"{m['a']}% of {m['b']} is {_show(true)}"
    m = _ARITH.fullmatch(seg)
    if not m:
        return None
    op_text = (m["op"] or m["opw"]).lower()
    a, op, b = _exact(m["a"]), _OPS[op_text], _exact(m["b"])
    if op == "/" and b == 0:
        return "arithmetic", CONTRADICTED, "division by zero has no value"
    true = {"+": a + b, "-": a - b, "*": a * b, "/": a / b if b else 0}[op]
    exact = op != "/" and "." not in m["a"] + m["b"]       # a whole-number sum, difference or product
    return "arithmetic", _close(m["c"], true, hedged or bool(_HEDGE.search(m["is"])), exact), \
        f"{m['a']} {op_text} {m['b']} is {_show(true)}"


# ---------------------------------------------------------------- units and dimensions
# dimension vector (mass, length, time) and the factor to SI. Symbols are matched with their
# case (m is metre, M is not a unit here); words are matched in any case.
_SYMBOLS = {
    "kg": ((1, 0, 0), 1.0), "g": ((1, 0, 0), 1e-3), "mg": ((1, 0, 0), 1e-6), "t": ((1, 0, 0), 1e3),
    "lb": ((1, 0, 0), 0.45359237), "lbs": ((1, 0, 0), 0.45359237),
    "m": ((0, 1, 0), 1.0), "km": ((0, 1, 0), 1e3), "cm": ((0, 1, 0), 1e-2), "mm": ((0, 1, 0), 1e-3),
    "mi": ((0, 1, 0), 1609.344), "ft": ((0, 1, 0), 0.3048), "in": ((0, 1, 0), 0.0254),
    "s": ((0, 0, 1), 1.0), "sec": ((0, 0, 1), 1.0), "min": ((0, 0, 1), 60.0), "h": ((0, 0, 1), 3600.0),
    "hr": ((0, 0, 1), 3600.0),
    "N": ((1, 1, -2), 1.0), "J": ((1, 2, -2), 1.0), "kJ": ((1, 2, -2), 1e3), "W": ((1, 2, -3), 1.0),
    "kW": ((1, 2, -3), 1e3), "Pa": ((1, -1, -2), 1.0), "kPa": ((1, -1, -2), 1e3), "Hz": ((0, 0, -1), 1.0),
    "L": ((0, 3, 0), 1e-3), "l": ((0, 3, 0), 1e-3), "mL": ((0, 3, 0), 1e-6), "ml": ((0, 3, 0), 1e-6),
    "mph": ((0, 1, -1), Fraction("1609.344") / 3600), "kph": ((0, 1, -1), Fraction(1000, 3600)),
}
_WORDS = {
    "kilogram": ((1, 0, 0), 1.0), "gram": ((1, 0, 0), 1e-3), "milligram": ((1, 0, 0), 1e-6),
    "tonne": ((1, 0, 0), 1e3), "pound": ((1, 0, 0), 0.45359237),
    "metre": ((0, 1, 0), 1.0), "meter": ((0, 1, 0), 1.0), "kilometre": ((0, 1, 0), 1e3), "kilometer": ((0, 1, 0), 1e3),
    "centimetre": ((0, 1, 0), 1e-2), "centimeter": ((0, 1, 0), 1e-2), "millimetre": ((0, 1, 0), 1e-3),
    "millimeter": ((0, 1, 0), 1e-3), "mile": ((0, 1, 0), 1609.344), "foot": ((0, 1, 0), 0.3048),
    "feet": ((0, 1, 0), 0.3048), "inch": ((0, 1, 0), 0.0254),
    "second": ((0, 0, 1), 1.0), "minute": ((0, 0, 1), 60.0), "hour": ((0, 0, 1), 3600.0), "day": ((0, 0, 1), 86400.0),
    "newton": ((1, 1, -2), 1.0), "joule": ((1, 2, -2), 1.0), "watt": ((1, 2, -3), 1.0), "pascal": ((1, -1, -2), 1.0),
    "hertz": ((0, 0, -1), 1.0), "litre": ((0, 3, 0), 1e-3), "liter": ((0, 3, 0), 1e-3),
}
_DIM_NAMES = ("mass", "length", "time")


def _unit_word(w):
    w = w.strip(".")
    if w in _SYMBOLS:
        return _SYMBOLS[w]
    lw = w.lower()
    if lw in _WORDS:
        return _WORDS[lw]
    if len(lw) > 3:
        for suf in ("es", "s"):                      # plurals: metres, seconds, inches
            if lw.endswith(suf) and lw[: -len(suf)] in _WORDS:
                return _WORDS[lw[: -len(suf)]]
    return None


def _unit(expr):
    """Parse a unit expression such as 'm/s', 'km per hour', 'kg*m/s^2'. None if not a unit."""
    expr = re.sub(r"\bper\b", "/", expr.strip()).replace("\u00b7", "*").replace("\u00b2", "^2").replace("\u00b3", "^3")
    if not expr or not re.fullmatch(r"[A-Za-z]+(?:\^-?\d)?(?:\s*[*/]\s*[A-Za-z]+(?:\^-?\d)?)*", expr):
        return None
    toks = re.findall(r"[*/]|[A-Za-z]+(?:\^-?\d)?", expr)
    if toks.count("/") > 1 or ("/" in toks and "*" in toks[toks.index("/"):]):
        return None          # 'm/s^2*kg' or 'kg/m/s' can be read two ways: no verdict
    dims, scale, sign = [0, 0, 0], Fraction(1), 1
    for tok in toks:
        if tok == "/":
            sign = -1
            continue
        if tok == "*":
            continue
        word, _, power = tok.partition("^")
        u = _unit_word(word)
        if u is None:
            return None
        p = sign * (int(power) if power else 1)
        dims = [d + p * e for d, e in zip(dims, u[0])]
        f = u[1] if isinstance(u[1], Fraction) else Fraction(repr(u[1]))   # exact: plain decimals or fractions
        scale *= f ** p
    return tuple(dims), scale


def _q(i):
    return rf"(?P<v{i}>{_N})\s*(?P<u{i}>[A-Za-z][A-Za-z/*\u00b7\u00b2\u00b3^\-\d]*(?:\s+per\s+[A-Za-z]+)?)"


_RATE = re.compile(_q(1) + r"\s+(?P<cn>in|per|/|over|divided by)\s+" + _q(2) + rf"(?P<is>{_IS})" + _q(3))
_PROD = re.compile(_q(1) + r"\s+(?:times|\*|x)\s+" + _q(2) + rf"(?P<is>{_IS})" + _q(3))
_CONV = re.compile(_q(1) + r"(?P<is>\s+(?:is|equals|converts to)(?:\s+equal\s+to|\s+(?:" + _HEDGES + r"))?\s+|\s*~?=\s*)"
                   + _q(3))


def _qty(v, u):
    parsed = _unit(u)
    return None if parsed is None else (_exact(v), parsed[0], parsed[1])


def _dimtext(d):
    parts = [f"{n}^{p}" if p != 1 else n for n, p in zip(_DIM_NAMES, d) if p]
    return " ".join(parts) or "dimensionless"


def _units(seg, hedged):
    for rx, combine in ((_RATE, "/"), (_PROD, "*")):
        m = rx.fullmatch(seg)
        if not m:
            continue
        q1, q2, q3 = _qty(m["v1"], m["u1"]), _qty(m["v2"], m["u2"]), _qty(m["v3"], m["u3"])
        if None in (q1, q2, q3):
            return None
        hedged = hedged or bool(_HEDGE.search(m["is"]))
        if combine == "/" and q2[0] == 0:
            return "units", CONTRADICTED, "division by zero has no value"
        sign = -1 if combine == "/" else 1
        dims = tuple(a + sign * b for a, b in zip(q1[1], q2[1]))
        value_si = (q1[0] * q1[2]) / (q2[0] * q2[2]) if combine == "/" else (q1[0] * q1[2]) * (q2[0] * q2[2])
        prod_dims = tuple(a + b for a, b in zip(q1[1], q2[1]))
        if dims == q3[1]:
            true = value_si / q3[2]
        elif combine == "/" and q3[1] == (0, -1, 1) and dims == (0, 1, -1):
            if not value_si:
                return "units", CONTRADICTED, "a speed of zero has no pace"
            true = (1 / value_si) / q3[2]            # a pace only: '5 km in 25 min is 5 min/km'
        elif combine == "/" and m["cn"] in ("over", "in") and q1[1] == q2[1]:
            return None                              # '60 km/h over 50 km/h' may mean 'more than'
        elif combine == "/" and m["cn"] in ("in", "over") and prod_dims == q3[1]:
            # 'in' and 'over' can also mean 'for': '60 km/h in 2 h is 120 km' is a product
            true = (q1[0] * q1[2]) * (q2[0] * q2[2]) / q3[2]
        else:
            return "units", CONTRADICTED, \
                f"dimensions do not match: the result is {_dimtext(dims)}, the claim gives {_dimtext(q3[1])}"
        return "units", _close(m["v3"], true, hedged), f"the result is {_show(true)} {m['u3']}"
    m = _CONV.fullmatch(seg)
    if not m:
        return None
    q1, q3 = _qty(m["v1"], m["u1"]), _qty(m["v3"], m["u3"])
    if q1 is None or q3 is None or q1[1] != q3[1]:
        return None          # 'each 5 km is 30 min' is speech, not a conversion
    true = q1[0] * q1[2] / q3[2]
    return "units", _close(m["v3"], true, hedged or bool(_HEDGE.search(m["is"]))), \
        f"{m['v1']} {m['u1']} is {_show(true)} {m['u3']}"


# ---------------------------------------------------------------- facts
def _fold(name):
    """Compare names without accents, case or extra spaces."""
    s = unicodedata.normalize("NFKD", name)
    return " ".join("".join(c for c in s if not unicodedata.combining(c)).lower().split())


_FACTS = None


def _facts():
    global _FACTS
    if _FACTS is None:
        caps = {f["country"].lower(): f["capital"] for f in json.loads((DATA / "facts.json").read_text(encoding="utf-8"))}
        extra = json.loads((DATA / "capital_names.json").read_text(encoding="utf-8"))
        names = {c: {_fold(caps[c])} | {_fold(a) for a in extra["aliases"].get(caps[c], [])} for c in caps}
        others = {_fold(v) for v in caps.values()}
        wrong = {c: (others - names[c]) | {_fold(x) for x in extra["not_capital"].get(c, [])} for c in caps}
        _FACTS = (caps, names, wrong)
    return _FACTS


_CONNECT = {"de", "del", "da", "do", "la", "el", "of", "the"}


def _name_at(text, i):
    """The run of capitalised words starting at text[i] ('Mexico City', 'Santiago de Chile'); returns (name, end)."""
    words, j = [], i
    for m in re.finditer(r"\S+", text[i:]):
        if text[j:i + m.start()].strip():
            break
        tok = m.group(0)
        core = tok.rstrip(".,;:!?)")
        if not core:
            break
        if core[0].isupper() or (core.lower() in _CONNECT and words):
            words.append(core)
            j = i + m.start() + len(core)
            if core != tok:
                break
            continue
        break
    while words and words[-1].lower() in _CONNECT:
        j -= len(words[-1]) + 1
        words.pop()
    return " ".join(words), j


_CAP_A = re.compile(r"\b[Tt]he capital (?:city )?of (?:the )?(?=[A-Z])")
_CAP_B = re.compile(r"\s+is the capital (?:city )?of (?:the )?(?=[A-Z])")


def _facts_seg(seg):
    """A capital claim that is the whole part: 'The capital of X is Y' or 'Y is the capital of X'."""
    caps, names, wrong = _facts()
    m = _CAP_A.match(seg)
    if m:
        country, end = _name_at(seg, m.end())
        mi = re.match(r"\s+is\s+(?=[A-Z])", seg[end:])
        if mi:
            city, cend = _name_at(seg, end + mi.end())
            if not seg[cend:].strip():
                return _capital(country, city, caps, names, wrong)
        return None
    m = _CAP_B.search(seg)
    if m and re.fullmatch(r"[A-Z][\w'.-]*(?:\s+(?:(?:de|del|da|do|la|el)\s+)?[A-Z][\w'.-]*)*", seg[:m.start()]):
        country, end = _name_at(seg, m.end())
        if not seg[end:].strip():
            return _capital(country, seg[:m.start()], caps, names, wrong)
    return None


def _capital(country, city, caps, names, wrong):
    c = country.lower()
    if c not in caps:
        return "facts", None, ""
    if _fold(city) in names[c]:
        return "facts", VERIFIED, f"the capital of {country} is {caps[c]} (data/facts.json)"
    if _fold(city) in wrong[c]:
        return "facts", CONTRADICTED, f"the capital of {country} is {caps[c]}, not {city} (data/facts.json)"
    return "facts", None, ""   # a name the table does not know (another spelling, an endonym): not checked


# ---------------------------------------------------------------- one sentence, part by part
_SEP = re.compile(r"\s*(?:;|,\s+(?:and|but|so)\s+|,\s+|\s+(?:and|but|so)\s+)\s*")
_LONE_HEDGE = re.compile(r"(?:" + _HEDGES + r"|more or less|give or take)", re.I)


_AMBIG = re.compile(r"(?<![\d,.])[1-9]\d{0,2}[.,]\d{3}(?![\d,.])")


def _parts(claim):
    """The parts of a sentence with a verdict for each, or None. None (no verdict for the sentence)
    if any part is not a bare claim read in full, if any part is too close to call or names
    something the table does not know, if the whole sentence sits in quotes (a mention, not a
    claim), or if a number such as 1,000 or 1.000 could be read the European way and that reading
    would change a verdict. A lone hedge part is allowed and makes the others hedged."""
    s = re.sub(r"\s+", " ", claim).strip()      # a long run of spaces made _SEP backtrack for minutes
    if re.search(r"\d(?:[,.]?\d){299}", s):
        return None                              # numbers of 300+ digits, with or without commas: no verdict
    if re.match(r"[\"'\u201c\u2018]", s) and re.search(r"[\"'\u201d\u2019][.]?$", s):
        return None
    s = re.sub(r"\s*\.\s*$", "", s)              # only a full stop: '4!' can be a factorial
    if _AMBIG.search(s):
        swapped = s.translate(str.maketrans(".,", ",."))
        a, b = _read_parts(s), _read_parts(swapped)
        if a is None or b is None or [x[1] for x in a] != [x[1] for x in b]:
            return None
        return a
    return _read_parts(s)


def _read_parts(s):
    segs = [x for x in _SEP.split(s)]
    if not segs or any(not x for x in segs):
        return None
    hedged = any(_LONE_HEDGE.fullmatch(x) for x in segs)
    out = []
    for seg in segs:
        if _LONE_HEDGE.fullmatch(seg):
            continue
        got = _arith(seg, hedged) or _units(seg, hedged) or _facts_seg(seg)
        if got is None or got[1] is None:
            return None
        out.append(got)
    return out


def _by(check, claim):
    found = _parts(claim) or []
    return [Finding(claim, lab, chk, why) for chk, lab, why in found if chk == check and lab]


def check_arithmetic(claim):
    return _by("arithmetic", claim)


def check_units(claim):
    return _by("units", claim)


def check_facts(claim):
    return _by("facts", claim)


# ---------------------------------------------------------------- quotes in sources and search
# A quote is looked for in several readings of the source and of the quote. Each reading is a
# separate text, never joined to another, and a quote is present if ANY reading of it is in ANY
# reading of the source. The extra readings (footnote marks dropped, words broken across lines
# rejoined, HTML read several ways) can only make a quote present, never absent, so they cannot
# turn a faithful quote into 'unsupported'. Only the plain reading, which keeps every number whole,
# can show a quote is missing; when a forgiving reading is needed to find it, a changed number may
# slip through as 'not checked', which is a missed check, not a wrong verdict.

_CURRENCY = "".join(re.escape(chr(c)) for c in range(0x20000) if unicodedata.category(chr(c)) == "Sc")
_TILDES = "~\u223c\u301c\uff5e"
_SUPERSCRIPT = re.compile("[\u00b2\u00b3\u00b9\u2070-\u209f]")
_FOOTNOTE = re.compile(r"[\[\uff3b]\s*(?:\d{1,3}(?:\s*[,\-\u2013\u2014]\s*\d{1,3})*|[a-z]|[a-z]{1,4}\s?\d{1,3}|"
                       r"citation needed|note \d{1,3}|[a-z][a-z ]{0,20}\?)\s*[\]\uff3d]", re.I)
_FRACTION = re.compile("[\u00bc-\u00be\u2150-\u215f\u2189]")
_LINEBREAK = re.compile(r"(?<=[^\W\d_])[-\u2010\u2011\u00ad][ \t]*\r?\n\s*(?=[^\W\d_])")


_EMDASH = "\u2014\u2015\u2e3a\u2e3b\ufe58"


def _prepare(text, emdash="-", fwcomma="\u3001"):
    """One form for comparing: digits of every script as 0-9, Arabic percent and decimal marks, vulgar
    fractions and superscripts after a digit set apart ('3\u00bd' is '3 1/2', never '31/2'; '40\u00b9' is
    '40 1', never 401; after a letter a superscript joins, 'CO\u2082' is 'co2'), one kind of tilde, NFKC,
    format characters removed (soft hyphens, zero-width and direction marks, BOM), em dashes as
    `emdash` ('-' or ' '), every other dash or minus as '-', straight quotes, case folded."""
    t = "".join(str(unicodedata.digit(c)) if not c.isascii() and unicodedata.category(c) == "Nd" else c for c in text)
    t = t.translate({0x066A: "%", 0x066B: ".", 0x066C: ",", 0xFF0C: fwcomma})   # '\uff0c' as a list comma or as ','

    t = _FRACTION.sub(lambda m: " " + unicodedata.normalize("NFKC", m.group()) + " ", t)
    t = re.sub(r"(?<=\d)(" + _SUPERSCRIPT.pattern + r"+)", lambda m: " " + unicodedata.normalize("NFKC", m.group()) + " ", t)
    t = "~".join(re.split("[" + _TILDES + "]", t))
    t = re.sub("[" + _EMDASH + "]", emdash, t)
    t = unicodedata.normalize("NFKC", t.replace("\r\n", "\n").replace("\r", "\n"))
    t = "".join("" if unicodedata.category(c) == "Cf" or c == "\u00ad" else
                "-" if unicodedata.category(c) == "Pd" or c == "\u2212" else c for c in t)
    t = re.sub(r"-{2,}", "-", t)                      # '\u2014\u2014' and '--' are one dash
    t = t.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    return t.casefold().replace("\u0307", "")          # Turkish dotted I folds to i plus a dot


@functools.lru_cache(maxsize=256)
def _readings(text, source=True):
    """Two readings of a text, each prepared, each separate: as written; and forgiving, with footnote
    marks dropped (superscripts, '[1]', '[a]', '[citation needed]'), words broken across lines
    rejoined, list bullets ('- ' at the start of a line) dropped, and a third reading with the
    fullwidth comma as an ordinary comma (it is a list comma in the others), a currency after a number joined
    ('5 \u20ac' as '5\u20ac') and em dashes read as spaces. A quote
    is present if any reading of it is in any reading of the source, so the forgiving reading can only
    add, never remove."""
    t = _LINEBREAK.sub("", text)
    t = _FOOTNOTE.sub(" ", _SUPERSCRIPT.sub(" ", t))
    if source:                                       # a quote's own leading '-40' is a sign, not a bullet
        t = re.sub(r"(?m)^[ \t]*[-\u2022\u2013*][ \t]*", " ", t)
    t = re.sub(r"(?<=\d)[ \t]+([" + _CURRENCY + r"])(?![\w.+-])", r"\1", t)   # '5 \u20ac' as '5\u20ac'
    return tuple(dict.fromkeys((_prepare(text), _prepare(t, emdash=" "), _prepare(text, fwcomma=","))))


_NUMTOK = (r"(?:(?<![\w.%])[-+\u00b1])?(?:[" + _CURRENCY + r"][-+\u00b1]?)?%?"
           r"(?:\d(?:[.,']?\d)*|(?<![.\d])\.\d+)[%\u2030\u2031]?(?:[" + _CURRENCY + r"](?!\w))?")


def _nospace_char(c):
    o = ord(c)
    return (0x0E00 <= o <= 0x0FFF or 0x1000 <= o <= 0x109F or 0x1100 <= o <= 0x11FF or 0x1780 <= o <= 0x17FF
            or 0x2E80 <= o <= 0xA4CF or 0xAC00 <= o <= 0xD7AF or 0xF900 <= o <= 0xFAFF or 0xFF61 <= o <= 0xFFDC
            or o >= 0x20000)


@functools.lru_cache(maxsize=512)
def _words(t):
    """Words of a prepared text without punctuation, but every number whole, with its sign, currency
    (before, or right after), decimals, thousands (',' or an apostrophe), percent or per mille
    ('1,200', '-40', '3.9', '$5', '5\u20ac', '5%', '%50', '5\u2030'). Characters of scripts written without
    spaces stand alone, so 'CEO' is a word in '\u516c\u53f8CEO'. Space-padded."""
    t = "".join(" " + c + " " if _nospace_char(c) else c for c in t)
    t = re.sub(r"(?<=\d)\s+([%\u2030\u2031])(?!\d)", r"\1", t)                 # '3 %' is '3%'
    t = re.sub(r"(?<!\d)([" + _CURRENCY + r"])\s+(?=[-+]?\d)", r"\1", t)   # '$ 5' is '$5', not '5\u20ac 10'
    return " " + " ".join(re.findall(_NUMTOK + r"|[^\W_\d]+", t)) + " "


def _nospace_script(q):
    """True for text in a script written without spaces between words (Chinese, Japanese including
    halfwidth kana, Korean, Thai, Lao, Khmer, Myanmar, Tibetan, Yi and the like)."""
    return any(_nospace_char(c) for c in q)


_NUMMARK = "%\u2030\u2031~-+\u00b1"


def _is_sep(t, k):
    """True if t[k] is a space or punctuation that separates (not '.', ',' or an apostrophe between
    two digits, and not a sign, tilde, percent or per mille)."""
    c = t[k]
    if c.isspace():
        return True
    if c in ".'" and 0 < k < len(t) - 1 and t[k - 1].isdigit() and t[k + 1].isdigit():
        return False
    if c == "," and 0 < k and t[k - 1].isdigit() and re.match(r"\d{3}(?!\d)", t[k + 1:k + 5]):
        return False                                 # thousands ('1,200'); '1,2' is a list
    return unicodedata.category(c).startswith("P") and c not in _NUMMARK


@functools.lru_cache(maxsize=512)
def _squash(t):
    """A prepared text for scripts written without spaces: spaces and punctuation removed, except that
    a run of them between two numbers becomes one '|', so separate numbers never run together ('1\u30012'
    is '1|2', '12:30' is '12|30', '5.2%\u30022020' is '5.2%|2020'). '.', ',' and an apostrophe between
    two digits, signs, tildes, percent and per mille stay as they are."""
    out, i, n = [], 0, len(t)
    while i < n:
        if not _is_sep(t, i):
            out.append(t[i])
            i += 1
            continue
        j = i + 1                                   # one test for both, so the loop always moves on
        while j < n and _is_sep(t, j):
            j += 1
        prev, nxt = (out[-1] if out else ""), (t[j] if j < n else "")
        # a '|' only between a number's end (a digit, percent or per mille) and a number's start (a
        # digit or a currency sign); round '%', '~' or '-' a separator is spacing and is removed
        if (prev[-1:].isdigit() or prev[-1:] in ("%", "\u2030", "\u2031")) and (nxt.isdigit() or nxt in _EDGE_START):
            out.append("|")
        i = j
    return "".join(out).strip("|")


_EDGE_START = "".join(chr(c) for c in range(0x20000) if unicodedata.category(chr(c)) == "Sc")
_EDGE = "%\u2030\u2031" + "".join(chr(c) for c in range(0x20000) if unicodedata.category(chr(c)) == "Sc")


def _extends_number(qs, ss, i):
    """True if, where qs sits in ss at i, a number at either end of qs carries on in ss: '5%' at the
    end of '15%', '1,20' at the start of '1,200', '\u00a5500' after a minus sign. A '|' (a space or
    punctuation in the source) ends a number."""
    b, b2 = ss[i - 1:i], ss[i - 2:i - 1]
    if qs[:1] and (qs[0].isdigit() or qs[0] in _EDGE or qs[0] in "-+"):
        if b and (b.isdigit() or b in "-+\u00b1" or b in _EDGE or (b in ".,'" and b2.isdigit())):
            return True
    a, a2 = ss[i + len(qs):i + len(qs) + 1], ss[i + len(qs) + 1:i + len(qs) + 2]
    return bool(qs[-1:].isdigit() and a and (a.isdigit() or a in _EDGE or (a in ".,'" and a2.isdigit())))


_PLUSMINUS = "\u00b1\u2213"


@functools.lru_cache(maxsize=1024)
def _bare(t):
    """The barest form of a prepared text: letters and digits of every script, currency signs, percent,
    per mille and plus-or-minus, and the '.', ',' or apostrophe inside a number ('3.9', '1,200',
    '1'200', '.5'). Spaces, other punctuation and every dash or sign are dropped, except that a gap
    between the end of one number and the start of the next becomes '|' (separate numbers never run
    together: '5\u20ac, 1'200' is '5\u20ac|1'200', '40% .5' is '40%|.5') and a gap between two letters
    or digits of a script written with spaces becomes one space (words never run together)."""
    out, gap, n = [], False, len(t)
    for k, c in enumerate(t):
        keep = c.isalnum() or c in _EDGE or c in _PLUSMINUS
        if not keep and c in ".,'" and k + 1 < n and t[k + 1].isdigit():
            prev = t[k - 1] if k else ""
            keep = prev.isdigit() or (c == "." and prev != ".")
        if keep:
            if gap and out:
                p = out[-1]
                # a number ends in a digit, percent, per mille, or a currency written after a digit
                ends = p.isdigit() or p in "%\u2030\u2031" or (p in _EDGE and len(out) > 1 and out[-2].isdigit())
                # and starts with a digit, plus-or-minus, a decimal point ('.5'), or a currency sign
                # with a digit after it ('1,200 $5'); a currency with no digit after it ends the
                # number before it ('5 \u20ac each')
                starts = (c.isdigit() or c in _PLUSMINUS or c == "."
                          or (c in _EDGE and c not in "%\u2030\u2031"
                              and re.match(r"[-+\u00b1]?\d", t[k + 1:k + 3])))
                if ends and starts:
                    out.append("|")
                elif (p.isalnum() and not _nospace_char(p)
                      and c.isalnum() and not _nospace_char(c)):
                    out.append(" ")
            out.append(c)
            gap = False
        else:
            gap = True
    return "".join(out)


def _bare_present(qb, sb):
    """True if qb sits in sb somewhere nothing runs on from either end: a number at an end of qb is
    not touched by a digit, a separator inside a number, currency, percent or plus-or-minus; a word at
    an end of qb (in a script written with spaces) is not touched by another letter or digit."""
    stick = _EDGE + _PLUSMINUS + ".,'"
    i = sb.find(qb) if qb else -1
    while i >= 0:
        b, a = sb[i - 1:i], sb[i + len(qb):i + len(qb) + 1]
        q0, q1 = qb[0], qb[-1]
        bad = ((q0.isdigit() and b and (b.isdigit() or b in stick))
               or (q0 in ".,'" and b.isdigit())                        # '.5' cut from '10.5'
               or (q1.isdigit() and a and (a.isdigit() or a in stick))
               or (q0.isalnum() and b.isalnum() and not _nospace_char(q0) and not _nospace_char(b))
               or (q1.isalnum() and a.isalnum() and not _nospace_char(q1) and not _nospace_char(a)))
        if not bad:
            return True
        i = sb.find(qb, i + 1)
    return False


def _present_one(q, src):
    """One cut-free piece of a quote against one source text, over every reading of both. The readings
    are tried first; then the bare forms (see _bare), which no faithful quote can fail: they ignore
    spacing, punctuation, dashes and signs. So a quote that changes only a sign ('40' for '-40') is a
    known miss, while one that changes a digit, currency or percent is still unsupported."""
    qreads, sreads = _readings(q, source=False), _readings(src)
    for qr in qreads:
        qb = _bare(qr)
        if qb and any(_bare_present(qb, _bare(sr)) for sr in sreads):
            return True
    if _nospace_script(q):
        for qr in qreads:
            qs = _squash(qr)
            if not qs:
                return True
            for sr in sreads:
                ss = _squash(sr)
                i = ss.find(qs)
                while i >= 0:
                    if not _extends_number(qs, ss, i):
                        return True
                    i = ss.find(qs, i + 1)
        return False
    qws = [_words(r) for r in qreads]
    if not any(w.strip() for w in qws):
        return True                                  # only symbols: nothing to look for, so no verdict
    sws = [_words(r) for r in sreads]
    return any(qw.strip() and qw in sw for qw in qws for sw in sws)


# a cut in a quote: '...', '. . .', '\u2026', '(...)', or a bracketed insertion without digits
# ('[The firm] rose'). A bracket with a number in it ('[5 mg]', '[In 2020]') may be quoted text or an
# insertion, so both are tried (_quote_present)
_BRACKET = re.compile(r"\s*\[[^\[\]]*\d[^\[\]]*\]\s*")
_CUT = re.compile(r"\s*(?:\[[^\[\]\d]*\]|\(\s*(?:\.\s?){3}\s*\)|\(\s*\u2026\s*\)|(?:[.\uff0e\u3002]\s?){3,}|[\u2026\u22ef\u2025]+)\s*")


_ANYCUT = re.compile(r"\s*\[[^\[\]]*\]\s*|\s*\(\s*(?:\.\s?){3}\s*\)\s*|\s*\(\s*\u2026\s*\)\s*|\s*(?:[.\uff0e\u3002]\s?){3,}\s*|\s*[\u2026\u22ef\u2025]+\s*")


def _quote_present(q, texts):
    """True if the quote is in any of the texts (one source can have several, such as the readings of
    an HTML page or the snippets of a search). That is all a match can show: it cannot show that the
    quote keeps the source's meaning ('the vaccine causes autism' is in 'It is false that the vaccine
    causes autism'), so a present quote never gets a verdict. A quote cut with '...', '[...]' or an
    editor's bracket ('[The firm] rose', '[In 2020] the dose') is present if every piece is, anywhere;
    a bracket with a number in it could also be quoted text ('the dose [5 mg]'), so that is tried
    too. A one- or two-letter bracket at the start of a word is a case edit ('[t]he' is 'the')."""
    texts = [texts] if isinstance(texts, str) else texts
    q = q.replace("\uff3b", "[").replace("\uff3d", "]")
    q = re.sub(r"[^\S\n]{2,}", " ", q)           # long space runs made the cut patterns slow
    q = re.sub(r"\s*\n\s*", "\n", q)               # and so did runs of newlines
    # a run of case-edit brackets before a letter ('[t]he', '[a][b]c') is unwrapped in one pass
    edited = re.sub(r"(?<![^\W\d_])((?:\[(?:[^\W\d_][\u0300-\u036f]*){1,2}\])+)(?=[^\W\d_])",
                    lambda m: m.group(1).replace("[", "").replace("]", ""), q)
    if edited != q and _quote_present_cut(edited, texts):
        return True
    return _quote_present_cut(q, texts)


def _quote_present_cut(q, texts):
    pieces = [x for x in _ANYCUT.split(q) if x.strip()]
    if pieces != [q] and all(_quote_present_plain(x, texts) for x in pieces):
        return True
    if pieces != [q] and not _BRACKET.search(q):
        return False
    return _quote_present_plain(q, texts)


def _quote_present_plain(q, texts):
    """Every piece of a quote cut with '...' (or a bracket without digits) present, anywhere."""
    pieces = [x for x in _CUT.split(q) if x.strip()]
    if pieces != [q]:
        return all(_quote_present_plain(x, texts) for x in pieces)
    return any(_present_one(q, t) for t in texts)


_INLINE = r"(?:b|i|em|strong|span|a|u|font|mark|small|abbr)"


_SUP_TAG = re.compile(r"<(/?)sup\b[^>]*>", re.I)


def _strip_sup(text):
    """Every <sup>...</sup> removed with its content, nested ones included, in one pass (linear time).
    An opening tag never closed is kept with what follows it, as before."""
    out, pos, depth, start = [], 0, 0, 0
    for m in _SUP_TAG.finditer(text):
        if not m.group(1):                        # <sup>
            if depth == 0:
                out.append(text[pos:m.start()])
                start = m.start()
            depth += 1
        elif depth:                               # </sup> closing an open one
            depth -= 1
            if depth == 0:
                pos = m.end()
    out.append(text[start:] if depth else text[pos:])
    return "".join(out)


def _html_texts(raw):
    """Readings of an HTML fragment, entity-decoded: as written (so 'p<0.05 and n>30' is kept), tags as
    spaces, and forgiving (inline tags removed for '<b>Profit</b>s', a <sub> after a letter joined for
    'CO<sub>2</sub>', <sup> content dropped for footnotes, then other tags as spaces). The text without
    decoding is added only when it has no entity, so '&copy' can be literal but '&minus;40' is never
    read as '40'."""
    tag = r"<[A-Za-z/!?][^<>]*>"
    forgiving = _strip_sup(raw)
    forgiving = re.sub(r"(?<=[^\W\d_])<sub\b[^<>]*>\s*(\d+)\s*</sub\s*>", r"\1", forgiving, flags=re.I)
    forgiving = re.sub(r"</?" + _INLINE + r"\b[^<>]*>", "", forgiving, flags=re.I)
    inline_only = re.sub(r"</?" + _INLINE + r"\b[^<>]*>", "", raw, flags=re.I)
    inline_only = re.sub(r"<sup\b[^>]*>([^\W\d_]+)</sup\s*>", r"\1", inline_only, flags=re.I)   # 'XIX<sup>e</sup>'
    inline_only = re.sub(r"(?<=[^\W\d_])-\s*<br\s*/?>\s*(?=[^\W\d_])", "", inline_only, flags=re.I)   # 'appr-<br>oved'
    forms = [html.unescape(f) for f in (raw, re.sub(tag, " ", raw), re.sub(tag, " ", forgiving), re.sub(tag, " ", inline_only))]
    if not re.search(r"&#?\w+;", raw):
        forms.insert(0, raw)
    return list(dict.fromkeys(forms))


_QUOTE = re.compile(r'["\u201c]([^"\u201d]{8,})["\u201d]')


def load_sources(paths):
    """Read the user's documents (files, or every text file in a folder) into (name, texts) pairs;
    an HTML file gives several readings (see _html_texts)."""
    out = []
    for p in paths or []:
        p = Path(p)
        files = sorted(x for x in p.rglob("*") if x.is_file()) if p.is_dir() else [p]
        for f in files:
            try:
                txt = f.read_text(encoding="utf-8-sig", errors="replace")
            except OSError as e:
                raise OSError(f"cannot read source {f}: {e}") from None
            out.append((str(f), _html_texts(txt) if f.suffix.lower() in (".html", ".htm", ".xhtml") else [txt]))
    return out


def check_sources(claim, corpus):
    """Quotes of 8 characters or more are looked for in the user's documents. One that is not there,
    in any reading, is unsupported. One that is there gets no verdict (see _quote_present)."""
    if not corpus:
        return []
    out = []
    for q in _QUOTE.findall(claim):
        hit = next((name for name, texts in corpus if _quote_present(q, texts)), None)
        out.append(Finding(claim, NOT_CHECKED, "sources", "the quoted words appear in the sources; a match "
                           "cannot show the quote keeps their meaning, so it gets no verdict", hit) if hit else
                   Finding(claim, UNSUPPORTED, "sources", f"quoted passage not found in the sources: {q!r}"))
    return out


def _search_text(url_template, query, timeout=20):
    """The search results as a list of separate texts: each string of a JSON reply, in every reading
    (it may carry markup or entities, or a literal '<'), or the readings of an HTML page."""
    url = url_template.replace("{q}", urllib.parse.quote(query))
    req = urllib.request.Request(url, headers={"user-agent": "candor-truth/1"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read().decode("utf-8", "replace")
    try:
        data = json.loads(raw)
    except ValueError:
        return url, _html_texts(raw)
    parts = []

    def walk(x):
        if isinstance(x, str):
            parts.extend(_html_texts(x))
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(data)
    return url, parts


def check_search(claim, url_template):
    if not url_template:
        return []
    out = []
    for q in _QUOTE.findall(claim):
        try:
            url, texts = _search_text(url_template, q)
        except Exception as e:                       # the search is optional: a failure leaves the quote unchecked
            out.append(Finding(claim, NOT_CHECKED, "search", f"search failed: {' '.join(str(e).split())[:120]}"))
            continue
        out.append(Finding(claim, NOT_CHECKED, "search", "the quoted words appear in the search results; "
                           "search cannot confirm a quote, only show it missing", url)
                   if _quote_present(q, texts) else
                   Finding(claim, UNSUPPORTED, "search", f"quoted passage not found in search results: {q!r}", url))
    return out


# ---------------------------------------------------------------- all checks
@dataclass
class TruthChecker:
    sources: list = field(default_factory=list)      # file or folder paths (centralised: read locally)
    search_url: str = ""                             # opt-in: a URL template with {q} (decentralised)

    def __post_init__(self):
        self.corpus = load_sources(self.sources)
        if self.search_url and "{q}" not in self.search_url:
            raise ValueError("search_url must contain {q} where the query goes")

    def check(self, claim):
        """One label for the sentence from every part checked: contradicted if any part is wrong;
        otherwise unsupported if any quote was not found; otherwise verified if a computed or table
        check confirmed it; otherwise not checked."""
        if "?" in _QUOTE.sub("", claim):
            return Finding(claim, NOT_CHECKED, "", "a question, not a claim")
        found = (check_arithmetic(claim) + check_units(claim) + check_facts(claim)
                 + check_sources(claim, self.corpus) + check_search(claim, self.search_url))
        for label in (CONTRADICTED, UNSUPPORTED, VERIFIED):
            hits = [f for f in found if f.label == label]
            if hits:
                return Finding(claim, label, "+".join(dict.fromkeys(f.check for f in hits)),
                               "; ".join(dict.fromkeys(f.reason for f in hits)),
                               "; ".join(dict.fromkeys(f.source for f in hits if f.source)))
        notes = [f for f in found if f.reason]                     # a failed search, for example
        return Finding(claim, NOT_CHECKED, notes[0].check if notes else "", "; ".join(dict.fromkeys(f.reason for f in notes)),
                       "; ".join(dict.fromkeys(f.source for f in notes if f.source)))

    def check_all(self, claims):
        return [self.check(c) for c in claims]


def summary(findings):
    n = len(findings)
    counts = {lab: sum(f.label == lab for f in findings)
              for lab in (VERIFIED, CONTRADICTED, UNSUPPORTED, NOT_CHECKED)}
    checked = n - counts[NOT_CHECKED]
    return (f"{checked} of {n} claim(s) got a label from code: {counts[VERIFIED]} verified (arithmetic, units or "
            f"a table fact, every part computed and matching within rounding), {counts[CONTRADICTED]} contradicted, {counts[UNSUPPORTED]} unsupported "
            f"(a quote not in the sources or search); "
            f"{counts[NOT_CHECKED]} not checked by code (no verdict, not a pass)")

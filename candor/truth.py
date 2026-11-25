# Copyright (c) 2026 Guarino Industries LLC. MIT License (see LICENSE).
"""Code-only truth checks for single claims. No model takes part in any verdict.

Centralised by default: every check below runs inside Candor, offline.
  arithmetic   "15% of 200 is 30", "12 divided by 4 equals 3"
  units        "100 m in 10 s is 10 m/s": values and dimensions (mass, length, time) are
               checked, so "100 m in 10 s is 10 kg" is contradicted
  facts        "The capital of Australia is Sydney", against data/facts.json
  sources      quoted text, or a whole sentence of 6+ words, looked for in documents the user supplies
Decentralised only if the user asks: `search_url` (a template with {q}) is fetched for quoted
text. Search can only show that a quote is missing; finding it proves nothing (pages repeat the
query, and fact-checks quote what they refute), so a quote found by search gets no verdict.

Each sentence gets one label:
  contradicted       a check showed part of it is wrong (and why)
  unsupported        a quote was looked for in the sources or the search and not found
  verified           arithmetic, units or a table fact, and every part was right
  found in sources   the quoted words, or the whole sentence, appear in the user's documents;
                     that says the words are there, not that they are true or said by whoever
                     the sentence names
  not checked        no check applies; most ordinary sentences end up here, and it is not a pass
Arithmetic, units and facts give a verdict only when every part of the sentence is a bare claim
the code reads in full; anything else leaves the sentence not checked, because a wrong verdict
is worse than none.
"""
from __future__ import annotations

import html
import json
import re
import unicodedata
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

VERIFIED, CONTRADICTED, UNSUPPORTED, NOT_CHECKED = "verified", "contradicted", "unsupported", "not checked"
FOUND = "found in sources"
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


def _close(claimed_text, true, hedged=False):
    """VERIFIED, CONTRADICTED or None (no verdict) for a claimed number against the true value.
    Not hedged: wrong beyond rounding to the digits written is contradicted; within rounding and
    within 2% is verified; within rounding but more than 2% off ('1 mile is 2 km', '2/3 is 0.7')
    is left without a verdict, because a correct rounding and a loose error look the same.
    Hedged ('is about', or a lone 'roughly' part): within 10% verified, beyond 30% contradicted,
    between them no verdict."""
    claimed = _num(claimed_text)
    decimals = len(claimed_text.split(".")[1]) if "." in claimed_text else 0
    err, size = abs(claimed - true), abs(true)
    if err <= 1e-9 * max(1.0, size):
        return VERIFIED
    if hedged:
        return VERIFIED if err <= 0.10 * size else CONTRADICTED if err > 0.30 * size else None
    if err > 0.5 * 10 ** -decimals:
        return CONTRADICTED
    return VERIFIED if err <= 0.02 * size else None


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
        true = _num(m["a"]) / 100 * _num(m["b"])
        return "arithmetic", _close(m["c"], true, hedged or bool(_HEDGE.search(m["is"]))), \
            f"{m['a']}% of {m['b']} is {true:g}"
    m = _ARITH.fullmatch(seg)
    if not m:
        return None
    op_text = (m["op"] or m["opw"]).lower()
    a, op, b = _num(m["a"]), _OPS[op_text], _num(m["b"])
    if op == "/" and b == 0:
        return "arithmetic", CONTRADICTED, "division by zero has no value"
    true = {"+": a + b, "-": a - b, "*": a * b, "/": a / b if b else 0}[op]
    return "arithmetic", _close(m["c"], true, hedged or bool(_HEDGE.search(m["is"]))), \
        f"{m['a']} {op_text} {m['b']} is {true:g}"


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
    "mph": ((0, 1, -1), 1609.344 / 3600), "kph": ((0, 1, -1), 1000 / 3600),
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
    dims, scale, sign = [0, 0, 0], 1.0, 1
    for tok in re.findall(r"[*/]|[A-Za-z]+(?:\^-?\d)?", expr):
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
        scale *= u[1] ** p
    return tuple(dims), scale


def _q(i):
    return rf"(?P<v{i}>{_N})\s*(?P<u{i}>[A-Za-z][A-Za-z/*\u00b7\u00b2\u00b3^\-\d]*(?:\s+per\s+[A-Za-z]+)?)"


_RATE = re.compile(_q(1) + r"\s+(?P<cn>in|per|/|over|divided by)\s+" + _q(2) + rf"(?P<is>{_IS})" + _q(3))
_PROD = re.compile(_q(1) + r"\s+(?:times|\*|x)\s+" + _q(2) + rf"(?P<is>{_IS})" + _q(3))
_CONV = re.compile(_q(1) + r"(?P<is>\s+(?:is|equals|converts to)(?:\s+equal\s+to|\s+(?:" + _HEDGES + r"))?\s+|\s*~?=\s*)"
                   + _q(3))


def _qty(v, u):
    parsed = _unit(u)
    return None if parsed is None else (_num(v), parsed[0], parsed[1])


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
        elif dims == tuple(-d for d in q3[1]) and value_si:
            true = (1 / value_si) / q3[2]            # a pace: '5 km in 25 min is 5 min/km'
        elif combine == "/" and m["cn"] in ("over", "in") and q1[1] == q2[1]:
            return None                              # '60 km/h over 50 km/h' may mean 'more than'
        elif combine == "/" and m["cn"] in ("in", "over") and prod_dims == q3[1]:
            # 'in' and 'over' can also mean 'for': '60 km/h in 2 h is 120 km' is a product
            true = (q1[0] * q1[2]) * (q2[0] * q2[2]) / q3[2]
        else:
            return "units", CONTRADICTED, \
                f"dimensions do not match: the result is {_dimtext(dims)}, the claim gives {_dimtext(q3[1])}"
        return "units", _close(m["v3"], true, hedged), f"the result is {true:g} {m['u3']}"
    m = _CONV.fullmatch(seg)
    if not m:
        return None
    q1, q3 = _qty(m["v1"], m["u1"]), _qty(m["v3"], m["u3"])
    if q1 is None or q3 is None or q1[1] != q3[1]:
        return None          # 'each 5 km is 30 min' is speech, not a conversion
    true = q1[0] * q1[2] / q3[2]
    return "units", _close(m["v3"], true, hedged or bool(_HEDGE.search(m["is"]))), \
        f"{m['v1']} {m['u1']} is {true:g} {m['u3']}"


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
    s = claim.strip()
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


# ---------------------------------------------------------------- sources and search
_INVISIBLE = dict.fromkeys(map(ord, "\u00ad\u200b\u200c\u200d\u2060\ufeff"))
_CURRENCY = "$\u00a2\u00a3\u00a4\u00a5\u20a3\u20a4\u20a6\u20a9\u20aa\u20ab\u20ac\u20ad\u20ae\u20b1\u20b4\u20b8\u20b9\u20ba\u20bd\u20bf"
_TILDES = "~\u223c\u301c"


def _plain(text):
    """NFKC form (so '\uff05' is '%', '\ufb01' is 'fi', composed and decomposed accents agree), without
    invisible characters (soft hyphen, zero-width space, BOM), every dash or minus as '-', every
    tilde as '~', straight quotes, lower case."""
    t = unicodedata.normalize("NFKC", text).translate(_INVISIBLE)
    t = "".join("-" if unicodedata.category(c) == "Pd" or c in "\u2212" else "~" if c in _TILDES else c for c in t)
    return t.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"').lower()


def _strict(text):
    """The text as written, for exact matching: _plain and single spaces. Punctuation, signs,
    currency and percent all stay."""
    return " ".join(_plain(text).split())


def _words(text):
    """The loosest reading, used to tell 'not there at all' (unsupported) from 'there in some form'
    (no verdict): words without punctuation, but every number whole, with its sign, currency,
    decimals, thousands and percent ('1,200', '-40', '3.9', '$5', '5%'), so a quote that changes a
    number is still unsupported. Currency set off by a space ('$ 5') is joined. Space-padded."""
    t = re.sub(r"(?<=\d)\s*[%\u2030\u2031]+", "%", _plain(text))
    t = re.sub(r"(?<![\w.])([" + _CURRENCY + r"])\s+(?=\d)", r"\1", t)
    toks = re.findall(r"(?:(?<![\w.%])[-+\u00b1])?[" + _CURRENCY + r"]?(?:\d(?:[\d.,]*\d)?|\.\d+)%?|[^\W_\d]+", t)
    return " " + " ".join(toks) + " "


_JOIN = "-~%+\u00b1\u2213\u2030\u2031\u00b0" + _CURRENCY


def _clean_at(src, i, n):
    """True if src[i:i+n] stands on its own: no letter, digit, sign, currency, percent, degree or
    dash touches either end, no '.' or ',' joins it to more digits or letters ('1' in '1,200', '9' in
    '3.9', '5' in '.5'), and the nearest character past any spaces is not a dash or tilde ('$5M' in
    '$5M - $10M', '3' in '12 - 3')."""
    before, after = src[:i], src[i + n:]
    b, a = before[-1:], after[:1]
    if b and (b.isalnum() or b in _JOIN or (b in ".,'" and (before[-2:-1].isalnum() or src[i:i + 1].isalnum()))):
        return False
    if a and (a.isalnum() or a in _JOIN or (a in ".,'" and after[1:2].isalnum())):
        return False
    return before.rstrip()[-1:] not in ("-", "~") and after.lstrip()[:1] not in ("-", "~", "%")


_NOSPACE = ("CJK", "HIRAGANA", "KATAKANA", "HANGUL", "THAI", "LAO", "KHMER", "MYANMAR", "TIBETAN")


def _nospace_script(q):
    return any(unicodedata.name(c, "").startswith(_NOSPACE) for c in q)


def _quote_match(q, text):
    """'found' if the quote's exact characters stand on their own somewhere in text; 'near' if only
    its words are there in some form (other punctuation, a dash, part of a range); None if not."""
    qs, src = _strict(q).strip().rstrip(".,;:!"), _strict(text)
    if _nospace_script(qs):
        # words are not separated by spaces, so where a word ends cannot be told: never 'found'
        squash = lambda x: re.sub(r"\s+", "", x)
        return "near" if qs and squash(qs) in squash(src) else None
    if qs:
        i = src.find(qs)
        while i >= 0:
            if _clean_at(src, i, len(qs)):
                return "found"
            i = src.find(qs, i + 1)
    return "near" if _words(q).strip() and _words(q) in _words(text) else None


_ABBR = {"mr", "mrs", "ms", "dr", "prof", "st", "jr", "sr", "vs", "etc", "no", "fig", "inc", "ltd", "co", "corp",
         "gen", "col", "lt", "sgt", "capt", "rev", "hon", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep",
         "sept", "oct", "nov", "dec", "approx", "dept", "est", "mt", "ft", "al", "cf", "ca"}


def _sentences(text):
    """Split a source into sentences, erring toward NOT splitting: never after an abbreviation
    ('Mr.', 'Dr.'), a single letter ('J.') or a word with dots in it ('U.S.'), so a fragment of a
    longer sentence is never taken for a whole one."""
    out, start = [], 0
    for m in re.finditer(r"[.!?][\"'\u201d\u2019)]*\s+(?=[\"'\u201c\u2018(]?[A-Z0-9])|\n\s*\n", text):
        if m.group(0)[0] == ".":
            before = text[start:m.start()]
            if before.rstrip().endswith("."):
                continue                     # an ellipsis ('...' or '. . .') does not end a sentence
            prev = re.search(r"([A-Za-z][A-Za-z.]*)$", before)
            if prev and ("." in prev.group(1) or prev.group(1).lower() in _ABBR
                         or (prev.group(1)[0].isupper() and len(prev.group(1)) <= 5)):
                continue                     # 'U.S.', 'Mr.', and any short capitalised word: 'Sen.', 'Bros.', 'J.'

        out.append(text[start:m.end()])
        start = m.end()
    out.append(text[start:])
    return [_strict(x).strip().rstrip(".!?") for x in out if x.strip()]


_QUOTE = re.compile(r'["\u201c]([^"\u201d]{8,})["\u201d]')


def load_sources(paths):
    """Read the user's documents (files, or every text file in a folder) into (name, text) pairs."""
    out = []
    for p in paths or []:
        p = Path(p)
        files = sorted(x for x in p.rglob("*") if x.is_file()) if p.is_dir() else [p]
        for f in files:
            try:
                out.append((str(f), f.read_text(encoding="utf-8-sig", errors="replace")))
            except OSError as e:
                raise OSError(f"cannot read source {f}: {e}") from None
    return out


def check_sources(claim, corpus):
    if not corpus:
        return []
    quotes = _QUOTE.findall(claim)
    if quotes:
        out = []
        for q in quotes:
            res = [(name, _quote_match(q, text)) for name, text in corpus]
            hit = next((name for name, r in res if r == "found"), None)
            near = hit or next((name for name, r in res if r == "near"), None)
            if hit:
                out.append(Finding(claim, FOUND, "sources", "the quoted words appear in the sources "
                                   "(not proof they are true or correctly attributed)", hit))
            elif near:
                out.append(Finding(claim, NOT_CHECKED, "sources", "the quoted words appear in the sources only in another "
                                   "form (other punctuation, a dash or range, part of a longer number)", near))
            else:
                out.append(Finding(claim, UNSUPPORTED, "sources", f"quoted passage not found in the sources: {q!r}"))
        if any(len(x.strip()) < 8 for x in re.findall(r'["\u201c]([^"\u201d]+)["\u201d]', claim)):
            out.append(Finding(claim, NOT_CHECKED, "sources", "a quote under 8 characters is too short to look for"))
        if not any(f.label == UNSUPPORTED for f in out) and any(f.label == NOT_CHECKED for f in out):
            return [f for f in out if f.label == NOT_CHECKED]   # every quote must be found for 'found'
        return out
    if len(claim.split()) >= 6:
        # the whole claim must be a whole sentence of a source, so 'It is not true that X.' never
        # verifies X, and a sentence with a condition cut off never matches its shorter form
        sentence = _strict(claim).strip().rstrip(".!?")
        hit = next((name for name, text in corpus if sentence in _sentences(text)), None)
        if hit:
            return [Finding(claim, FOUND, "sources", "the sentence appears in the sources (not proof it is true)", hit)]
    return []


def _search_text(url_template, query, timeout=20):
    url = url_template.replace("{q}", urllib.parse.quote(query))
    req = urllib.request.Request(url, headers={"user-agent": "candor-truth/1"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read().decode("utf-8", "replace")
    try:
        data = json.loads(raw)
        parts = []

        def walk(x):
            if isinstance(x, str):
                parts.append(x)
            elif isinstance(x, dict):
                for v in x.values():
                    walk(v)
            elif isinstance(x, list):
                for v in x:
                    walk(v)
        walk(data)
        return url, " \n".join(parts)
    except ValueError:
        return url, html.unescape(re.sub(r"<[^>]+>", " ", raw))


def check_search(claim, url_template):
    if not url_template:
        return []
    out = []
    for q in _QUOTE.findall(claim):
        try:
            url, text = _search_text(url_template, q)
        except Exception as e:                       # the search is optional: a failure leaves the quote unchecked
            out.append(Finding(claim, NOT_CHECKED, "search", f"search failed: {' '.join(str(e).split())[:120]}"))
            continue
        out.append(Finding(claim, NOT_CHECKED, "search", "the quoted words appear in the search results; "
                           "search cannot confirm a quote, only show it missing", url)
                   if _quote_match(q, text) else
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
        check confirmed it; otherwise found in sources if the words are in the user's documents;
        otherwise not checked."""
        if "?" in _QUOTE.sub("", claim):
            return Finding(claim, NOT_CHECKED, "", "a question, not a claim")
        found = (check_arithmetic(claim) + check_units(claim) + check_facts(claim)
                 + check_sources(claim, self.corpus) + check_search(claim, self.search_url))
        for label in (CONTRADICTED, UNSUPPORTED, VERIFIED, FOUND):
            hits = [f for f in found if f.label == label]
            if hits:
                return Finding(claim, label, "+".join(dict.fromkeys(f.check for f in hits)),
                               "; ".join(dict.fromkeys(f.reason for f in hits)),
                               "; ".join(dict.fromkeys(f.source for f in hits if f.source)))
        notes = [f for f in found if f.reason]                     # a failed search, for example
        return Finding(claim, NOT_CHECKED, notes[0].check if notes else "", "; ".join(f.reason for f in notes))

    def check_all(self, claims):
        return [self.check(c) for c in claims]


def summary(findings):
    n = len(findings)
    counts = {lab: sum(f.label == lab for f in findings)
              for lab in (VERIFIED, CONTRADICTED, UNSUPPORTED, FOUND, NOT_CHECKED)}
    checked = n - counts[NOT_CHECKED]
    return (f"{checked} of {n} claim(s) got a label from code: {counts[VERIFIED]} verified (arithmetic, units or "
            f"a table fact, every part right), {counts[CONTRADICTED]} contradicted, {counts[UNSUPPORTED]} unsupported, "
            f"{counts[FOUND]} found in sources (the words are there; not proof); "
            f"{counts[NOT_CHECKED]} not checked by code (no verdict, not a pass)")

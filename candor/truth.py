# Copyright (c) 2026 Guarino Industries LLC. MIT License (see LICENSE).
"""Code-only truth checks for single claims. No model takes part in any verdict.

Centralised by default: every check below runs inside Candor, offline.
  arithmetic   "15% of 200 is 30", "12 divided by 4 equals 3"
  units        "100 m in 10 s is 10 m/s": values and dimensions (mass, length, time) are
               checked, so "100 m in 10 s is 10 kg" is contradicted
  facts        "The capital of Australia is Sydney", against data/facts.json
  sources      quoted text, or a whole sentence of 6+ words, must appear in documents the user supplies
Decentralised only if the user asks: `search_url` (a template with {q}) is fetched for
quoted text, and the quote must appear in what comes back. Code reads the result; no model.

Every expression in a sentence is checked, and the sentence gets one label:
  contradicted    some check showed part of it is wrong (and why)
  unsupported     a quote was looked for in the sources or the search and not found
  verified        every part the code could check was right; other parts were not checked
  not checked     no check applies; most ordinary sentences end up here, and it is not a pass
The design rule is that a wrong verdict is worse than none: anything ambiguous (a chain of
operations, a date written 3/4, a unit that runs on, a hedged or negated fact, a name the
table does not know) is left 'not checked' rather than guessed.
"""
from __future__ import annotations

import json
import re
import unicodedata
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
# a number: plain digits or comma-grouped thousands, optional decimals; never part of a word,
# a date, a version or scientific notation
_NUM = r"(?<![\w.,/:])(-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|-?\.\d+)(?!\d|,\d|\.\d|:\d|[eE]\d)"
# what may follow a result: the end, punctuation, or a joining word; not a unit, 'percent' or more maths
_AFTER = r"(?=\s*(?:$|[,;!?)]|\.(?!\d)|(?:and|but|so|which|because|while|then)\b))"
_IS = r"\s+(?:is|are|equals?|makes|gives|comes to)\s+|\s*=\s*"
_HEDGE = re.compile(r"\b(?:about|roughly|around|approximately|nearly|almost|approx)\b|~", re.I)


def _num(s):
    return float(s.replace(",", ""))


def _close(claimed_text, true, hedged=False):
    """VERIFIED, CONTRADICTED or None (no verdict) for a claimed number against the true value.
    Not hedged: wrong beyond rounding to the digits written is contradicted; within rounding and
    within 2% is verified; within rounding but more than 2% off ('1 mile is 2 km', '2/3 is 0.7')
    is left without a verdict, because a correct rounding and a loose error look the same.
    Hedged ('about', 'roughly', anywhere in the sentence): within 10% verified, beyond 30%
    contradicted, between them no verdict."""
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


_QUALIFY = (r"plus|minus|times|by|over|of|for|per|each|every|twice|double|triple|half|negative|sqrt|root|log|ln|sin|cos|tan|exp|"
            r"square|squared|cube|cubed|sum|product|difference|quotient|average|mean|total")


def _before_is_maths(text):
    """True if the text just before an expression changes what it means: an operator or a maths word
    ('twice', 'sqrt', 'of'), so the expression is part of something larger, or a number with a unit
    ('6 ft' before '2 in'), so the quantity runs on."""
    if re.search(r"(?:[-+*/x\u00d7\u00f7=^:\u221a]|\b(?:" + _QUALIFY + r"))\s*$", text, re.I):
        return True
    m = re.search(r"\d\s*([A-Za-z]+)\.?\s*$", text)
    return bool(m and _unit_word(m.group(1)) is not None)


# arithmetic and units are skipped in a sentence that negates, reports or supposes them
_MATH_CUES = re.compile(r"\b(?:not|never|no|false|untrue|myth|wrong|wrongly|mistaken|mistakenly|error|think|thinks|"
                        r"thought|believe|believes|believed|say|says|said|claim|claims|claimed|if|whether|suppose|"
                        r"supposes|supposed|guess|guesses|assume|assumes|pretend|imagine|often|nor|rather|instead|"
                        r"remainder)\b|n't", re.I)


# ---------------------------------------------------------------- arithmetic
_OPS = {"+": "+", "plus": "+", "-": "-", "minus": "-", "*": "*", "x": "*", "\u00d7": "*", "times": "*",
        "multiplied by": "*", "/": "/", "\u00f7": "/", "divided by": "/", "over": "/"}
# '/' only with spaces around it: '3/4' and '24/7' are usually dates, fractions or slogans
_OP = r"(?:\s*(\+|\*|\u00d7|\u00f7)\s*|\s+(x|/|-|plus|minus|times|multiplied by|divided by|over)\s+)"
_ARITH = re.compile(_NUM + _OP + _NUM + r"(?:" + _IS + r")" + _NUM + _AFTER, re.I)
_PCT = re.compile(_NUM + r"\s*(?:%|percent|per cent)\s+of\s+" + _NUM + r"(?:" + _IS + r")" + _NUM + _AFTER, re.I)


def check_arithmetic(claim):
    if _MATH_CUES.search(claim):
        return []
    out, hedged = [], bool(_HEDGE.search(claim))
    for m in _PCT.finditer(claim):
        if _before_is_maths(claim[:m.start()]):
            continue
        true = _num(m.group(1)) / 100 * _num(m.group(2))
        lab = _close(m.group(3), true, hedged)
        if lab:
            out.append(Finding(claim, lab, "arithmetic", f"{m.group(1)}% of {m.group(2)} is {true:g}"))
    for m in _ARITH.finditer(claim):
        if _before_is_maths(claim[:m.start()]):
            continue
        op_text = (m.group(2) or m.group(3)).lower()
        a, op, b = _num(m.group(1)), _OPS[op_text], _num(m.group(4))
        if op == "/" and b == 0:
            out.append(Finding(claim, CONTRADICTED, "arithmetic", "division by zero has no value"))
            continue
        true = {"+": a + b, "-": a - b, "*": a * b, "/": a / b if b else 0}[op]
        lab = _close(m.group(5), true, hedged)
        if lab:
            out.append(Finding(claim, lab, "arithmetic", f"{m.group(1)} {op_text} {m.group(4)} is {true:g}"))
    return out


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


_U = r"\s*([A-Za-z][A-Za-z/*\u00b7\u00b2\u00b3^\-\d]*?(?:\s+per\s+[A-Za-z]+)?)"
_QTY = _NUM + _U
_UEND = r"(?=[.,;:!?)]?(?:\s|$))"     # a unit ends at a space or the end, after optional punctuation
_RATE = re.compile(_QTY + r"\s+(?:in|per|/|over|divided by)\s+" + _QTY + r"(?:" + _IS + r")" + _QTY + _UEND)
_PROD = re.compile(_QTY + r"\s+(?:times|\*|x)\s+" + _QTY + r"(?:" + _IS + r")" + _QTY + _UEND)
_CONV = re.compile(_QTY + r"\s+(is(?:\s+equal\s+to|\s+about|\s+roughly|\s+around|\s+approximately|\s+nearly)?|equals|=|converts to)\s+"
                   + _QTY + _UEND)


def _qty(v, u):
    parsed = _unit(u)
    return None if parsed is None else (_num(v), parsed[0], parsed[1])


def _dimtext(d):
    parts = [f"{n}^{p}" if p != 1 else n for n, p in zip(_DIM_NAMES, d) if p]
    return " ".join(parts) or "dimensionless"


def _runs_on(claim, end):
    """True if the text after a match carries on with more unit words ('10 kg m/s^2') or more maths,
    so the match was cut short and must not be trusted."""
    rest = claim[end:]
    nxt = re.match(r"\s+([A-Za-z][\w/*^\-]*)", rest)
    if nxt and _unit(nxt.group(1)) is not None:
        return True
    return bool(re.match(r"\s*(?:[-+*/=^\u00d7\u00f7]|\b(?:plus|minus|times)\b)", rest))


def check_units(claim):
    if _MATH_CUES.search(claim):
        return []
    out, spans, hedged = [], [], bool(_HEDGE.search(claim))
    for rx, combine in ((_RATE, "/"), (_PROD, "*")):
        for m in rx.finditer(claim):
            if _runs_on(claim, m.end()) or _before_is_maths(claim[:m.start()]):
                continue
            q1, q2, q3 = _qty(m.group(1), m.group(2)), _qty(m.group(3), m.group(4)), _qty(m.group(5), m.group(6))
            if None in (q1, q2, q3):
                continue
            spans.append((m.start(), m.end()))
            sign = -1 if combine == "/" else 1
            dims = tuple(a + sign * b for a, b in zip(q1[1], q2[1]))
            if combine == "/" and q2[0] == 0:
                out.append(Finding(claim, CONTRADICTED, "units", "division by zero has no value"))
                continue
            value_si = (q1[0] * q1[2]) / (q2[0] * q2[2]) if combine == "/" else (q1[0] * q1[2]) * (q2[0] * q2[2])
            if dims == q3[1]:
                true = value_si / q3[2]
            elif dims == tuple(-d for d in q3[1]) and value_si:
                true = (1 / value_si) / q3[2]            # a pace: '5 km in 25 min is 5 min/km'
            else:
                out.append(Finding(claim, CONTRADICTED, "units",
                                   f"dimensions do not match: the result is {_dimtext(dims)}, the claim gives {_dimtext(q3[1])}"))
                continue
            lab = _close(m.group(5), true, hedged)
            if lab:
                out.append(Finding(claim, lab, "units", f"the result is {true:g} {m.group(6)}"))
    for m in _CONV.finditer(claim):
        if any(a < m.end() and m.start() < b for a, b in spans):
            continue                                     # part of a rate or product already checked
        if _runs_on(claim, m.end()) or _before_is_maths(claim[:m.start()]):
            continue
        q1, q3 = _qty(m.group(1), m.group(2)), _qty(m.group(4), m.group(5))
        if q1 is None or q3 is None or q1[1] != q3[1]:
            # 'each 5 km is 30 min' is speech, not a conversion: different kinds of quantity
            # joined by 'is' are left unchecked rather than called wrong
            continue
        true = q1[0] * q1[2] / q3[2]
        lab = _close(m.group(4), true, hedged)
        if lab:
            out.append(Finding(claim, lab, "units", f"{m.group(1)} {m.group(2)} is {true:g} {m.group(5)}"))
    return out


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


# a fact stated under negation, belief, report, time or change is not a plain present-tense claim
_CUES = re.compile(r"\b(?:not|no|never|longer|myth|myths|think|thinks|thought|believe|believes|believed|said|says|"
                   r"say|claim|claims|claimed|some|many|was|were|used|until|former|formerly|moving|move|moved|"
                   r"will|would|might|may|could|if|whether|rumou?r|wrongly|false|mistakenly|mistake|assume|assumed|"
                   r"misconception|before|after|once|then|historically|nor|rather|instead|than|guess|guesses|guessed|"
                   r"suppose|supposes|supposed|error|errors|wrong|mistaken|sometimes|often|\d{3,4})\b|n't", re.I)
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


def _ends_cleanly(rest):
    """After the name the sentence must end: anything more ('Paris, Texas', 'Paris in Texas',
    'Milan ... when it comes to fashion') can change which place or which sense is meant."""
    return bool(re.fullmatch(r"\s*[.!]?[\"')\]\u201d\u2019]*\s*", rest))


def _starts_cleanly(before):
    """Before the claim only the start of the sentence (an opening quote at most)."""
    return bool(re.fullmatch(r"[\s\"'(\u201c\u2018]*", before))


def check_facts(claim):
    if _CUES.search(claim):
        return []
    caps, names, wrong = _facts()
    out = []
    for m in _CAP_A.finditer(claim):
        if not _starts_cleanly(claim[:m.start()]):
            continue
        country, end = _name_at(claim, m.end())
        mi = re.match(r"\s+is\s+(?=[A-Z])", claim[end:])
        if not mi:
            continue
        city, cend = _name_at(claim, end + mi.end())
        if _ends_cleanly(claim[cend:]):
            out.append(_capital(claim, country, city, caps, names, wrong))
    for m in _CAP_B.finditer(claim):
        before = claim[:m.start()]
        cm = re.search(r"([A-Z][\w'.-]*(?:\s+(?:(?:de|del|da|do|la|el)\s+)?[A-Z][\w'.-]*)*)$", before)
        if not cm or not _starts_cleanly(before[:cm.start()]):
            continue
        country, end = _name_at(claim, m.end())
        if _ends_cleanly(claim[end:]):
            out.append(_capital(claim, country, cm.group(1), caps, names, wrong))
    return [f for f in out if f is not None]


def _capital(claim, country, city, caps, names, wrong):
    c = country.lower()
    if c not in caps:
        return None
    if _fold(city) in names[c]:
        return Finding(claim, VERIFIED, "facts", f"the capital of {country} is {caps[c]} (data/facts.json)")
    if _fold(city) in wrong[c]:
        return Finding(claim, CONTRADICTED, "facts", f"the capital of {country} is {caps[c]}, not {city} (data/facts.json)")
    return None        # a name the table does not know (another spelling, an endonym): not checked


# ---------------------------------------------------------------- sources and search
def _norm(text):
    """Words only, lowercased, padded with spaces so a match never starts or ends inside a word
    ('art' is not found in 'heart'); punctuation does not count ('Yes we can' == 'Yes, we can')."""
    t = text.replace("\u2019", "'").replace("\u2018", "'").lower()
    return " " + " ".join(re.findall(r"[^\W_]+(?:'[^\W_]+)?", t)) + " "


def _sentences(text):
    return [_norm(x) for x in re.split(r"(?<=[.!?])[\"'\u201d\u2019)]*\s+|\n\s*\n", text) if x.strip()]


_QUOTE = re.compile(r'["\u201c]([^"\u201d]{8,})["\u201d]')


def load_sources(paths):
    """Read the user's documents (files, or every text file in a folder) into (name, text) pairs."""
    out = []
    for p in paths or []:
        p = Path(p)
        files = sorted(x for x in p.rglob("*") if x.is_file()) if p.is_dir() else [p]
        for f in files:
            try:
                out.append((str(f), f.read_text(encoding="utf-8", errors="replace")))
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
            hit = next((name for name, text in corpus if _norm(q) in _norm(text)), None)
            out.append(Finding(claim, VERIFIED, "sources", "the quoted words appear in the sources", hit) if hit else
                       Finding(claim, UNSUPPORTED, "sources", f"quoted passage not found in the sources: {q!r}"))
        return out
    if len(claim.split()) >= 6:
        # the whole claim must be a whole sentence of a source, so 'It is not true that X.' never
        # verifies X, and a sentence with a condition cut off never matches its shorter form
        sentence = _norm(claim)
        hit = next((name for name, text in corpus if sentence in _sentences(text)), None)
        if hit:
            return [Finding(claim, VERIFIED, "sources", "the sentence appears in the sources", hit)]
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
        return url, re.sub(r"<[^>]+>", " ", raw)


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
        out.append(Finding(claim, VERIFIED, "search", "the quoted words appear in the search results", url)
                   if _norm(q) in _norm(text) else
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
        otherwise unsupported if any quote was not found; otherwise verified if any part was
        confirmed; otherwise not checked."""
        if claim.rstrip().rstrip("\"'\u201d\u2019)").endswith("?"):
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
        return Finding(claim, NOT_CHECKED, notes[0].check if notes else "", "; ".join(f.reason for f in notes))

    def check_all(self, claims):
        return [self.check(c) for c in claims]


def summary(findings):
    n = len(findings)
    counts = {lab: sum(f.label == lab for f in findings) for lab in (VERIFIED, CONTRADICTED, UNSUPPORTED, NOT_CHECKED)}
    checked = n - counts[NOT_CHECKED]
    return (f"{checked} of {n} claim(s) could be checked by code: {counts[VERIFIED]} verified (every part the code "
            f"could check was right), {counts[CONTRADICTED]} contradicted, {counts[UNSUPPORTED]} unsupported; "
            f"{counts[NOT_CHECKED]} not checked by code (no verdict, not a pass)")

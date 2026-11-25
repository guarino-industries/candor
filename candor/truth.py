# Copyright (c) 2026 Guarino Industries LLC. MIT License (see LICENSE).
"""Code-only truth checks for single claims. No model takes part in any verdict.

Centralised by default: every check below runs inside Candor, offline.
  arithmetic   "15% of 200 is 30", "12 divided by 4 equals 3"
  units        "100 m in 10 s is 10 m/s", "1 mile is 1.6 km": values and dimensions
               (mass, length, time) are checked, so "10 m/s is 10 kg" is caught
  facts        "The capital of Australia is Sydney", against data/facts.json
  sources      quoted text, or a whole sentence, must appear in documents the user supplies
Decentralised only if the user asks: `search_url` (a template with {q}) is fetched for
quoted text, and the quote must appear in what comes back. Code reads the result; no model.

Each claim gets one label:
  verified        a check confirmed it
  contradicted    a check showed it is wrong (and why)
  unsupported     a quote was looked for in the sources (or search) and not found
  not checked     no check applies; most ordinary sentences end up here
A label says what the code could show, never that a claim is true in general.
"""
from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

VERIFIED, CONTRADICTED, UNSUPPORTED, NOT_CHECKED = "verified", "contradicted", "unsupported", "not checked"
DATA = Path(__file__).resolve().parent / "data"

_NUM = r"(-?\d[\d,]*(?:\.\d+)?|-?\.\d+)"


def _num(s):
    return float(s.replace(",", ""))


def _close(claimed_text, true):
    """True if the claimed number matches: within rounding to the digits it was written with, and
    within 2% of the true value (so '1 mile is 2 km' is wrong even though 1.61 rounds to 2)."""
    claimed = _num(claimed_text)
    decimals = len(claimed_text.split(".")[1]) if "." in claimed_text else 0
    err = abs(claimed - true)
    if err <= 1e-9 * max(1.0, abs(true)):
        return True
    return err <= 0.5 * 10 ** -decimals and err <= 0.02 * abs(true)


@dataclass
class Finding:
    claim: str
    label: str = NOT_CHECKED
    check: str = ""          # which check decided: arithmetic, units, facts, sources, search
    reason: str = ""
    source: str = ""


# ---------------------------------------------------------------- arithmetic
_IS = r"\s*(?:is|are|equals?|=|makes|gives|comes to)\s*"
_OPS = {"+": "+", "plus": "+", "-": "-", "minus": "-", "*": "*", "x": "*", "\u00d7": "*", "times": "*",
        "multiplied by": "*", "/": "/", "\u00f7": "/", "divided by": "/", "over": "/"}
_END = r"(?![\w%]|\.\d)"          # the number ends here (a full stop may follow)
_ARITH = re.compile(_NUM + r"\s*(\+|-|\*|x|\u00d7|/|\u00f7|plus|minus|times|multiplied by|divided by|over)\s*"
                    + _NUM + _IS + _NUM + _END, re.I)
_PCT = re.compile(_NUM + r"\s*(?:%|percent)\s+of\s+" + _NUM + _IS + _NUM + _END, re.I)


def check_arithmetic(claim):
    m = _PCT.search(claim)
    if m:
        true = _num(m.group(1)) / 100 * _num(m.group(2))
        ok = _close(m.group(3), true)
        return Finding(claim, VERIFIED if ok else CONTRADICTED, "arithmetic",
                       f"{m.group(1)}% of {m.group(2)} is {true:g}")
    m = _ARITH.search(claim)
    if m:
        a, op, b = _num(m.group(1)), _OPS[m.group(2).lower()], _num(m.group(3))
        if op == "/" and b == 0:
            return Finding(claim, CONTRADICTED, "arithmetic", "division by zero")
        true = {"+": a + b, "-": a - b, "*": a * b, "/": a / b if b else 0}[op]
        ok = _close(m.group(4), true)
        return Finding(claim, VERIFIED if ok else CONTRADICTED, "arithmetic",
                       f"{m.group(1)} {m.group(2)} {m.group(3)} is {true:g}")
    return None


# ---------------------------------------------------------------- units and dimensions
# dimension vector (mass, length, time) and the factor to SI
_UNITS = {
    "kg": ((1, 0, 0), 1.0), "kilogram": ((1, 0, 0), 1.0), "g": ((1, 0, 0), 1e-3), "gram": ((1, 0, 0), 1e-3),
    "mg": ((1, 0, 0), 1e-6), "milligram": ((1, 0, 0), 1e-6), "t": ((1, 0, 0), 1e3), "tonne": ((1, 0, 0), 1e3),
    "lb": ((1, 0, 0), 0.45359237), "pound": ((1, 0, 0), 0.45359237),
    "m": ((0, 1, 0), 1.0), "metre": ((0, 1, 0), 1.0), "meter": ((0, 1, 0), 1.0),
    "km": ((0, 1, 0), 1e3), "kilometre": ((0, 1, 0), 1e3), "kilometer": ((0, 1, 0), 1e3),
    "cm": ((0, 1, 0), 1e-2), "centimetre": ((0, 1, 0), 1e-2), "centimeter": ((0, 1, 0), 1e-2),
    "mm": ((0, 1, 0), 1e-3), "millimetre": ((0, 1, 0), 1e-3), "millimeter": ((0, 1, 0), 1e-3),
    "mile": ((0, 1, 0), 1609.344), "mi": ((0, 1, 0), 1609.344), "ft": ((0, 1, 0), 0.3048),
    "foot": ((0, 1, 0), 0.3048), "feet": ((0, 1, 0), 0.3048), "inch": ((0, 1, 0), 0.0254),
    "in": ((0, 1, 0), 0.0254),
    "s": ((0, 0, 1), 1.0), "sec": ((0, 0, 1), 1.0), "second": ((0, 0, 1), 1.0), "min": ((0, 0, 1), 60.0),
    "minute": ((0, 0, 1), 60.0), "h": ((0, 0, 1), 3600.0), "hr": ((0, 0, 1), 3600.0), "hour": ((0, 0, 1), 3600.0),
    "day": ((0, 0, 1), 86400.0),
    "n": ((1, 1, -2), 1.0), "newton": ((1, 1, -2), 1.0), "j": ((1, 2, -2), 1.0), "joule": ((1, 2, -2), 1.0),
    "kj": ((1, 2, -2), 1e3), "w": ((1, 2, -3), 1.0), "watt": ((1, 2, -3), 1.0), "kw": ((1, 2, -3), 1e3),
    "pa": ((1, -1, -2), 1.0), "pascal": ((1, -1, -2), 1.0), "kpa": ((1, -1, -2), 1e3),
    "hz": ((0, 0, -1), 1.0), "hertz": ((0, 0, -1), 1.0),
    "l": ((0, 3, 0), 1e-3), "litre": ((0, 3, 0), 1e-3), "liter": ((0, 3, 0), 1e-3), "ml": ((0, 3, 0), 1e-6),
    "mph": ((0, 1, -1), 1609.344 / 3600), "kph": ((0, 1, -1), 1000 / 3600),
}
_DIM_NAMES = ("mass", "length", "time")


def _unit_word(w):
    w = w.lower().strip(".")
    if w in _UNITS:
        return _UNITS[w]
    for suf in ("es", "s"):                      # plurals: metres, seconds, inches
        if w.endswith(suf) and w[: -len(suf)] in _UNITS and len(w) > 3:
            return _UNITS[w[: -len(suf)]]
    return None


def _unit(expr):
    """Parse a unit expression such as 'm/s', 'km per hour', 'kg*m/s^2', 'm s^-1'. None if not a unit."""
    expr = expr.strip().lower().replace("per", "/").replace("\u00b7", "*").replace("\u00b2", "^2").replace("\u00b3", "^3")
    if not expr or not re.fullmatch(r"[a-z]+(?:\^-?\d)?(?:\s*[*/ ]\s*[a-z]+(?:\^-?\d)?)*", expr):
        return None
    dims, scale, sign = [0, 0, 0], 1.0, 1
    for tok in re.findall(r"[*/]|[a-z]+(?:\^-?\d)?", expr):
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


_QTY = _NUM + r"\s*([a-zA-Z][a-zA-Z/*\u00b7\u00b2\u00b3^\-\d]*?(?:\s+per\s+[a-zA-Z]+)?)"
_UEND = r"(?=[.,;:!?)]?(?:\s|$))"     # a unit ends at a space or the end, after optional punctuation
_RATE = re.compile(_QTY + r"\s+(?:in|per|/|over|divided by)\s+" + _QTY + _IS + _QTY + _UEND, re.I)
_PROD = re.compile(_QTY + r"\s+(?:times|\*|x|for)\s+" + _QTY + _IS + _QTY + _UEND, re.I)
_CONV = re.compile(_QTY + r"\s+(?:is|equals|=|is equal to|is about|is roughly|converts to)\s+" + _QTY + _UEND, re.I)


def _qty(v, u):
    parsed = _unit(u)
    return None if parsed is None else (_num(v), parsed[0], parsed[1])


def _dimtext(d):
    parts = [f"{n}^{p}" if p != 1 else n for n, p in zip(_DIM_NAMES, d) if p]
    return " ".join(parts) or "dimensionless"


def _unit_continues(claim, m):
    """True if the text right after a match carries on with more unit words ('10 kg m/s^2'), so the
    unit was cut short and the match must not be trusted."""
    nxt = re.match(r"\s+([A-Za-z][\w/*^\-]*)", claim[m.end():])
    return bool(nxt) and _unit(nxt.group(1)) is not None


def check_units(claim):
    for rx, combine in ((_RATE, "/"), (_PROD, "*")):
        m = rx.search(claim)
        if not m or _unit_continues(claim, m):
            continue
        q1, q2, q3 = _qty(m.group(1), m.group(2)), _qty(m.group(3), m.group(4)), _qty(m.group(5), m.group(6))
        if None in (q1, q2, q3):
            continue
        sign = -1 if combine == "/" else 1
        dims = tuple(a + sign * b for a, b in zip(q1[1], q2[1]))
        if q2[0] == 0 and combine == "/":
            return Finding(claim, CONTRADICTED, "units", "division by zero")
        value_si = (q1[0] * q1[2]) / (q2[0] * q2[2]) if combine == "/" else (q1[0] * q1[2]) * (q2[0] * q2[2])
        if dims != q3[1]:
            return Finding(claim, CONTRADICTED, "units",
                           f"dimensions do not match: the result is {_dimtext(dims)}, the claim gives {_dimtext(q3[1])}")
        true_in_claimed_unit = value_si / q3[2]
        ok = _close(m.group(5), true_in_claimed_unit)
        return Finding(claim, VERIFIED if ok else CONTRADICTED, "units",
                       f"the result is {true_in_claimed_unit:g} {m.group(6)}")
    m = _CONV.search(claim)
    if m and not _unit_continues(claim, m):
        q1, q3 = _qty(m.group(1), m.group(2)), _qty(m.group(3), m.group(4))
        if q1 is not None and q3 is not None:
            if q1[1] != q3[1]:
                # 'each 5 km is 30 min' is speech, not a conversion: different kinds of quantity
                # joined by 'is' are left unchecked rather than called wrong
                return None
            true = q1[0] * q1[2] / q3[2]
            ok = _close(m.group(3), true)
            return Finding(claim, VERIFIED if ok else CONTRADICTED, "units", f"{m.group(1)} {m.group(2)} is {true:g} {m.group(4)}")
    return None


# ---------------------------------------------------------------- facts
def _facts():
    caps = {}
    for f in json.loads((DATA / "facts.json").read_text(encoding="utf-8")):
        caps[f["country"].lower()] = f["capital"]
    return caps


_CAPS = None
_CAP1 = re.compile(r"\bthe capital (?:city )?of (?:the )?([A-Z][\w .'-]*?) is ([A-Z][\w.'-]*(?: [A-Z][\w.'-]*)*)", re.I)
_CAP2 = re.compile(r"\b([A-Z][\w.'-]*(?: [A-Z][\w.'-]*)*) is the capital (?:city )?of (?:the )?([A-Z][\w .'-]*?)(?=[.,;!?]|$)", re.I)


def check_facts(claim):
    global _CAPS
    if _CAPS is None:
        _CAPS = _facts()
    for rx, country_first in ((_CAP1, True), (_CAP2, False)):
        m = rx.search(claim)
        if not m:
            continue
        country, city = (m.group(1), m.group(2)) if country_first else (m.group(2), m.group(1))
        country, city = country.strip().rstrip(".").lower(), city.strip().rstrip(".")
        words = country.split()
        for k in range(len(words), 0, -1):              # 'spain today' -> 'spain'
            if " ".join(words[:k]) in _CAPS:
                country = " ".join(words[:k])
                break
        if country in _CAPS:
            true = _CAPS[country]
            ok = city.lower() == true.lower()
            return Finding(claim, VERIFIED if ok else CONTRADICTED, "facts",
                           f"the capital of {country.title()} is {true} (data/facts.json)")
    return None


# ---------------------------------------------------------------- sources and search
def _norm(text):
    t = text.replace("\u201c", '"').replace("\u201d", '"').replace("\u2018", "'").replace("\u2019", "'")
    return " ".join(t.split()).lower()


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


def _find(snippets, corpus):
    for s in snippets:
        hit = next((name for name, text in corpus if _norm(s) in _norm(text)), None)
        if hit is None:
            return None, s
    return corpus and hit, None


def check_sources(claim, corpus):
    if not corpus:
        return None
    quotes = _QUOTE.findall(claim)
    if quotes:
        found_in, missing = _find(quotes, corpus)
        if missing is None:
            return Finding(claim, VERIFIED, "sources", "every quoted passage appears in the sources", found_in)
        return Finding(claim, UNSUPPORTED, "sources", f"quoted passage not found in the sources: {missing!r}")
    if len(claim.split()) >= 6:
        sentence = claim.strip().rstrip(".")
        hit = next((name for name, text in corpus if _norm(sentence) in _norm(text)), None)
        if hit:
            return Finding(claim, VERIFIED, "sources", "the sentence appears in the sources", hit)
    return None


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
        return None
    quotes = _QUOTE.findall(claim)
    if not quotes:
        return None
    for q in quotes:
        try:
            url, text = _search_text(url_template, q)
        except Exception as e:                       # the search is optional: a failure leaves the claim unchecked
            return Finding(claim, NOT_CHECKED, "search", f"search failed: {' '.join(str(e).split())[:120]}")
        if _norm(q) not in _norm(text):
            return Finding(claim, UNSUPPORTED, "search", f"quoted passage not found in search results: {q!r}", url)
    return Finding(claim, VERIFIED, "search", "every quoted passage appears in the search results", url)


# ---------------------------------------------------------------- all checks
_RANK = {CONTRADICTED: 3, VERIFIED: 2, UNSUPPORTED: 1, NOT_CHECKED: 0}


@dataclass
class TruthChecker:
    sources: list = field(default_factory=list)      # file or folder paths (centralised: read locally)
    search_url: str = ""                             # opt-in: a URL template with {q} (decentralised)

    def __post_init__(self):
        self.corpus = load_sources(self.sources)
        if self.search_url and "{q}" not in self.search_url:
            raise ValueError("search_url must contain {q} where the query goes")

    def check(self, claim):
        """The most decisive finding among all checks: contradicted > verified > unsupported > not checked."""
        found = [f for f in (check_arithmetic(claim), check_units(claim), check_facts(claim),
                             check_sources(claim, self.corpus), check_search(claim, self.search_url)) if f]
        return max(found, key=lambda f: _RANK[f.label]) if found else Finding(claim)

    def check_all(self, claims):
        return [self.check(c) for c in claims]


def summary(findings):
    n = len(findings)
    counts = {lab: sum(f.label == lab for f in findings) for lab in (VERIFIED, CONTRADICTED, UNSUPPORTED, NOT_CHECKED)}
    checked = n - counts[NOT_CHECKED]
    return (f"{checked} of {n} claim(s) could be checked by code: {counts[VERIFIED]} verified, "
            f"{counts[CONTRADICTED]} contradicted, {counts[UNSUPPORTED]} unsupported; "
            f"{counts[NOT_CHECKED]} not checked by code (no verdict, not a pass)")

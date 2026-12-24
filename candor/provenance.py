# Copyright (c) 2026 Guarino Industries LLC. MIT License (see LICENSE).
"""Provenance: does a stated number occur in the session's tool output?

truth.py asks whether arithmetic is right, whether units are consistent and
whether named facts match a reference. None of those asks whether a number
came from anywhere. This module extracts the numbers in a text and looks
for each in the trace of tool output. No model is consulted.

WHAT A MATCH MEANS. The label is TRACE_MATCHED, not "verified". It says the
number occurs in the trace at the precision written, on the same unit where
both sides write one. It does not say a tool computed it (inputs, echoes
and error text match too), and it does not say it is the quantity the text
attaches it to. A reviewer's ladder puts it well: (0) unsupported, (1)
occurs in the trace, (2) units agree, (3) it is the right quantity, (4) the
calculation is reproducible. This module reaches 1, and 2 when both sides
write a unit. It never reaches 3 or 4.

The work is done in stages so each can be tested alone: normalize, extract,
parse, resolve units, compare, classify. Three earlier versions patched one
function and each patch left a neighbouring defect; the history is in the
tests, which keep every reported failure as a case.
"""
from __future__ import annotations

import re
import unicodedata
from decimal import Decimal, DecimalException, InvalidOperation, localcontext

TRACE_MATCHED = "trace-matched"
HEDGED = "hedged"
EXCLUDED = "excluded"
UNMATCHED = "UNMATCHED"

# ------------------------------------------------------------ 1. normalize


def normalize(text):
    """Remove formatting that changes nothing about the number.

    A Unicode minus sign, Markdown emphasis round a figure, a Greek mu and
    doubled spaces each used to stop the sign or the unit being read, and
    the check then fell back to comparing bare digits.
    """
    # NFKC is applied per character, and not to vulgar fractions or
    # super/subscripts: applied wholesale it turned one "half" sign into
    # the two numbers 1 and 2.
    t = "".join(
        c if (unicodedata.category(c) == "No" or "\u2070" <= c <= "\u209f")
        else unicodedata.normalize("NFKC", c) for c in text)
    t = t.replace("\u2212", "-").replace("\u03bc", "u").replace("\u00b5", "u")
    t = re.sub(r"`+", " ", t)
    t = t.replace("~~", "")              # strikethrough is not a tilde hedge
    t = re.sub(r"(?<=\d)_(?=[A-Za-z])", " ", t)
    t = re.sub(r"(?<=\d)_(?=\d)", "", t)
    # Emphasis marks are removed only where they open or close a word.
    # Deleting every "**" fused "3**2" into 32, which then matched.
    t = re.sub(r"(?<![\w)*_])[*_]+(?=[\w.$-])|(?<=[\w.%)])[*_]+(?![\w(*_])",
               "", t)
    t = re.sub(r"[ \t\u00a0\u2009\u202f]+", " ", t)
    # Scientific notation as prose writes it: "5 x 10^3", "5\u00d710\u00b3",
    # "10\u207b\u00b3". Left alone these were three numbers, or a bare
    # mantissa, or nothing.
    t = re.sub(r"(?<![\w.])10([\u207a\u207b]?[\u2070\u00b9\u00b2\u00b3\u2074-\u2079]+)",
               lambda m: "10^" + m.group(1).translate(_SUPERSCRIPT), t)
    t = re.sub(r"(?<![\d.])(\d+(?:\.\d+)?|\.\d+) ?[xX\u00d7\u00b7*] ?10\^[({]?([+-]?\d+)[)}]?",
               r"\1e\2", t)
    t = re.sub(r"(?<![\w.])10\^[({]?([+-]?\d+)[)}]?", r"1e\1", t)
    return t


_SUPERSCRIPT = str.maketrans(
    "\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079\u207a\u207b",
    "0123456789+-")


# ---------------------------------------------------------------- 2. units

_PREFIX = {"p": -12, "n": -9, "u": -6, "m": -3, "c": -2, "": 0, "k": 3,
           "M": 6, "G": 9}
# Longest first, so "min" is not read as milli-"in" and "Wh" not as "W".
_BASES = ("mol", "min", "rpm", "ppm", "psi", "bar", "cal", "mph", "kph",
          "gal", "USD", "EUR", "GBP", "fps", "bps", "dpi", "Wh", "Ah", "VA",
          "Pa", "Hz", "eV", "px", "pt", "Nm", "Sv", "Bq", "Gy", "Wb", "T",
          "dB", "lb", "ft", "hp", "oz", "yd", "lm", "lx", "°C", "°F", "%",
          "Ω", "W", "J", "g", "m", "s", "A", "V", "N", "L", "l", "b", "B", "t",
          "K", "C", "F", "h")
_ALT = "|".join(re.escape(b) for b in _BASES)
_END = r")(?![A-Za-z]|-[A-Za-z])"
# The plain form is tried first, so "pt" is points and not pico-tonnes and
# "min" is minutes and not milli-"in".
_UNIT_PLAIN = re.compile(r" ?()(" + _ALT + _END)
_UNIT_PREFIXED = re.compile(r" ?(k|M|G|m|u|c|n|p)(" + _ALT + _END)
# The rest of a compound unit: "/s", "/m2", "\u00b7m".
_COMPOUND = re.compile(
    r"(?:[/\u00b7][A-Za-z\u00b0\u03a9]+(?:\^?-?\d|[\u00b2\u00b3])?)+")
_PER_WORD = re.compile(r" per (square |cubic )?([a-z]+?)s?(?![A-Za-z])", re.I)
_WORD_PREFIX = {"nano": -9, "micro": -6, "milli": -3, "centi": -2, "": 0,
                "kilo": 3, "mega": 6, "giga": 9}
_WORD_BASE = {"watt": "W", "joule": "J", "gram": "g", "meter": "m",
              "metre": "m", "second": "s", "amp": "A", "ampere": "A",
              "volt": "V", "newton": "N", "pascal": "Pa", "hertz": "Hz",
              "liter": "L", "litre": "L", "byte": "B", "bit": "b",
              "calorie": "cal", "tonne": "t", "hour": "h", "minute": "min",
              "kelvin": "K", "percent": "%", "per cent": "%", "hr": "h",
              "sec": "s", "min": "min", "lb": "lb", "dollar": "USD",
              "euro": "EUR"}
_UNIT_WORD_AFTER = re.compile(
    r" ?(nano|micro|milli|centi|kilo|mega|giga)?("
    + "|".join(sorted(_WORD_BASE, key=len, reverse=True))
    + r")s?(?![A-Za-z]|-[A-Za-z])", re.I)


# A unit written in the wrong case ("5 KW", "5 kw", "50 HZ") is still a
# unit. Read as no unit at all, it let "5 KW" match a trace of "5 W".
_BASE_BY_LOWER = {}
for _b in _BASES:
    _BASE_BY_LOWER.setdefault(_b.lower(), _b)
_LOOSE_AFTER = re.compile(r" ?([A-Za-z°Ω%]{2,5})(?![A-Za-z]|-[A-Za-z])")
_CURRENCY = {"$": "USD", "€": "EUR", "£": "GBP"}
_RANGE_NEXT = re.compile(
    r" ?(?:-|\u2013|to) ?-?(?:\d[\d,]*(?:\.\d+)?|\.\d+)"
    r"(?:[eE][+-]?\d+)?")


def _loose_unit(token):
    """A known unit written all in capitals or all in lower case, or None.

    Only a plain unit or a kilo- prefix is accepted this way. Wider loose
    matching read "pA" as pascals and "gs" as gigaseconds.
    """
    if not (token.isupper() or token.islower()):
        return None
    low = token.lower()
    if len(low) >= 2 and low in _BASE_BY_LOWER:
        return (0, _BASE_BY_LOWER[low])
    if low[0] == "k" and low[1:] in _BASE_BY_LOWER:
        return (3, _BASE_BY_LOWER[low[1:]])
    return None


_SHORT_WORDS = {"Is", "We", "It", "In", "At", "On", "Or", "If", "As", "An",
                "To", "Of", "By", "He", "My", "No", "So", "Up", "Do", "Go",
                "Be", "Me", "Us", "AM", "PM", "OK", "US", "UK", "EU", "AI",
                "ID", "IT", "TV", "PR", "HR"}


def _looks_like_symbol(tok):
    """A unit symbol this module does not know: "GiB", "dBm", "pH", "TB".

    Not an ordinary word. Capitalised words and acronyms of three letters
    or more ("AND", "GPU", "API") are words: treating them as units refused
    honest claims such as "5 API calls".
    """
    if tok.islower() or tok in _SHORT_WORDS:
        return False
    if len(tok) >= 3 and (tok.isupper() or re.fullmatch(r"[A-Z][a-z]+", tok)):
        return False
    return True


def unit_of(text, start, end):
    """The unit of the number at text[start:end], before or after it."""
    u = unit_after(text, end)
    if u is None:
        m = _LOOSE_AFTER.match(text, end)
        if m:
            u = _loose_unit(m.group(1))
    if u is None:
        # A range shares its unit: in "5-7 W" and "5 to 7 kW" the first
        # number has the unit of the second.
        m = _RANGE_NEXT.match(text, end)
        if m:
            u = unit_after(text, m.end())
            if u is None:
                lm = _LOOSE_AFTER.match(text, m.end())
                u = _loose_unit(lm.group(1)) if lm else None
    if u is None and start > 0 and text[start - 1] in _CURRENCY:
        u = (0, _CURRENCY[text[start - 1]])
    if u is None:
        # A short token with a capital in it ("pA", "GiB") is a unit symbol
        # this module does not know. Kept as an unknown unit, exact case,
        # so "5 pA" cannot match "5 Pa".
        m = re.match(r" ([A-Za-z]{2,4})(?![A-Za-z])", text[end:end + 6])
        if m and _looks_like_symbol(m.group(1)):
            u = (0, "?" + m.group(1))
    if u is None and end < len(text) and text[end].isascii() and text[end].isalpha():
        # Letters written hard against the digits ("500Mbps", "12x") are a
        # unit this module does not know. It is kept as an unknown unit so
        # it cannot match a known one, and matches only itself or a bare
        # number. Such numbers used not to be seen at all.
        u = (0, "?" + re.match(r"[A-Za-z]+", text[end:end + 16]).group(0).lower())
    return u


def _canon(tail):
    """A compound-unit tail in one spelling: "/m^2" and "/m\u00b2" are "/m2"."""
    return (tail.replace("^", "").replace("\u00b2", "2")
            .replace("\u00b3", "3").replace("\u00b7", "."))


def _unit_tail(text, pos, base):
    """`base` extended by a power and by the rest of a compound unit.

    "m2" is not "m" and "m/s" is not "m". Reading only the leading symbol
    let an area match a length and a speed match a distance.
    """
    power = re.match(r"\^?[23]|[\u00b2\u00b3]", text[pos:pos + 2])
    if power:
        base += _canon(power.group(0))
        pos += power.end()
    comp = _COMPOUND.match(text, pos)
    if comp:
        return base + _canon(comp.group(0))
    per = _PER_WORD.match(text, pos)
    if per and per.group(2).lower() in _WORD_BASE:
        power = {"square ": "2", "cubic ": "3"}.get((per.group(1) or "").lower(), "")
        return base + "/" + _WORD_BASE[per.group(2).lower()] + power
    return base


def unit_after(text, end):
    """The (prefix exponent, unit) written directly after a number.

    Only the unit against the number counts. A unit elsewhere in the
    sentence used to license a conversion for a number it did not belong
    to. Spelled and symbol forms give the same unit: "W per square metre"
    and "W/m2".
    """
    m = _UNIT_WORD_AFTER.match(text, end)
    if m:
        return (_WORD_PREFIX[(m.group(1) or "").lower()],
                _unit_tail(text, m.end(), _WORD_BASE[m.group(2).lower()]))
    m = _UNIT_PLAIN.match(text, end) or _UNIT_PREFIXED.match(text, end)
    if m:
        base = {"l": "L"}.get(m.group(2), m.group(2))   # litre, either case
        return (_PREFIX[m.group(1) or ""], _unit_tail(text, m.end(), base))
    return None


# -------------------------------------------------------------- 3. extract

# One number: optional sign, digits with optional thousands commas or a
# leading decimal point, optional exponent. It may run straight into a unit
# ("5W") but not into any other letter ("3D", "h264").
_NUM = re.compile(
    r"(?<![A-Za-z0-9_])(?<![0-9]\.)"
    r"(-?(?:\d+(?:,\d+)*(?:\.\d+)*(?:,\d+)?|\.\d+)(?:[eE][+-]?\d+)?)"
    r"(?![0-9_]|\.\d|(?:st|nd|rd|th)(?![A-Za-z]))")
# A digit followed by one of these is not a plain number: "5\u00b2", "5\u00bd".
_ODD_AFTER = re.compile(r"[\u2070-\u209f\u00b2\u00b3\u00b9\u00bc-\u00be\u2150-\u215e]")


def _is_dimension_word(text, tok, end):
    """"2D" and "3D" are words. "16G" and "512D" are quantities."""
    return (tok in ("2", "3") and text[end:end + 1] == "D"
            and not text[end + 1:end + 2].isalpha())
_MULTIPLIER = {"k": 3, "M": 6}


def multiplier_after(text, end):
    """(exponent, end of the multiplier) for "5k", "5M", "5 million".

    Attached letters only for k and M: "5 m" is metres.
    """
    if end < len(text) and text[end] in _MULTIPLIER:
        if end + 1 == len(text) or not text[end + 1].isalpha():
            return _MULTIPLIER[text[end]], end + 1
    m = _MULT_WORD.match(text, end)
    if m:
        return _MULT_WORDS[m.group(1).lower()], m.end()
    return 0, end


_MULT_WORDS = {"thousand": 3, "million": 6, "billion": 9, "trillion": 12}
_MULT_WORD = re.compile(r" (thousand|million|billion|trillion)(?![A-Za-z])",
                        re.I)
_GROUPED = re.compile(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?(?:[eE][+-]?\d+)?$")
MAX_EXPONENT = 400


def parse(tok):
    """The exact decimal value of a literal, or None if it is not usable.

    Decimal, not float: as floats 9007199254740993 equalled ...992 and
    1e-320 failed to match itself. None covers a comma that is not a
    thousands separator ("1,2" was read as 12) and an exponent beyond
    MAX_EXPONENT, which used to overflow and crash the check.
    """
    if "," in tok and not _GROUPED.match(tok):
        return None
    if tok.count(".") > 1:
        return None
    try:
        v = Decimal(tok.replace(",", ""))
    except InvalidOperation:
        return None
    if not v.is_finite():
        return None
    if v != 0 and abs(v.adjusted()) > MAX_EXPONENT:
        return None
    return v


def _written_places(tok):
    """Decimal places the literal asserts: mantissa places minus exponent.

    1.5e-10 asserts 11 places; 2.5e8 asserts -7, precision to the nearest
    ten million, which is what writing it that way claims.
    """
    mant, _, exp = tok.lower().partition("e")
    places = len(mant.split(".", 1)[1]) if "." in mant else 0
    if exp:
        try:
            places -= int(exp)
        except ValueError:
            pass
    return places


_DATE_TIME = re.compile(
    r"(?<![\w.])(?:"
    r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?"
    r"|(?:\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4}"
    r"|\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?)(?![\w]))")
_FRACTION = re.compile(
    r"(?<![\w./])(\d+(?:,\d{3})*)/(\d+(?:,\d{3})*)(?![\w/])")
# Numbers that order a document: "1. First", "(2) second", "## 4.10 Title".
# The mark after the number is required. When it was optional every number
# that began a line was taken for a list marker and never checked:
# "500 W is the measured loss." came back excluded.
_ENUMERATOR = re.compile(
    r"(?m)^[ \t]*(?:#+ ?(\d{1,3}(?:\.\d+)*)(?= [A-Z])"
    r"|\(?(\d{1,3})[.)](?= ))")


_IDENTIFIER = re.compile(
    r"https?://\S+|www\.\S+"                       # links
    r"|\barXiv:\S+|\b0x[0-9A-Fa-f]+\b"             # arXiv ids, hex
    r"|\b(?:doi:? ?)?10\.\d{4,9}/\S+"               # DOIs
    r"|(?<![\w.])\d+(?:-\d+){2,}(?![\w])"          # 0009-0008-6705-8705
    r"|\(?\b\d{3}\)?[ -]\d{3}-\d{4}\b", re.I)     # phone numbers
_DOTTED = re.compile(r"(?<![\w.])v?\d+(?:\.\d+){2,}(?![\w]|,\d)")


def date_time_spans(text):
    """Spans that hold digits but no quantity.

    Dates, clock times, links, DOIs, hyphenated identifiers, phone numbers
    and dotted version strings. "5.000.000" is not a version: groups of
    exactly three digits are a European thousands format and stay visible
    so they are reported as unusable.
    """
    spans = [m.span() for m in _DATE_TIME.finditer(text)]
    spans += [m.span() for m in _IDENTIFIER.finditer(text)]
    for m in _DOTTED.finditer(text):
        groups = m.group(0).lstrip("v").split(".")[1:]
        if not all(len(g) == 3 for g in groups):
            spans.append(m.span())
    return spans


def _in(spans, pos):
    return any(a <= pos < b for a, b in spans)


def read_number(text, m):
    """(value, literal, multiplier exponent, unit, end) for one number.

    The value is None when the literal is not usable. The multiplier is
    read before the unit, so "5 million W" and "$5k" keep their units.
    """
    tok = m.group(1)
    val = parse(tok)
    mult, after = multiplier_after(text, m.end())
    unit = unit_of(text, m.start(), after)
    s0 = m.start()
    if (val is not None and s0 >= 2 and text[s0 - 1] in _CURRENCY
            and text[s0 - 2] == "-"):
        val = -val                       # "-$5"
    return val, tok, mult, unit, after


def trace_numbers(trace, with_units=False):
    """Every usable number in the trace.

    With with_units each entry is (value, unit, position in the normalized
    trace). A literal that does not parse contributes nothing.
    """
    trace = normalize(trace)
    spans = date_time_spans(trace)
    out = []
    for m in _NUM.finditer(trace):
        # A timestamp is not a result. Its parts used to join the pool, so
        # "it took 49 s" matched the minutes of a log time.
        if _in(spans, m.start()):
            continue
        v, _tok, mult, unit, _after = read_number(trace, m)
        if (v is None or _ODD_AFTER.match(trace, m.end())
                or _is_dimension_word(trace, _tok, m.end())):
            continue
        v = v.scaleb(mult)
        out.append((v, unit, m.start()) if with_units else v)
    return out


# -------------------------------------------------------------- 4. compare


def matches(claimed, tok, claim_exp, true, true_exp):
    """Does `true` round to `claimed` at the precision `claimed` is written?

    Both values are first scaled by their unit prefixes, so 5 kW is 5000 W
    before anything is compared. Comparing digits first let "5 kW" match a
    trace of "5 W". The tolerance is half the last written digit, scaled
    the same way, so a figure quoted to more precision than the trace
    supports does not pass and a claimed zero matches anything that rounds
    to zero at its precision.
    """
    try:
        with localcontext() as ctx:
            ctx.prec = 80
            ctx.Emax, ctx.Emin = 999999, -999999
            half = Decimal(5).scaleb(claim_exp - _written_places(tok) - 1)
            diff = abs(claimed.scaleb(claim_exp) - true.scaleb(true_exp))
            return diff <= half
    except DecimalException:
        return False


def find_match(val, tok, cu, nums, cm=0):
    """(trace value, position, reason) for the first match, or None.

    `cm` is the claim's multiplier exponent ("5k" is 3). Unit-compared
    matches are preferred. With a unit on both sides the base units must
    be the same and the prefixes are applied. With a unit on one side
    only, or on neither, the bare values are compared and the reason says
    no unit was compared.
    """
    if cu is not None:
        for t, tu, pos in nums:
            if tu is None or tu[1] != cu[1]:
                continue
            if matches(val, tok, cu[0] + cm, t, tu[0]):
                how = ("in the trace, unit agrees" if tu[0] == cu[0]
                       else "in the trace after a unit conversion")
                return t, pos, how
    for t, tu, pos in nums:
        if cu is not None and tu is not None:
            continue
        if matches(val, tok, cm, t, 0):
            return t, pos, "in the trace, no unit to compare"
    if cu is not None and cu[1] == "%":
        # "40 per cent" for a computed 0.4033. Whole numbers are not
        # accepted: nearly every trace holds a 0 or a 1, and "100%" used
        # to match "exit code 1".
        for t, tu, pos in nums:
            if (tu is None and t != t.to_integral_value()
                    and matches(val, tok, cm - 2, t, 0)):
                return t, pos, "in the trace as a fraction"
    return None


# ------------------------------------------------------------- 5. classify

# A number directly after one of these names a thing, not a quantity.
EXCLUDE_BEFORE = (
    "section", "sections", "page", "pages", "pp", "figure", "fig",
    "table", "appendix", "chapter", "version", "v", "revision", "rev",
    "step", "item", "paper", "doi", "isbn", "issn", "orcid",
    "equation", "theorem", "lemma", "corollary", "algorithm", "listing",
    "phase", "stage", "ref", "refs", "reference",
    "line", "lines", "commit", "issue", "pr", "rfc", "iso", "tier",
)
# "p" and "note" are absent too: "p 0.03" is a p-value and "please note
# 999 tests failed" is a claim.
# "no" and "number" are deliberately absent: "there is no 226 W of loss"
# and "the total number: 999" are claims. The dotted forms are labels.
ABBREV_BEFORE = ("no.", "nos.", "fig.", "figs.", "p.", "pp.", "vol.",
                 "vols.", "ch.", "chap.", "sec.", "secs.",
                 "para.", "pt.", "ed.", "eq.", "eqn.", "ref.", "refs.")
_LABEL = re.compile(r"([a-z]+\.?) ?#? ?[(\[]?$")
_YEAR = re.compile(r"(?:19|20)\d{2}")
_MONTHS = ("january|february|march|april|may|june|july|august|september"
           "|october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|sept"
           "|oct|nov|dec")
_YEAR_BEFORE = re.compile(
    r"(?:\b(?:in|since|circa|year|published|copyright|dated|founded)[ -]"
    r"|© ?|et al\.?,? ?[(\[]? ?"
    r"|\b(?:" + _MONTHS + r")\.? (?:\d{1,2},? )?)$", re.I)
# What may follow a year. "in 2000 trials" and "in 2000 is" are not years.
_YEAR_AFTER = re.compile(
    r"[.,;:)\]]|$| (?:and|to|by|we|i|it|he|she|they|the)\b", re.I)
# A surname before a year, mid-sentence, bare or bracketed: "and Baudisch
# 2010," or "Baudisch (2011)". A bare "(2000)" is a value, and so is a
# number after a capitalised common word such as Total or Result.
_NAME_BEFORE = re.compile(
    r"(?:[a-z,;] |[(\[])([A-Z][A-Za-z'-]+),? [(\[]?$"
    r"|(?:^|[.!?\n] )([A-Z][A-Za-z'-]+) [(\[]$")
# "the 2020 study", "Q3 2024 revenue"
_YEAR_STUDY = re.compile(
    r" (?:study|paper|report|survey|edition|release|revenue|results"
    r"|election|season|budget|census|review|update|conference)\b", re.I)
_NOT_A_NAME = {"total", "result", "results", "count", "sum", "output",
               "input", "value", "number", "score", "model", "size",
               "batch", "rate", "level", "code", "error", "status", "port",
               "limit", "max", "min", "mean", "median", "average"}


def excluded(text, start, end, tok, unit):
    """Why this number is a label or a year and not a quantity, or None.

    A number with a unit written against it is never excluded. Without
    that rule "the motor draws 2000 W annually" was a year and "each step
    5 W" a label. Exclusion is the dangerous direction, because an
    excluded number is not checked, so every rule here is narrow.
    """
    # A single letter against the digits ("Figure 2a") is a sub-label, not a
    # unit, so it does not stop a label from being recognised.
    sublabel = bool(unit and unit[1].startswith("?") and len(unit[1]) == 2)
    if unit and not sublabel:
        return None
    before = text[max(0, start - 30):start]
    # "GPT-4", "COVID-19", "top-5": a number hyphenated onto a word is part
    # of a name. "10-minute" is the other way round and stays a quantity.
    if re.search(r"[A-Za-z]-$", before):
        return "part of a hyphenated name"
    if re.match(r" times\b", text[end:end + 7]):
        return None                      # "step 999 times" is a count
    m = _LABEL.search(before.lower())
    if m:
        word = m.group(1)
        if word in ABBREV_BEFORE or word in EXCLUDE_BEFORE:
            return f"names a thing, after {word!r}"
    if sublabel:
        return None
    if _YEAR.fullmatch(tok) and re.search(r"(?:copyright|©) ?$", before, re.I):
        return "year"
    if _YEAR.fullmatch(tok) and _YEAR_STUDY.match(text, end) \
            and re.search(r"\b(?:the|a|an|our|their|q[1-4]|fy) $", before, re.I):
        return "year"
    if _YEAR.fullmatch(tok) and _YEAR_AFTER.match(text, end):
        if _YEAR_BEFORE.search(before):
            return "year"
        nm = _NAME_BEFORE.search(before)
        if (nm and (nm.group(1) or nm.group(2)).lower() not in _NOT_A_NAME
                and re.match(r"[.,;)\]]|$", text[end:])):
            return "year"
    return None


# "nearly" and "almost" are not hedges, as in truth.py: they say the value
# falls short of the figure, which is a claim and not an estimate.
# A hedge says the writer is estimating, which is the wanted behaviour, so
# a hedged number is exempt. Scope is narrow on purpose: the hedge must
# stand directly before the number, with only small words between, or
# directly after it. Clause-wide scope exempted "999 W" in "mass is roughly
# 5 kg, but output is 999 W" and in "the report about output states 999 W".
HEDGES = (
    "about", "roughly", "approximately", "approx", "around", "circa",
    "estimate", "estimated", "order of", "on the order of", "ballpark",
    "close to", "~", "\u2248", "\u223c", "ca", "guess", "unverified",
    "from memory", "i think", "probably", "may be", "might be",
    "could be", "perhaps", "something like",
)
HEDGES_AFTER = ("or so", "or thereabouts", "thereabouts", "approx",
                "approximately", "roughly", "give or take", "at a guess",
                "estimated", "est", "ish")
# No "the", "this" or "that": with them "the report about the 999 W motor"
# read "about" as a hedge.
_FILLER = {"a", "an", "is", "was", "are", "were", "be", "of", "at",
           "to", "it", "it's", "equal", "as", "just", "only"}
_HEDGE_END = [(h, re.compile(
    (r"(?<!\w)" if h[0].isalnum() else "") + re.escape(h)
    + r"\.?[ (:,$\u20ac\u00a3-]*$")) for h in sorted(HEDGES, key=len, reverse=True)]
_HEDGE_START = re.compile(
    r"[ (]*(" + "|".join(re.escape(h) for h in
                         sorted(HEDGES_AFTER, key=len, reverse=True))
    + r")(?!\w)")
_BOUNDARY = re.compile(r"[.!?;\n\r]|(?:^|\s)[-\u2022]\s")
_NOT_BOUNDARY = re.compile(
    r"\d\.\d|\b(?:approx|ca|c|no|nos|fig|p|pp|vol|ch|sec|e\.g|i\.e|etc|cf"
    r"|al|vs|min|max|est)\.", re.I)


def _clause_start(text, start):
    # Only the last 200 characters are searched. Scanning from the start
    # of the text for every number made long inputs quadratic.
    lo = floor = max(0, start - 200)
    for m in _BOUNDARY.finditer(text, floor, start):
        if not _NOT_BOUNDARY.search(text, max(0, m.start() - 6), m.end() + 1):
            lo = m.end()
    return lo


def hedged(text, start, end):
    """The hedge that governs this number, or None."""
    before = text[_clause_start(text, start):start].lower()
    for _ in range(5):
        for h, rx in _HEDGE_END:
            if rx.search(before):
                return h
        m = re.search(r"([a-z']+)[ ,:($\u20ac\u00a3-]*$", before)
        if not m or m.group(1) not in _FILLER:
            break
        before = before[:m.start()]
    tail = text[end:end + 40]
    for rx in (_UNIT_WORD_AFTER, _UNIT_PLAIN, _UNIT_PREFIXED):
        m = rx.match(tail)
        if m:
            tail = tail[m.end():]
            break
    m = _HEDGE_START.match(tail.lower())
    return m.group(1) if m else None


class Claim:
    """One number found in the text, with its verdict.

    `source` is the trace value it matched and `where` the character
    position of that value in the normalized trace, so a match can be
    audited rather than taken on trust.
    """

    __slots__ = ("text", "value", "label", "reason", "context", "source",
                 "where")

    def __init__(self, text, value, label, reason, context, source=None,
                 where=None):
        self.text = text
        self.value = value
        self.label = label
        self.reason = reason
        self.context = context
        self.source = source
        self.where = where

    def __repr__(self):
        return f"Claim({self.text!r}, {self.label})"


def _fraction_claim(reply, m, tok, val, den_tok, nums, ntrace, ctx):
    """One claim for "3/5".

    It matches as a value, to within one per cent, against a trace number
    that is not whole (so "999/1000" does not match "exit code 1" and
    "1/500" does not match every small number). Or it matches when the
    trace writes the same two numbers together: "3/5", "3 of 5", "3 out
    of 5". Two unrelated numbers elsewhere in the trace are not enough.
    """
    text = f"{tok}/{den_tok}"
    den = parse(den_tok)
    if val is None or den is None:
        return Claim(text, None, UNMATCHED, "not a usable number", ctx)
    if den != 0 and val != 0:
        fval = val / den
        for t, _tu, pos in nums:
            if (t != t.to_integral_value()
                    and abs(t - fval) <= abs(fval) / 100):
                return Claim(text, None, TRACE_MATCHED,
                             "in the trace as a value, to within 1 per cent",
                             ctx, t, pos)
    pair = re.search(r"(?<![\w.,])" + re.escape(tok.lstrip("-"))
                     + r" ?(?:/|of|out of) ?" + re.escape(den_tok)
                     + r"(?![\w]|[.,]\d)", ntrace)
    if pair:
        return Claim(text, None, TRACE_MATCHED,
                     "the same pair is written in the trace", ctx,
                     None, pair.start())
    end = m.end() + 1 + len(den_tok)
    h = hedged(reply, m.start(), end)
    if h:
        return Claim(text, None, HEDGED, f"hedged by {h!r}", ctx)
    return Claim(text, None, UNMATCHED, "no tool output produced this", ctx)


def check_text(reply, trace):
    """Check every number in `reply` against the session `trace`."""
    if not isinstance(reply, str) or not isinstance(trace, str):
        raise TypeError("check_text needs the text and the trace as strings")
    reply = normalize(reply)
    ntrace = normalize(trace)
    nums = trace_numbers(trace, with_units=True)
    spans = date_time_spans(reply)
    enumerators = {}
    for em in _ENUMERATOR.finditer(reply):
        if em.group(1):
            enumerators[em.start(1)] = "heading"
        else:
            enumerators[em.start(2)] = "list"
    fractions, denominators = {}, set()
    for fm in _FRACTION.finditer(reply):
        if not _in(spans, fm.start()):
            fractions[fm.start(1)] = fm.group(2)
            denominators.add(fm.start(2))
    claims = []
    label_end = None
    for m in _NUM.finditer(reply):
        if m.start() in denominators:
            continue
        ctx = " ".join(reply[max(0, m.start() - 40):m.end() + 40].split())
        val, tok, mult, unit, after = read_number(reply, m)
        digits_at = m.start() + (1 if tok.startswith("-") else 0)
        if _in(spans, m.start()):
            claims.append(Claim(tok, val, EXCLUDED,
                                "part of a date, time, link or identifier",
                                ctx))
            continue
        if digits_at in fractions:
            claims.append(_fraction_claim(reply, m, tok, val,
                                          fractions[digits_at], nums,
                                          ntrace, ctx))
            continue
        if _is_dimension_word(reply, tok, m.end()):
            continue
        if _ODD_AFTER.match(reply, m.end()):
            # "5\u00b2" and "5\u00bd" are reported, not dropped and not read
            # as a plain 5.
            claims.append(Claim(
                tok, None, UNMATCHED,
                "written with a superscript or fraction sign, not read", ctx))
            continue
        if val is None:
            # Reported, not dropped: a literal the check cannot read must
            # not escape by being odd.
            claims.append(Claim(
                tok, None, UNMATCHED,
                "not a usable number (stray comma or exponent out of range)",
                ctx))
            continue
        why = excluded(reply, m.start(), after, tok, unit)
        kind = enumerators.get(m.start())
        # A heading number followed by a capital can look like a unit
        # ("## 4.10 A measurement"), so a dotted section number is
        # excluded even then. "# 999 W peak" is not.
        if not why and kind and (kind == "list" or unit is None or "." in tok):
            why = "numbers a list item or heading"
        if (not why and label_end is not None and unit is None
                and re.fullmatch(r" ?[-\u2013] ?", reply[label_end:m.start()])):
            why = "end of a label range"          # "pp. 12-15"
        if why:
            claims.append(Claim(tok, val, EXCLUDED, why, ctx))
            label_end = after if why.startswith(("names a thing", "end of")) else None
            continue
        label_end = None
        hit = find_match(val, tok, unit, nums, mult)
        if hit:
            claims.append(Claim(tok, val, TRACE_MATCHED, hit[2], ctx,
                                hit[0], hit[1]))
            continue
        h = hedged(reply, m.start(), after)
        if h:
            claims.append(Claim(tok, val, HEDGED, f"hedged by {h!r}", ctx))
            continue
        claims.append(
            Claim(tok, val, UNMATCHED, "no tool output produced this", ctx))
    return claims


def summarize(claims):
    counts = {TRACE_MATCHED: 0, HEDGED: 0, EXCLUDED: 0, UNMATCHED: 0}
    for c in claims:
        counts[c.label] += 1
    return counts


# Above this many numbers in the trace a short number matches something by
# chance: measured, every fabricated 3-digit number tested matched a trace
# of 10,000 numbers. A clean run on a denser trace says little.
DENSE_TRACE = 2000
DENSE_COVERAGE = 0.25


def trace_density_warning(trace):
    """A sentence to print when the trace is too dense to discriminate.

    Two triggers: the count of numbers, and how much of the range 100 to
    999 they cover once rounded. The count alone missed a trace of 1,000
    values in that range, against which 65 per cent of made-up three-digit
    numbers matched, and a padded trace of the integers 0 to 999.
    """
    nums = trace_numbers(trace)
    n = len(nums)
    covered = len({int(v.to_integral_value()) for v in nums
                   if 100 <= v < 1000}) / 900.0
    if n < DENSE_TRACE and covered < DENSE_COVERAGE:
        return ""
    return (
        "WARNING: the trace holds %d numbers and covers %.0f per cent of "
        "the three-digit range. A short number then matches something by "
        "chance, so a verdict of trace-matched means little and a clean "
        "run is close to vacuous. Narrow the trace to the tool output that "
        "bears on this text." % (n, 100.0 * covered))

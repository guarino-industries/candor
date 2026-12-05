"""Reading a reference manager's export (Zotero, Mendeley, JabRef, EndNote) into ledger entries.

Three formats are read: BibTeX/BibLaTeX (.bib), RIS (.ris) and CSL-JSON (.json). Each record becomes an entry
with its identifiers and metadata, marked as imported (meta_source "import (<format>)"), and never as read: a
PDF attached in the library shows the file was saved, not that it was read. The import itself never guesses a
field: what the export does not hold is left out.

MIT License. Part of Candor.
"""
import json
import re
from pathlib import Path

# ------------------------------------------------------------------ LaTeX in BibTeX values
_ACCENTS = {"'": "\u0301", "`": "\u0300", "^": "\u0302", '"': "\u0308", "~": "\u0303", "=": "\u0304", ".": "\u0307",
            "u": "\u0306", "v": "\u030c", "H": "\u030b", "c": "\u0327", "k": "\u0328", "r": "\u030a", "d": "\u0323",
            "b": "\u0331"}
_SYMBOLS = {"ss": "\u00df", "ae": "\u00e6", "AE": "\u00c6", "oe": "\u0153", "OE": "\u0152", "o": "\u00f8",
            "O": "\u00d8", "aa": "\u00e5", "AA": "\u00c5", "l": "\u0142", "L": "\u0141", "i": "\u0131", "j": "\u0237",
            "dh": "\u00f0", "DH": "\u00d0", "th": "\u00fe", "TH": "\u00de", "&": "&", "%": "%", "$": "$", "#": "#",
            "_": "_", "{": "{", "}": "}", "textendash": "\u2013", "textemdash": "\u2014", "textquoteright": "\u2019",
            "textquoteleft": "\u2018", "textquotedblleft": "\u201c", "textquotedblright": "\u201d"}


def delatex(s):
    """A BibTeX value as plain text: accents and symbols to Unicode, case-protecting braces dropped,
    -- and --- to dashes, ~ to a space. Markup it does not know is kept as written."""
    import unicodedata
    t = s

    def acc(m):
        base = m.group(2)
        if base in ("\\i", "i") and m.group(1) in _ACCENTS:
            base = "i"
        return unicodedata.normalize("NFC", base + _ACCENTS[m.group(1)])
    for _ in range(2):
        t = re.sub(r"\{\\([`'^\"~=.])\s*\{?\\?([A-Za-z])\}?\}", acc, t)
        t = re.sub(r"\\([`'^\"~=.])\s*\{?\\?([A-Za-z])\}?", acc, t)
        t = re.sub(r"\{\\([uvHckrdb])\s*\{?\\?([A-Za-z])\}?\}", acc, t)
        t = re.sub(r"\\([uvHckrdb])\s*\{\\?([A-Za-z])\}", acc, t)
        t = re.sub(r"\\([uvHckrdb])\s+([A-Za-z])", acc, t)
    t = re.sub(r"\{?\\(ss|ae|AE|oe|OE|aa|AA|dh|DH|th|TH|textendash|textemdash|textquoteright|textquoteleft|"
               r"textquotedblleft|textquotedblright)(?![A-Za-z])\s*\}?", lambda m: _SYMBOLS[m.group(1)], t)
    t = re.sub(r"\{\\([oOlLij])\}|\\([oOlLij])(?![A-Za-z])\s?", lambda m: _SYMBOLS[m.group(1) or m.group(2)], t)
    t = re.sub(r"\\([&%$#_{}])", lambda m: _SYMBOLS[m.group(1)], t)
    t = re.sub(r"\\(?:emph|textit|textbf|textsc|textrm|textsf|texttt|mathrm|url|nolinkurl)\s*\{", "{", t)
    t = t.replace("---", "\u2014").replace("--", "\u2013").replace("~", " ")
    t = t.replace("``", "\u201c").replace("''", "\u201d")
    out, depth = [], 0
    for i, ch in enumerate(t):
        if ch == "{" and (i == 0 or t[i - 1] != "\\"):
            depth += 1
            continue
        if ch == "}" and (i == 0 or t[i - 1] != "\\"):
            depth -= 1
            continue
        out.append(ch)
    return " ".join("".join(out).split())


# ------------------------------------------------------------------ BibTeX
class ImportError_(ValueError):
    pass


def _bib_value(text, i, strings):
    """Read one field value at text[i:]: {...}, "...", a number or a @string name, joined by #."""
    parts = []
    while True:
        while i < len(text) and text[i].isspace():
            i += 1
        if i >= len(text):
            raise ImportError_("a field value runs to the end of the file")
        c = text[i]
        if c == "{":
            depth, j = 0, i
            while j < len(text):
                if text[j] == "\\":
                    j += 2
                    continue
                if text[j] == "{":
                    depth += 1
                elif text[j] == "}":
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            if j >= len(text):
                raise ImportError_("unbalanced braces in a field value")
            parts.append(text[i + 1:j])
            i = j + 1
        elif c == '"':
            depth, j = 0, i + 1
            while j < len(text):
                if text[j] == "\\":
                    j += 2
                    continue
                if text[j] == "{":
                    depth += 1
                elif text[j] == "}":
                    depth -= 1
                elif text[j] == '"' and depth == 0:
                    break
                j += 1
            if j >= len(text):
                raise ImportError_("an unclosed quoted field value")
            parts.append(text[i + 1:j])
            i = j + 1
        else:
            m = re.match(r"[A-Za-z0-9_.:+\-/]+", text[i:])
            if not m:
                raise ImportError_(f"cannot read a field value near {text[i:i + 30]!r}")
            w = m.group(0)
            parts.append(w if w.isdigit() else strings.get(w.lower(), ""))
            i += len(w)
        while i < len(text) and text[i].isspace():
            i += 1
        if i < len(text) and text[i] == "#":
            i += 1
            continue
        return "".join(parts), i


_MONTHS = {m: f"{n}" for n, m in enumerate(("jan feb mar apr may jun jul aug sep oct nov dec").split(), 1)}


def parse_bibtex(text):
    """The records of a .bib file as (key, type, {field: raw value}) in file order. @string macros are
    expanded, @comment and @preamble skipped. Raises ImportError_ on a file that cannot be read."""
    strings = dict(_MONTHS)
    recs, i = [], 0
    while True:
        m = re.compile(r"@\s*([A-Za-z]+)\s*([{(])").search(text, i)
        if not m:
            break
        kind, opener = m.group(1).lower(), m.group(2)
        closer = "}" if opener == "{" else ")"
        i = m.end()
        if kind in ("comment",):
            depth = 1
            while i < len(text) and depth:
                depth += {opener: 1, closer: -1}.get(text[i], 0)
                i += 1
            continue
        if kind == "preamble":
            _, i = _bib_value(text, i, strings)
            i = text.index(closer, i) + 1
            continue
        if kind == "string":
            n = re.match(r"\s*([A-Za-z][A-Za-z0-9_:\-]*)\s*=", text[i:])
            if not n:
                raise ImportError_("a @string without a name")
            v, i = _bib_value(text, i + n.end(), strings)
            strings[n.group(1).lower()] = v
            i = text.index(closer, i) + 1
            continue
        k = re.match(r"\s*([^,\s{}()=\"#%]*)\s*,", text[i:])
        if not k:
            raise ImportError_(f"@{kind} near line {text.count(chr(10), 0, m.start()) + 1} has no key")
        key, i = k.group(1), i + k.end()
        fields = {}
        while True:
            while i < len(text) and (text[i].isspace() or text[i] == ","):
                i += 1
            if i >= len(text):
                raise ImportError_(f"@{kind}{{{key}, ... is not closed")
            if text[i] == closer:
                i += 1
                break
            f = re.match(r"([A-Za-z][A-Za-z0-9_:\-+]*)\s*=", text[i:])
            if not f:
                raise ImportError_(f"{key}: cannot read a field near {text[i:i + 30]!r}")
            v, i = _bib_value(text, i + f.end(), strings)
            fields[f.group(1).lower()] = v
        recs.append((key, kind, fields))
    return recs


def split_bib_names(s):
    """A BibTeX name list ('A and B and {C and D}') as single names."""
    out, depth, cur, i = [], 0, "", 0
    while i < len(s):
        c = s[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
        if depth == 0 and re.match(r"\s+and\s+", s[i:], re.I) and (i == 0 or s[i].isspace()):
            m = re.match(r"\s+and\s+", s[i:], re.I)
            out.append(cur)
            cur, i = "", i + m.end()
            continue
        cur += c
        i += 1
    out.append(cur)
    return [x.strip() for x in out if x.strip() and x.strip().lower() != "others"]


def bib_name(raw):
    """One BibTeX name as {'family','given'}: 'von Last, Jr, First', 'Last, First', 'First von Last' or
    '{Organisation}'."""
    raw = raw.strip()
    if raw.startswith("{") and raw.endswith("}") and _balanced(raw[1:-1]):
        return {"family": delatex(raw[1:-1]), "given": ""}
    parts = _split_top(raw, ",")
    if len(parts) >= 2:
        fam = parts[0]
        giv = parts[-1]
        jr = parts[1] if len(parts) == 3 else ""
        return {"family": delatex(fam), "given": delatex(giv) + (", " + delatex(jr) if jr else "")}
    words = _split_top(raw, " ")
    if len(words) == 1:
        return {"family": delatex(words[0]), "given": ""}
    # First von Last: the family begins at the first lower-case word that is not the last word
    start = len(words) - 1
    for n, w in enumerate(words[:-1]):
        if n and w[:1].islower():
            start = n
            break
    return {"family": delatex(" ".join(words[start:])), "given": delatex(" ".join(words[:start]))}


def _balanced(s):
    d = 0
    for c in s:
        d += 1 if c == "{" else -1 if c == "}" else 0
        if d < 0:
            return False
    return d == 0


def _split_top(s, sep):
    out, depth, cur = [], 0, ""
    for c in s:
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
        if c == sep and depth == 0:
            if cur.strip():
                out.append(cur.strip())
            cur = ""
            continue
        cur += c
    if cur.strip():
        out.append(cur.strip())
    return out


_BIB_TYPES = {"article": "article-journal", "book": "book", "inbook": "chapter", "incollection": "chapter",
              "inproceedings": "paper-conference", "conference": "paper-conference", "proceedings": "book",
              "techreport": "report", "report": "report", "phdthesis": "thesis", "mastersthesis": "thesis",
              "thesis": "thesis", "manual": "report", "misc": "document", "online": "webpage", "electronic": "webpage",
              "www": "webpage", "dataset": "dataset", "software": "software", "unpublished": "manuscript",
              "standard": "standard", "patent": "patent", "booklet": "pamphlet"}


def _year(s):
    m = re.search(r"(?<!\d)(1[5-9]\d\d|20\d\d)(?!\d)", s or "")
    return m.group(1) if m else ""


def _arxiv_of(fields):
    """An arXiv identifier from eprint/archivePrefix, an arXiv journal field, a URL or a DOI 10.48550."""
    ep, pre = fields.get("eprint", ""), (fields.get("archiveprefix") or fields.get("eprinttype") or "").lower()
    if ep and (pre in ("arxiv", "") and re.match(r"^\s*(?:arxiv:)?\s*(\d{4}\.\d{4,5}|[a-z\-]+(?:\.[A-Z]{2})?/\d{7})",
                                                     ep, re.I)):
        return re.sub(r"^\s*arxiv:\s*", "", ep.strip(), flags=re.I)
    for v in (fields.get("journal", ""), fields.get("note", ""), fields.get("url", ""), fields.get("howpublished", "")):
        m = re.search(r"arxiv(?:\.org/(?:abs|pdf)/|:\s*|\s+)(\d{4}\.\d{4,5}(?:v\d+)?|[a-z\-]+(?:\.[A-Z]{2})?/\d{7})",
                      v or "", re.I)
        if m:
            return m.group(1)
    m = re.match(r"10\.48550/arxiv\.(.+)$", (fields.get("doi") or "").strip(), re.I)
    return m.group(1) if m else ""


def bibtex_to_entries(text):
    """A .bib file as candidate ledger entries (dicts ready for Ledger.add, without meta_source)."""
    out = []
    for key, kind, f in parse_bibtex(text):
        d = {k: delatex(v) for k, v in f.items() if k not in ("author", "editor")}
        names = split_bib_names(f.get("author", "")) if f.get("author") else []
        authors = [bib_name(n) for n in names]
        if not authors and f.get("editor") and kind in ("book", "proceedings", "collection"):
            authors = [bib_name(n) for n in split_bib_names(f["editor"])]
        container = d.get("journal") or d.get("journaltitle") or d.get("booktitle") or d.get("series") \
            or (d.get("institution") if kind in ("techreport", "report") else "") or ""
        ids = {}
        if d.get("doi"):
            ids["doi"] = [re.sub(r"^https?://(?:dx\.)?doi\.org/", "", d["doi"].strip(), flags=re.I)]
        ax = _arxiv_of({**d, "doi": d.get("doi", "")})
        if ax:
            ids["arxiv"] = [ax]
        if d.get("isbn"):
            ids["isbn"] = [x for x in re.split(r"[;,]\s*|\s+(?=97[89])", d["isbn"]) if x.strip()]
        if d.get("url") and not ax:
            ids["url"] = [d["url"].split()[0]]
        if kind in ("techreport", "report", "standard") and d.get("number"):
            ids["report"] = [d["number"]]
        meta = {"title": d.get("title", ""), "authors": authors, "year": _year(d.get("year") or d.get("date", "")),
                "container": container, "volume": d.get("volume", ""), "issue": d.get("number", "")
                if kind == "article" else d.get("issue", ""), "pages": d.get("pages", ""),
                "publisher": d.get("publisher") or (d.get("school") or d.get("institution") or ""),
                "type": _BIB_TYPES.get(kind, "document")}
        if names and len(names) != len(re.findall(r"\band\b", f.get("author", ""), re.I)) + 1:
            meta["authors_partial"] = True                   # 'and others'
        out.append({"key": key, "ids": ids, "meta": {k: v for k, v in meta.items() if v not in ("", [], None)},
                    "files": _bib_files(f.get("file", ""))})
    return out


def _bib_files(v):
    """Zotero/JabRef 'file' fields: 'desc:path:mime;...' (Windows drive letters kept)."""
    files = []
    for part in [p for p in re.split(r"(?<!\\);", v or "") if p.strip()]:
        bits = re.split(r"(?<!\\):", part)
        if len(bits) >= 3:
            path = ":".join(bits[1:-1])
        elif len(bits) == 2 and re.fullmatch(r"[A-Za-z]", bits[0]):
            path = part
        else:
            path = bits[1] if len(bits) == 2 else bits[0]
        path = path.replace("\\:", ":").replace("\\;", ";").replace("\\\\", "\\").strip()
        if path:
            files.append(path)
    return files


# ------------------------------------------------------------------ RIS
_RIS_TYPES = {"JOUR": "article-journal", "JFULL": "article-journal", "MGZN": "article-magazine",
              "NEWS": "article-newspaper", "BOOK": "book", "EBOOK": "book", "EDBOOK": "book", "CHAP": "chapter",
              "ECHAP": "chapter", "CONF": "paper-conference", "CPAPER": "paper-conference", "RPRT": "report",
              "GOVDOC": "report", "THES": "thesis", "DATA": "dataset", "COMP": "software", "ELEC": "webpage",
              "WEB": "webpage", "STAND": "standard", "PAT": "patent", "UNPB": "manuscript", "GEN": "document",
              "MANSCPT": "manuscript", "BLOG": "post-weblog"}


def parse_ris(text):
    """The records of a .ris file as lists of (tag, value), in order."""
    recs, cur = [], None
    for raw in text.splitlines():
        line = raw.rstrip("\r")
        m = re.match(r"^([A-Z][A-Z0-9])  -(?: (.*))?$", line)
        if not m:
            if cur is not None and cur and line.strip():
                tag, val = cur[-1]
                cur[-1] = (tag, val + " " + line.strip())     # a wrapped value
            continue
        tag, val = m.group(1), (m.group(2) or "").strip()
        if tag == "TY":
            cur = [(tag, val)]
        elif tag == "ER":
            if cur is not None:
                recs.append(cur)
            cur = None
        elif cur is not None:
            cur.append((tag, val))
    if cur is not None:
        raise ImportError_("the last RIS record has no ER line")
    return recs


def ris_to_entries(text):
    out = []
    for rec in parse_ris(text):
        g = {}
        for tag, val in rec:
            g.setdefault(tag, []).append(val)
        first = lambda *tags: next((g[t][0] for t in tags if g.get(t) and g[t][0]), "")
        ty = first("TY")
        authors = [{"family": a.split(",", 1)[0].strip(), "given": a.split(",", 1)[1].strip() if "," in a else ""}
                   for a in (g.get("AU") or g.get("A1") or []) if a.strip()]
        sp, ep = first("SP"), first("EP")
        ids = {}
        doi = first("DO", "M3") if re.match(r"\s*(?:https?://(?:dx\.)?doi\.org/)?10\.", first("DO", "M3")) else ""
        if doi:
            ids["doi"] = [re.sub(r"^https?://(?:dx\.)?doi\.org/", "", doi.strip(), flags=re.I)]
        for sn in g.get("SN") or []:
            for x in re.split(r"[;,]\s*|\s+", sn):
                if len(re.sub(r"[^0-9Xx]", "", x)) in (10, 13):
                    ids.setdefault("isbn", []).append(x)
        urls = [u for u in (g.get("UR") or []) if u.strip()]
        ax = ""
        for v in urls + (g.get("N1") or []) + [doi]:
            m = re.search(r"arxiv(?:\.org/(?:abs|pdf)/|:\s*|\.)(\d{4}\.\d{4,5}|[a-z\-]+(?:\.[A-Z]{2})?/\d{7})", v or "",
                          re.I)
            if m:
                ax = m.group(1)
                break
        if ax:
            ids["arxiv"] = [ax]
        elif urls:
            ids["url"] = [urls[0].split()[0]]
        if ty in ("RPRT", "GOVDOC", "STAND") and first("IS", "M1"):
            ids["report"] = [first("IS", "M1")]
        meta = {"title": first("TI", "T1", "CT"), "authors": authors, "year": _year(first("PY", "Y1", "DA")),
                "container": first("T2", "JO", "JF", "JA", "BT", "T3"), "volume": first("VL"),
                "issue": first("IS") if ty not in ("RPRT", "GOVDOC", "STAND") else "",
                "pages": f"{sp}-{ep}" if sp and ep else sp, "publisher": first("PB"),
                "type": _RIS_TYPES.get(ty, "document")}
        files = [re.sub(r"^file://", "", v) for v in (g.get("L1") or []) + (g.get("L4") or []) if v.strip()]
        out.append({"key": first("ID"), "ids": ids, "meta": {k: v for k, v in meta.items() if v not in ("", [], None)},
                    "files": files})
    return out


# ------------------------------------------------------------------ CSL-JSON
def csl_to_entries(text):
    data = json.loads(text)
    if isinstance(data, dict):
        data = data.get("items") or [data]
    out = []
    for it in data:
        if not isinstance(it, dict):
            raise ImportError_("a CSL-JSON item is not an object")
        year = ""
        for k in ("issued", "original-date"):
            parts = ((it.get(k) or {}).get("date-parts") or [[None]])[0]
            if parts and parts[0]:
                year = str(parts[0])
                break
            if (it.get(k) or {}).get("raw"):
                year = _year(it[k]["raw"])
                break
        ids = {}
        if it.get("DOI"):
            ids["doi"] = [it["DOI"]]
        if it.get("ISBN"):
            ids["isbn"] = [x for x in re.split(r"[;,]\s*|\s+(?=97[89])", str(it["ISBN"])) if x.strip()]
        ax = ""
        for v in (it.get("URL", ""), it.get("note", ""), it.get("number", "") if it.get("publisher", "").lower()
                  .startswith("arxiv") else "", it.get("DOI", "")):
            m = re.search(r"(?:arxiv(?:\.org/(?:abs|pdf)/|:\s*|\.))?(\d{4}\.\d{4,5}|[a-z\-]+(?:\.[A-Z]{2})?/\d{7})",
                          str(v or ""), re.I) if re.search(r"arxiv", str(v or ""), re.I) else None
            if m:
                ax = m.group(1)
                break
        if ax:
            ids["arxiv"] = [ax]
        elif it.get("URL"):
            ids["url"] = [it["URL"]]
        if it.get("type") in ("report", "standard") and it.get("number"):
            ids["report"] = [str(it["number"])]
        title = it.get("title") or ""
        cont = it.get("container-title") or it.get("collection-title") or ""
        meta = {"title": " ".join(str(title).split()), "authors": [a for a in (it.get("author") or [])],
                "year": year, "container": cont if isinstance(cont, str) else (cont[0] if cont else ""),
                "volume": str(it.get("volume") or ""), "issue": str(it.get("issue") or ""),
                "pages": str(it.get("page") or ""), "publisher": it.get("publisher") or "", "type": it.get("type") or ""}
        out.append({"key": str(it.get("id") or ""), "ids": ids,
                    "meta": {k: v for k, v in meta.items() if v not in ("", [], None)}, "files": []})
    return out


# ------------------------------------------------------------------ format and keys
def read_export(path, fmt="auto"):
    """(format, candidate entries) from a reference manager's export."""
    p = Path(path)
    text = p.read_text(encoding="utf-8-sig")
    if fmt == "auto":
        suf = p.suffix.lower()
        fmt = {".bib": "bibtex", ".bibtex": "bibtex", ".ris": "ris", ".json": "csl-json"}.get(suf)
        if fmt is None:
            s = text.lstrip()
            fmt = "csl-json" if s[:1] in "[{" else "ris" if re.match(r"TY  -", s) else "bibtex" if "@" in s else None
        if fmt is None:
            raise ImportError_(f"{p.name}: cannot tell the format; give --format bibtex, ris or csl-json")
    try:
        conv = {"bibtex": bibtex_to_entries, "ris": ris_to_entries, "csl-json": csl_to_entries}[fmt]
    except KeyError:
        raise ImportError_(f"unknown format {fmt!r}")
    try:
        return fmt, conv(text)
    except ValueError as e:
        raise ImportError_(f"{p.name} is not a readable {fmt} file: {e}")


def make_key(entry, taken):
    """A key for a record that has none: family name + year (+ a, b, ... when taken), ASCII only."""
    import unicodedata
    m = entry.get("meta", {})
    au = m.get("authors") or []
    fam = au[0]["family"] if au and isinstance(au[0], dict) else (str(au[0]) if au else "")
    fam = fam or (m.get("title") or "anon").split()[0]
    fam = unicodedata.normalize("NFKD", fam).encode("ascii", "ignore").decode().lower()
    base = (re.sub(r"[^a-z0-9]", "", fam) or "anon") + (m.get("year") or "nd")
    low = {k.lower() for k in taken}
    if base not in low:
        return base
    for n in range(26 * 27):
        suf = chr(97 + n) if n < 26 else chr(96 + n // 26) + chr(97 + n % 26)
        if base + suf not in low:
            return base + suf
    raise ImportError_("no free key")

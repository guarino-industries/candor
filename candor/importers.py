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
    t = s.replace("\\{", "\x01").replace("\\}", "\x02")      # escaped braces are characters
    t = re.sub(r"\\ ", "\x05", t)                                 # a control space: kept as a space
    t = re.sub(r"\\(?:emph|textit|textbf|textsc|textrm|textsf|texttt|textup|textmd|mathrm|url|nolinkurl)\s*\{", "{", t)
    for _ in range(3):
        t = re.sub(r"\\href\s*\{[^{}]*\}\s*\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", t)
        t = re.sub(r"\\(?:textsuperscript|textsubscript|mbox|text)\s*\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", t)
    t = re.sub(r"\\(LaTeX|TeX|BibTeX)(?![A-Za-z])\s*(?:\{\})?", r"\1", t)
    t = re.sub(r"\\(?:ldots|dots)(?![A-Za-z])\s*(?:\{\})?", "\u2026", t)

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
    t = re.sub(r"\\([&%$#_])", lambda m: _SYMBOLS[m.group(1)], t)
    t = re.sub(r"(\\[A-Za-z]+)\{([^{}]*)\}", lambda m: m.group(1) + "\x03" + m.group(2) + "\x04", t)   # unknown: kept
    t = t.replace("---", "\u2014").replace("--", "\u2013").replace("~", " ")
    t = t.replace("``", "\u201c").replace("''", "\u201d")
    t = re.sub(r"(?<![A-Za-z0-9])`([^`'\n]*)'", "\u2018\\1\u2019", t)
    out, depth = [], 0
    for i, ch in enumerate(t):
        if ch == "{" and (i == 0 or t[i - 1] != "\\"):
            depth += 1
            continue
        if ch == "}" and (i == 0 or t[i - 1] != "\\"):
            depth -= 1
            continue
        out.append(ch)
    text = "".join(out).replace("\x01", "{").replace("\x02", "}").replace("\x03", "{").replace("\x04", "}").replace("\x05", " ")
    return " ".join(text.split())


def raw_value(s):
    """An identifier field (DOI, URL, eprint, ISBN, file) as written: braces and \\url{} removed and \\_ \\% \\# \\&
    \\~ unescaped, but ~ and -- kept, since they are characters of a URL or a DOI."""
    t = re.sub(r"\\(?:url|nolinkurl|path)\s*\{([^{}]*)\}", r"\1", s or "")
    t = re.sub(r"\\([_%#&~$])", r"\1", t)
    t = t.replace("\\textasciitilde{}", "~").replace("\\textasciitilde", "~").replace("{", "").replace("}", "")
    return " ".join(t.split())


def isbns_in(s):
    """ISBNs in a field that may hold several, separated by commas, semicolons or spaces."""
    out = []
    for part in re.split(r"[;,|]", s or ""):
        part = part.strip()
        if not part:
            continue
        if len(re.sub(r"[^0-9Xx]", "", part)) in (10, 13):
            out.append(part)
            continue
        words = part.split()
        if words and all(len(re.sub(r"[^0-9Xx]", "", w)) in (10, 13) for w in words):
            out += words
        else:
            out.append(part)                 # left for the ledger's own ISBN check to refuse
    return out


# ------------------------------------------------------------------ BibTeX
class ImportError_(ValueError):
    pass


def _bib_value(text, i, strings, undefined=None):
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
            if not w.isdigit() and w.lower() not in strings and undefined is not None:
                undefined.append(w)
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
            und = []
            v, i = _bib_value(text, i + f.end(), strings, und)
            if f.group(1).lower() in fields:
                fields.setdefault("\0repeated", []).append(f.group(1).lower())
            fields.setdefault(f.group(1).lower(), v)            # BibTeX uses a field's first value
            if und:
                fields.setdefault("\0undefined", []).extend(f"{f.group(1).lower()} = {w}" for w in und)
        recs.append((key, kind, fields))
    return recs


def split_bib_names(s):
    """A BibTeX name list ('A and B and {C and D}') as single names, without 'others' or 'et al.'."""
    return _split_names(s)[0]


def _split_names(s):
    """(names, partial): partial when the list ends with 'others' or 'et al.'."""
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
    if out and re.search(r"\s+and\s*$", out[-1], re.I):
        out[-1] = re.sub(r"\s+and\s*$", "", out[-1], flags=re.I)
    names, partial = [], False
    for x in (x.strip() for x in out):
        if not x:
            continue
        if re.fullmatch(r"others|et\.?\s*al\.?|\{et al\.?\}", x, re.I):
            partial = True
            continue
        m = re.match(r"^(.*?)[,\s]+et\.?\s*al\.?$", x, re.I)
        if m:
            partial, x = True, m.group(1).strip()
        names.append(x)
    return names, partial


_HOMONYM = re.compile(r"^([^,]*?\S)\s+(0(?!000)\d{3})\s*(,.*)?$", re.S)   # DBLP pads to four digits: 0001, 0002


def drop_homonym(raw):
    """DBLP tells apart people of one name by a number padded to four digits after the name ('Tobias Renn 0002',
    'Renn 0002, Tobias'). It is no part of the name: (name without it, the number or ''). A year ('Horizon 2020',
    'Vision 2030') does not begin with 0 and is kept."""
    m = _HOMONYM.match(raw.strip())
    if not m or m.group(1).lstrip().startswith("{") or (not m.group(3) and len(m.group(1).split()) < 2):
        return raw, ""                  # 'Studio 0451': without a comma a person's name has given and family
    return m.group(1) + (m.group(3) or ""), m.group(2)


def _homonym_note(dropped):
    return ("the number after " + ", ".join(f"{n!r} ({x})" for n, x in dropped) + " has the form DBLP uses to tell "
            "apart people of one name, so it was left out; if it is part of the name (an organisation's, say), amend "
            "the entry")


def bib_name(raw):
    """One BibTeX name as {'family','given'}: 'von Last, Jr, First', 'Last, First', 'First von Last' or
    '{Organisation}'."""
    raw = raw.strip()
    if raw.startswith(","):
        return {"family": "", "given": delatex(raw[1:])}
    if raw.startswith("{") and raw.endswith("}") and _balanced(raw[1:-1]):
        return {"family": delatex(raw[1:-1]), "given": ""}
    parts = _split_top(raw, ",")
    if len(parts) >= 2:
        fam = parts[0]
        giv = parts[-1]
        jr = parts[1] if len(parts) == 3 else ""
        name = {"family": delatex(fam), "given": delatex(giv)}
        if jr:
            name["suffix"] = delatex(jr)
        return name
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


_MONTH_WORDS = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?"
_ORG_RE = re.compile(r"\b(?:organi[sz]ation|commission|academ(?:y|ies)|agency|council|committee|board|department|"
                     r"ministry|office|foundation|university|bureau|administration|authority|association|society|"
                     r"institute|laboratory|laboratories|consortium|collaboration|corporation|company|inc|ltd|llc|"
                     r"gmbh|group|federation|union|center|centre|service|network|project)\b\.?", re.I)


def _is_org(name):
    """A name that reads as an organisation: an organisation word in the part before the first comma when that
    part has three or more words, or an unmistakable company form (Inc., Ltd, LLC, GmbH, PLC, Corp.) after the
    last comma. Other comma names are read as Lastname, Firstname."""
    head = name.split(",")[0].split()
    tail = name.split(",")[-1].strip() if "," in name else ""
    # after a comma only an unmistakable company form counts: 'Sa', 'Co' or 'Ag' there may be a given name
    return bool(re.fullmatch(r"(?:inc|ltd|llc|gmbh|plc|corp|corporation)\.?", tail, re.I)) or \
        (len(head) >= 3 and bool(_ORG_RE.search(" ".join(head))))


def _year(s):
    """The year of a date field only when it plainly is one: '2015', '2015-06-01', '2015/06/01', '2015///',
    'June 2015', '1 Jun. 2015'. A decade ('1890s'), a guess ('c. 1850', '1850?'), a range ('2019--2020') or
    words around it ('in press, 2027') give no year, so nothing is read into a date."""
    t = " ".join(str(s if s is not None else "").split())
    m = re.fullmatch(r"(1\d\d\d|20\d\d)(?:[-/](?:(?:0?[1-9]|1[0-2])(?:[-/]\d{1,2})?)?/*(?:[ T][\d:.+\-Z]*)?)?|"
                     r"(?:\d{1,2}\s+)?" + _MONTH_WORDS + r"\s+(1\d\d\d|20\d\d)", t, re.I)
    return (m.group(1) or m.group(2)) if m else ""


_ARXIV_JOURNAL = re.compile(r"\s*(?:arxiv\s+preprint\s+)?arxiv:?\s*(\d{4}\.\d{4,5}(?:v\d+)?|[a-z\-]+(?:\.[A-Z]{2})?/\d{7})"
                            r"\s*(?:\[[^\]]*\])?\s*", re.I)


def arxiv_journal_id(journal):
    """The arXiv id of a journal field that is one ('arXiv:ID', 'arXiv:ID [cs]', 'arXiv preprint arXiv:ID'),
    else ''. Such a field marks the record as the preprint itself."""
    m = _ARXIV_JOURNAL.fullmatch(journal or "")
    return m.group(1) if m else ""


def _arxiv_of(fields):
    """An arXiv identifier from eprint/archivePrefix, an arXiv journal field, a URL or a DOI 10.48550."""
    ep, pre = fields.get("eprint", ""), (fields.get("archiveprefix") or fields.get("eprinttype") or "").lower()
    if ep and (pre in ("arxiv", "") and re.match(r"^\s*(?:arxiv:)?\s*(\d{4}\.\d{4,5}|[a-z\-]+(?:\.[A-Z]{2})?/\d{7})",
                                                     ep, re.I)):
        return re.sub(r"^\s*arxiv:\s*", "", ep.strip(), flags=re.I)
    jid = arxiv_journal_id(fields.get("journal", ""))
    if jid:            # Zotero writes a preprint's journal as 'arXiv:ID', Google Scholar as 'arXiv preprint arXiv:ID'
        return jid
    m = re.fullmatch(r"\s*abs/(\d{4}\.\d{4,5}|[a-z\-]+(?:\.[A-Z]{2})?/\d{7})\s*", fields.get("volume", "") or "")
    if m and (fields.get("journal") or "").strip().lower() == "corr":
        return m.group(1)                                       # DBLP: journal CoRR, volume abs/ID
    for v in (fields.get("url", ""), fields.get("howpublished", "")):      # an arxiv.org link; never a note,
        m = re.search(r"arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5}(?:v\d+)?|[a-z\-]+(?:\.[A-Z]{2})?/\d{7})",  # which may
                      v or "", re.I)                                          # name another paper
        if m:
            return m.group(1)
    m = re.match(r"10\.48550/arxiv\.(.+)$", (fields.get("doi") or "").strip(), re.I)
    return m.group(1) if m else ""


_RAW_FIELDS = ("doi", "url", "eprint", "isbn", "file", "archiveprefix", "eprinttype")
_PART_KINDS = ("inbook", "incollection", "inproceedings", "conference", "inreference")
_USED_BIB = {"title", "year", "date", "journal", "journaltitle", "booktitle", "volume", "number", "issue", "pages",
             "publisher", "school", "institution", "doi", "url", "eprint", "archiveprefix", "eprinttype",
             "primaryclass", "isbn", "file",
             # kept out on purpose: a library's own bookkeeping, not part of a reference
             "abstract", "keywords", "urldate", "timestamp", "owner", "langid", "language", "annote", "annotation",
             "mendeley-tags", "mendeley-groups", "groups", "shorttitle", "issn", "copyright", "pmid", "pmcid"}


def bibtex_to_entries(text):
    """A .bib file as candidate ledger entries (dicts ready for Ledger.add, without meta_source). An entry may
    carry 'problem' (it cannot be imported as written) and 'notes' (what was left out, and why)."""
    out = []
    for key, kind, f in parse_bibtex(text):
        undefined = f.pop("\0undefined", [])
        repeated = f.pop("\0repeated", [])
        d = {k: (raw_value(v) if k in _RAW_FIELDS else delatex(v)) for k, v in f.items() if k not in ("author", "editor")}
        names, partial = _split_names(f.get("author", "")) if f.get("author") else ([], False)
        dropped = [(drop_homonym(n)[0].strip(), drop_homonym(n)[1]) for n in names]
        dropped = [(n, x) for n, x in dropped if x]
        names = [drop_homonym(n)[0] for n in names]
        authors = [bib_name(n) for n in names]
        notes = [_homonym_note(dropped)] if dropped else []
        bad_names = [n for n, a in zip(names, authors) if not a["family"].strip()]
        if f.get("editor"):
            notes.append("editors are not imported (the ledger records authors only)")
        if d.get("number") and kind not in ("article", "techreport", "report", "standard"):
            notes.append(f"its number {d['number']!r} has no place in the ledger for this kind of work and was not "
                         "imported")
        container = d.get("journal") or d.get("journaltitle") or d.get("booktitle") or ""
        ids = {}
        if d.get("doi"):
            ids["doi"] = [re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", d["doi"].strip(), flags=re.I)]
        ax = _arxiv_of({**d, "doi": d.get("doi", "")})
        if ax:
            ids["arxiv"] = [ax]
        if d.get("isbn") and kind in _PART_KINDS:
            notes.append("its ISBN is the volume's, not the part's own, so it was not imported as its identifier")
        elif d.get("isbn"):
            ids["isbn"] = isbns_in(d["isbn"])
        if d.get("url"):
            ids["url"] = d["url"].split()
        if kind in ("techreport", "report", "standard") and d.get("number"):
            ids["report"] = [d["number"]]
        meta = {"title": d.get("title", ""), "authors": authors, "year": _year(d.get("year") or d.get("date", "")),
                "container": container, "volume": d.get("volume", ""),
                "issue": (d.get("issue") or d.get("number", "")) if kind == "article" else d.get("issue", ""),
                "pages": d.get("pages", ""),
                "publisher": d.get("publisher") or d.get("school") or d.get("institution") or "",
                "type": _BIB_TYPES.get(kind, "document")}
        if partial and authors:
            meta["authors_partial"] = True                   # 'and others', 'et al.'
        if (d.get("year") or d.get("date")) and not meta["year"]:
            notes.append(f"its date {d.get('year') or d.get('date')!r} is not plainly a year, so no year was imported")
        if kind == "article" and d.get("issue") and d.get("number") and d["issue"] != d["number"]:
            notes.append(f"it has both issue {d['issue']!r} and number {d['number']!r}; the issue was kept")
        for r in dict.fromkeys(repeated):
            notes.append(f"the field {r} is given more than once; its first value was kept, as BibTeX does")
        dropped = sorted(k for k in d if k not in _USED_BIB and not k.startswith("\0"))
        if dropped:
            notes.append("fields the ledger has no place for were not imported: " + ", ".join(dropped))
        rec = {"key": key, "ids": ids, "meta": {k: v for k, v in meta.items() if v not in ("", [], None)},
               "files": _bib_files(f.get("file", "")), "notes": notes}
        if bad_names:
            rec["problem"] = (f"an author has no family name ({bad_names[0]!r}), so the author list cannot be read "
                              "as written")
        if undefined:
            rec["problem"] = ("uses a name BibTeX would not know (" + ", ".join(undefined) + "): a @string that is "
                              "not defined, or a value without braces or quotes")
        out.append(rec)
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
_MULTI_RIS = {"AU", "A1", "A2", "A3", "A4", "ED", "KW", "UR", "SN", "L1", "L2", "L4", "N1", "AB", "N2", "TY"}
_USED_RIS = {"TY", "ER", "ID", "AU", "A1", "A2", "ED", "TI", "T1", "CT", "T2", "T3", "JO", "JF", "JA", "BT", "PY", "Y1",
             "DA", "VL", "IS", "M1", "SP", "EP", "PB", "DO", "M3", "SN", "UR", "L1", "L4",
             # a library's own bookkeeping, not part of a reference
             "AB", "N2", "KW", "DB", "DP", "LA", "AN", "Y2", "ST", "J2", "C2", "RN"}
_RIS_TYPES = {"JOUR": "article-journal", "JFULL": "article-journal", "MGZN": "article-magazine",
              "NEWS": "article-newspaper", "BOOK": "book", "EBOOK": "book", "EDBOOK": "book", "CHAP": "chapter",
              "ECHAP": "chapter", "CONF": "paper-conference", "CPAPER": "paper-conference", "RPRT": "report",
              "GOVDOC": "report", "THES": "thesis", "DATA": "dataset", "COMP": "software", "ELEC": "webpage",
              "WEB": "webpage", "STAND": "standard", "PAT": "patent", "UNPB": "manuscript", "GEN": "document",
              "MANSCPT": "manuscript", "BLOG": "post-weblog", "PAMP": "pamphlet"}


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
            if cur is not None:
                raise ImportError_(f"a RIS record ({len(recs) + 1}) has no ER line before the next TY")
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
        authors, partial, problem, dropped = [], False, "", []
        for a in (g.get("AU") or g.get("A1") or []):
            a = a.strip()
            if not a:
                problem = "an author line is empty, so the author list cannot be read as written"
                continue
            if re.fullmatch(r"et\.?\s*al\.?|others", a, re.I):
                partial = True
                continue
            m_etal = re.match(r"^(.*?)[,\s]+et\.?\s*al\.?$", a, re.I)
            if m_etal:
                partial, a = True, m_etal.group(1).strip()
            a, num = drop_homonym(a)
            a = a.strip()
            if num:
                dropped.append((a, num))
            org = _is_org(a)
            if "," in a and not org:                 # RIS: Lastname, Firstname, Suffix
                bits = [x.strip() for x in a.split(",")]
                name = {"family": bits[0], "given": bits[1] if len(bits) > 1 else ""}
                if len(bits) > 2 and bits[2]:
                    name["suffix"] = ", ".join(bits[2:])
            elif a:
                name = {"family": a, "given": ""}
                # without a comma a name is kept whole ('Pemberton JA', 'Siemens AG', 'US EPA'): whether it is a
                # person, and where the given name ends, is not guessed
            else:
                continue
            if not name["family"]:
                problem = f"an author has no family name ({a!r}), so the author list cannot be read as written"
            authors.append(name)
        sp, ep = first("SP"), first("EP")
        ids = {}
        doi = ""
        for v in (g.get("DO") or []) + (g.get("M3") or []):
            v = re.sub(r"^\s*(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", v.strip(), flags=re.I)
            if v.startswith("10."):
                doi = v
                break
        if doi:
            ids["doi"] = [doi]
        part = ty in ("CHAP", "ECHAP", "CPAPER") or (ty == "CONF" and bool(first("T2", "BT")))   # a CONF without a
        for sn in (g.get("SN") or []) if not part else []:                                 # container is the volume
            for x in isbns_in(sn):
                if len(re.sub(r"[^0-9Xx]", "", x)) in (10, 13) and not re.fullmatch(r"\d{4}-\d{3}[\dXx]", x.strip()):
                    ids.setdefault("isbn", []).append(x)
        urls = [u for u in (g.get("UR") or []) if u.strip()]
        notes = [_homonym_note(dropped)] if dropped else []
        for u in urls:
            if len(u.split()) > 1:
                notes.append(f"the URL field {u!r} holds more than a URL; only the URL was kept")
        ax = ""
        for v in urls + [doi]:                 # an arxiv.org link or a 10.48550 DOI; never a note
            m = re.search(r"(?:arxiv\.org/(?:abs|pdf)/|^10\.48550/arxiv\.)(\d{4}\.\d{4,5}|[a-z\-]+(?:\.[A-Z]{2})?/\d{7})",
                          v or "", re.I)
            if m:
                ax = m.group(1)
                break
        if ax:
            ids["arxiv"] = [ax]
        if urls:
            ids["url"] = [u.split()[0] for u in urls]
        if ty in ("RPRT", "GOVDOC", "STAND") and first("IS", "M1"):
            ids["report"] = [first("IS", "M1")]
        series_first = ty in ("BOOK", "EBOOK", "EDBOOK", "RPRT", "GOVDOC", "STAND", "THES")
        meta = {"title": first("TI", "T1", "CT"), "authors": authors, "year": _year(first("PY", "Y1", "DA")),
                "container": first("JF", "JO", "JA") if series_first else first("T2", "JF", "JO", "JA", "BT"),
                "volume": first("VL"),
                "issue": first("IS") if ty not in ("RPRT", "GOVDOC", "STAND") else "",
                "pages": f"{sp}-{ep}" if sp and ep else sp, "publisher": first("PB"),
                "type": _RIS_TYPES.get(ty, "document")}
        if partial and authors:
            meta["authors_partial"] = True
        if g.get("A2") or g.get("ED"):
            notes.append("editors are not imported (the ledger records authors only)")
        ystr = first("PY", "Y1", "DA")
        if ystr and not meta.get("year"):
            notes.append(f"its date {ystr!r} is not plainly a year, so no year was imported")
        for t in g:
            vals = [v for v in g[t] if v.strip()]
            if t not in _MULTI_RIS and len(vals) > 1:
                notes.append(f"{t} is given {len(vals)} times; the first value, {vals[0]!r}, was kept")
        m3 = [v for v in g.get("M3", []) if v.strip() and not re.match(r"\s*(?:https?://(?:dx\.)?doi\.org/|doi:\s*)?10\.",
                                                                       v, re.I)]
        if m3:
            notes.append(f"M3 {m3[0]!r} has no place in the ledger and was not imported")
        if part and g.get("SN"):
            notes.append("its ISBN is the volume's, not the part's own, so it was not imported as its identifier")
        unplaced = sorted(t for t in g if t not in _USED_RIS
                          or (t == "M1" and ty not in ("RPRT", "GOVDOC", "STAND")) or (t == "A1" and g.get("AU")))
        if series_first and first("T2", "T3"):
            unplaced.append("T2/T3 (series)")
        if unplaced:
            notes.append("fields the ledger has no place for were not imported: " + ", ".join(unplaced))
        files = [re.sub(r"^file://", "", v) for v in (g.get("L1") or []) + (g.get("L4") or []) if v.strip()]
        rec_ = {"key": first("ID"), "ids": ids, "meta": {k: v for k, v in meta.items() if v not in ("", [], None)},
                "files": files, "notes": notes}
        if problem:
            rec_["problem"] = problem
        out.append(rec_)
    return out


# ------------------------------------------------------------------ CSL-JSON
def _txt(v):
    """A CSL value as text: a list gives its first item, a number its digits, null nothing."""
    if isinstance(v, list):
        v = v[0] if v else ""
    if v is None or isinstance(v, (dict, bool)):
        return ""
    return " ".join(str(v).split())


def csl_name(a):
    """A CSL name with its particles and suffix: non-dropping particles join the family name, dropping
    particles the given name, a literal is a whole (organisation) name."""
    if isinstance(a, str):
        return {"family": " ".join(a.split()), "given": ""}
    if not isinstance(a, dict):
        return None
    if _txt(a.get("literal")) and not _txt(a.get("family")):
        return {"family": _txt(a["literal"]), "given": ""}
    fam = " ".join(x for x in (_txt(a.get("non-dropping-particle")), _txt(a.get("family"))) if x)
    giv = " ".join(x for x in (_txt(a.get("given")), _txt(a.get("dropping-particle"))) if x)
    if not fam:
        return None
    name = {"family": fam, "given": giv}
    if _txt(a.get("suffix")):
        name["suffix"] = _txt(a["suffix"])
    return name


_USED_CSL = {"id", "type", "title", "author", "editor", "issued", "container-title", "volume", "issue", "page",
             "publisher", "DOI", "ISBN", "URL", "number",
             # a library's own bookkeeping, not part of a reference
             "abstract", "keyword", "accessed", "language", "source", "citation-key", "title-short",
             "container-title-short", "journalAbbreviation", "shortTitle", "ISSN", "PMID", "PMCID", "call-number",
             "archive", "archive_location", "dimensions", "medium", "license"}


def _csl_year(d):
    if isinstance(d, dict):
        if d.get("circa"):
            return ""                        # an approximate date gives no year
        parts = d.get("date-parts")
        if isinstance(parts, list) and len(parts) > 1:
            return ""                        # a range gives no single year
        if isinstance(parts, list) and parts and isinstance(parts[0], list) and parts[0]:
            return _year(parts[0][0])
        return _year(d.get("raw") or d.get("literal") or "")
    return _year(d)


def csl_to_entries(text):
    data = json.loads(text)
    if isinstance(data, dict):
        data = data.get("items") or [data]
    if not isinstance(data, list):
        raise ImportError_("CSL-JSON must be a list of items")
    out = []
    for it in data:
        if not isinstance(it, dict):
            raise ImportError_("a CSL-JSON item is not an object")
        notes = []
        ids = {}
        doi = re.sub(r"^\s*(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", _txt(it.get("DOI")), flags=re.I)
        if doi:
            ids["doi"] = [doi]
        if _txt(it.get("ISBN")):
            ids["isbn"] = isbns_in(_txt(it.get("ISBN")))
        ax = ""
        for v in (_txt(it.get("URL")), doi):     # an arxiv.org link or a 10.48550 DOI; never a note
            m = re.search(r"(?:arxiv\.org/(?:abs|pdf)/|^10\.48550/arxiv\.)(\d{4}\.\d{4,5}|[a-z\-]+(?:\.[A-Z]{2})?/\d{7})",
                          v, re.I)
            if m:
                ax = m.group(1)
                break
        if not ax and _txt(it.get("publisher")).lower().startswith("arxiv") and re.fullmatch(
                r"(?:arxiv:)?\s*(\d{4}\.\d{4,5}(?:v\d+)?)", _txt(it.get("number")), re.I):
            ax = re.sub(r"^arxiv:\s*", "", _txt(it.get("number")), flags=re.I)
        if ax:
            ids["arxiv"] = [ax]
        if _txt(it.get("URL")):
            ids["url"] = [_txt(it["URL"])]
        if it.get("type") in ("report", "standard") and _txt(it.get("number")):
            ids["report"] = [_txt(it["number"])]
        raw_authors = it.get("author") if isinstance(it.get("author"), list) else []
        authors = [csl_name(a) for a in raw_authors]
        problem = ""
        if any(n is None for n in authors):
            problem = "an author has no family name, so the author list cannot be read as written"
        authors = [n for n in authors if n]
        if isinstance(it.get("title"), list) and len(it["title"]) > 1:
            notes.append("its title is a list; only the first item was imported")
        for f in ("volume", "issue", "page"):
            if it.get(f) is not None and not isinstance(it.get(f), (str, int)):
                notes.append(f"its {f} is not text or a number and was left out")
        if isinstance(it.get("URL"), list) and len(it["URL"]) > 1:
            notes.append("it has several URLs; only the first was imported")
        unplaced = sorted(k for k in it if k not in _USED_CSL)
        if unplaced:
            notes.append("fields the ledger has no place for were not imported: " + ", ".join(unplaced))
        if it.get("editor"):
            notes.append("editors are not imported (the ledger records authors only)")
        if _txt(it.get("number")) and it.get("type") not in ("report", "standard"):
            notes.append(f"its number {_txt(it.get('number'))!r} has no place in the ledger for this kind of work and "
                         "was not imported")
        if it.get("type") in ("chapter", "paper-conference", "entry", "entry-encyclopedia", "entry-dictionary") \
                and ids.get("isbn"):
            ids.pop("isbn")
            notes.append("its ISBN is the volume's, not the part's own, so it was not imported as its identifier")
        if it.get("author") and not isinstance(it.get("author"), list):
            notes.append("its author field is not a list of names, so no author was imported")
        if it.get("issued") and not _csl_year(it.get("issued")):
            notes.append("its issued date cannot be read as a year and was left out")
        meta = {"title": _txt(it.get("title")), "authors": authors, "year": _csl_year(it.get("issued")),
                "container": _txt(it.get("container-title")), "volume": _txt(it.get("volume")),
                "issue": _txt(it.get("issue")), "pages": _txt(it.get("page")), "publisher": _txt(it.get("publisher")),
                "type": _txt(it.get("type"))}
        key = _txt(it.get("id"))
        if key and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:\-]*", key):
            notes.append(f"its id {key!r} cannot be a citation key, so a key was made")
            key = ""
        rec = {"key": key, "ids": ids, "meta": {k: v for k, v in meta.items() if v not in ("", [], None)},
               "files": [], "notes": notes}
        if problem:
            rec["problem"] = problem
        out.append(rec)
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
            raise ImportError_(f"{p.name}: cannot tell the format; give --import-format bibtex, ris or csl-json")
    try:
        conv = {"bibtex": bibtex_to_entries, "ris": ris_to_entries, "csl-json": csl_to_entries}[fmt]
    except KeyError:
        raise ImportError_(f"unknown format {fmt!r}")
    try:
        recs = conv(text)
    except (ValueError, TypeError, AttributeError, KeyError) as e:
        raise ImportError_(f"{p.name} is not a readable {fmt} file: {e}")
    if not recs:
        raise ImportError_(f"{p.name}: no {fmt} records found (is it the right format?)")
    return fmt, recs


def make_key(entry, taken):
    """A key for a record that has none: family name + year (+ a, b, ... when taken), ASCII only."""
    import unicodedata
    m = entry.get("meta", {})
    au = m.get("authors") or []
    a0 = au[0] if au else ""
    fam = (a0.get("family") or a0.get("literal") or "") if isinstance(a0, dict) else str(a0)
    fam = fam or (m.get("title") or "anon").split()[0]
    from .sources import fold                 # its letter table turns Ø, Ł, Æ into O, L, AE
    fam = fam.translate(str.maketrans({"\u00d0": "D", "\u00f0": "d", "\u0110": "D", "\u0111": "d", "\u00de": "Th",
                                       "\u00fe": "th"}))
    fam = unicodedata.normalize("NFKD", fold(fam)).encode("ascii", "ignore").decode().lower()
    base = (re.sub(r"[^a-z0-9]", "", fam) or "anon") + (m.get("year") or "nd")
    low = {k.lower() for k in taken}
    if base not in low:
        return base
    for n in range(26 * 27):
        suf = chr(97 + n) if n < 26 else chr(96 + n // 26) + chr(97 + n % 26)
        if base + suf not in low:
            return base + suf
    raise ImportError_("no free key")

# Copyright (c) 2026 Guarino Industries LLC. MIT License (see LICENSE).
"""Build references from the source ledger (standard library only; --csl needs citeproc-py).

Every reference is assembled from what the ledger records about a source: the metadata (from the DOI
registry or typed from the source by a person), the identifiers and the type. Nothing is filled in
from memory: a field the ledger does not hold is left out, never guessed, so an incomplete record
gives an incomplete reference, and the warnings say which sources are recorded with metadata only
or with metadata typed by hand.

Styles built in, each written to its guide for the common types (journal article, report, book,
dataset, software, standard, thesis, web page): APA 7, MLA 9, Chicago 17 author-date and
notes-bibliography, Harvard (Cite Them Right), IEEE, Vancouver, AMA 11, ACS and Nature. Exports:
BibTeX, BibLaTeX, RIS and CSL-JSON, which reference managers and pandoc read. Any of the ten thousand
or so Citation Style Language styles can be used with --csl and a .csl file (needs citeproc-py).

Titles are written as recorded. Styles differ on capitalisation (APA wants sentence case for article
titles, MLA and Chicago title case), but changing the case of a title by code can damage proper
nouns, chemical formulas and acronyms, so it is left to the person (or to a CSL processor, which
applies the style's own case rules).
"""
from __future__ import annotations

import json
import re
import unicodedata

from .sources import fold, is_read

CSL_TYPES = {"article-journal", "article", "report", "book", "chapter", "dataset", "software", "standard", "thesis",
             "webpage", "paper-conference", "article-magazine", "article-newspaper", "manuscript", "document"}
AUTHOR_DATE = {"apa", "mla", "chicago-ad", "chicago-nb", "harvard", "acs"}
NUMERIC = {"ieee", "vancouver", "ama", "nature"}
EXPORTS = {"bibtex", "biblatex", "ris", "csl-json"}
STYLES = sorted(AUTHOR_DATE | NUMERIC) + sorted(EXPORTS)


# ---------------------------------------------------------------- the record as an item
def item_type(e):
    t = (e.get("meta", {}).get("type") or "").strip()
    if t in CSL_TYPES:
        return t
    t = {"journal-article": "article-journal", "posted-content": "article", "monograph": "book", "book-chapter": "chapter",
         "proceedings-article": "paper-conference", "dissertation": "thesis", "report-series": "report",
         "computer-program": "software", "journal": "article-journal"}.get(t, "")
    if t:
        return t
    ids, m = e.get("ids", {}), e.get("meta", {})
    if ids.get("report"):
        return "report"
    if m.get("container"):
        return "article-journal"
    if ids.get("isbn"):
        return "book"
    if ids.get("url") and not ids.get("doi"):
        return "webpage"
    return "document"


def _item(key, e):
    m, ids = e.get("meta", {}), e.get("ids", {})
    return {"key": key, "type": item_type(e), "authors": m.get("authors") or [], "year": m.get("year", ""),
            "title": (m.get("title") or "").strip(), "container": m.get("container", ""), "volume": m.get("volume", ""),
            "issue": m.get("issue", ""), "pages": m.get("pages", ""), "publisher": m.get("publisher", ""),
            "doi": (ids.get("doi") or [""])[0], "report": (ids.get("report") or [""])[0],
            "isbn": (ids.get("isbn") or [""])[0], "url": (ids.get("url") or [""])[0], "arxiv": (ids.get("arxiv") or [""])[0],
            "partial": bool(m.get("authors_partial"))}


# ---------------------------------------------------------------- names
def _initials(given, dots=True, space=True):
    """'Brian R.' -> 'B. R.' (or 'BR'); 'Jean-Marie' -> 'J.-M.'; 'D.C.' -> 'D. C.'."""
    out = []
    for part in re.split(r"[\s.]+", given or ""):
        if not part:
            continue
        sub = [s for s in part.split("-") if s]
        ini = ("-" if dots else "").join(s[0].upper() + ("." if dots else "") for s in sub)
        out.append(ini)
    return (" " if space else "").join(out)


def _org(a):
    return not a.get("given")


def _fam_ini(a, dots=True, space=True, comma=True):
    if _org(a):
        return a["family"]
    return f"{a['family']}{',' if comma else ''} {_initials(a['given'], dots, space)}"


def _ini_fam(a):
    return a["family"] if _org(a) else f"{_initials(a['given'])} {a['family']}"


def _given_fam(a):
    return a["family"] if _org(a) else f"{a['given']} {a['family']}"


def _fam_given(a):
    return a["family"] if _org(a) else f"{a['family']}, {a['given']}"


def _join(names, last_sep, sep=", ", two_sep=None):
    if not names:
        return ""
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return names[0] + (two_sep if two_sep is not None else last_sep) + names[1]
    return sep.join(names[:-1]) + last_sep + names[-1]


# ---------------------------------------------------------------- pieces: (text, style) with style "", "i" or "b"
def _p(*parts):
    return [x if isinstance(x, tuple) else (x, "") for x in parts if x and (not isinstance(x, tuple) or x[0])]


def _end(s):
    """Add a full stop unless the text already ends in one (or a ? or !)."""
    return s if re.search(r"[.?!]$", s) else s + "."


def _doi_url(it):
    return f"https://doi.org/{it['doi']}" if it["doi"] else (it["url"] or "")


def _pages(p, en=True):
    return re.sub(r"\s*[-\u2013]\s*", "\u2013" if en else "-", p) if p else ""


def _y(it, nd="n.d."):
    """The year as shown, with its a/b suffix when one author has several works in a year."""
    return (it["year"] + it.get("suffix", "")) if it["year"] else nd


def _kind_label(it, apa_style=False):
    if it["type"] == "dataset":
        return " [Data set]" if apa_style else " [Dataset]"
    if it["type"] == "software":
        return " [Computer software]" if apa_style else " [Software]"
    return ""


_ARTICLE = ("article-journal", "article-magazine", "article-newspaper", "paper-conference", "chapter")


def _is_article(it):
    return it["type"] in _ARTICLE and bool(it["container"])


# ---------------------------------------------------------------- styles
def apa(it):
    au = it["authors"]
    if len(au) > 20:
        names = ", ".join(_fam_ini(a) for a in au[:19]) + ", . . . " + _fam_ini(au[-1])
    else:
        names = _join([_fam_ini(a) for a in au], ", & ", two_sep=", & ")
    year = f"({_y(it)})."
    t = it["title"]
    kind = _kind_label(it, apa_style=True)
    if _is_article(it):
        if names:
            out = _p(_end(names) + " " + year + " ", _end(t) + " " if t else "")
        else:                                          # no author: the title moves to the author position
            out = _p(_end(t) + " " if t else "", year + " ")
        out += _p((it["container"], "i"))
        if it["volume"]:
            out += _p(", ", (it["volume"], "i"))
        if it["issue"]:
            out += _p(f"({it['issue']})")
        if it["pages"]:
            out += _p(", " + _pages(it["pages"]))
        out += _p(".")
    else:
        if not names:
            out = _p((t, "i"), kind, f". {year}" if t else year)
        else:
            out = _p(_end(names) + " " + year + " ", (t, "i"))
            if it["report"]:
                out += _p(f" (Report No. {it['report']})")
            out += _p(kind, ".")
        if it["publisher"] and fold(it["publisher"]) not in {fold(a["family"]) for a in au}:
            out += _p(" " + _end(it["publisher"]))
    link = _doi_url(it)
    return out + _p(" " + link) if link else out


def mla(it):
    au = it["authors"]
    if len(au) == 1 and _org(au[0]) and it["publisher"] and fold(it["publisher"]) == fold(au[0]["family"]):
        au = []                                        # MLA 9: an organisation that is author and publisher is named once
    if not au:
        names = ""
    elif len(au) == 1:
        names = _fam_given(au[0])
    elif len(au) == 2:
        names = f"{_fam_given(au[0])}, and {_given_fam(au[1])}"
    else:
        names = f"{_fam_given(au[0])}, et al"
    out = _p(_end(names) + " " if names else "")
    if _is_article(it):
        out += _p(f"“{_end(it['title'])}” " if it["title"] else "", (it["container"], "i"))
        bits = [f"vol. {it['volume']}" if it["volume"] else "", f"no. {it['issue']}" if it["issue"] else "",
                it["year"], f"pp. {_pages(it['pages'])}" if it["pages"] else ""]
        bits = [b for b in bits if b]
        out += _p(", " + ", ".join(bits) if bits else "", ".")
    else:
        out += _p((it["title"], "i") if it["title"] else "", "." if it["title"] else "")
        bits = [b for b in (it["report"], it["publisher"], it["year"]) if b]
        out += _p(" " + ", ".join(bits) + "." if bits else "")
    link = _doi_url(it)
    return out + _p(" " + _end(link)) if link else out


def _chicago_names(au):
    if not au:
        return ""
    if len(au) > 10:
        au = au[:7]
        return ", ".join([_fam_given(au[0])] + [_given_fam(a) for a in au[1:]]) + ", et al"
    return _join([_fam_given(au[0])] + [_given_fam(a) for a in au[1:]], ", and ", two_sep=", and ")


def chicago_ad(it):
    names = _chicago_names(it["authors"])
    if _is_article(it):
        head = _p(_end(names) + " " + _end(_y(it)) + " ", f"“{_end(it['title'])}” " if it["title"] else "") if names \
            else _p(f"“{_end(it['title'])}” " if it["title"] else "", _end(_y(it)) + " ")
        out = head + _p((it["container"], "i"))
        if it["volume"]:
            out += _p(f" {it['volume']}")
        if it["issue"]:
            out += _p(f" ({it['issue']})")
        if it["pages"]:
            out += _p(f": {_pages(it['pages'])}")
        out += _p(".")
    else:
        if names:
            out = _p(_end(names) + " " + _end(_y(it)) + " ", (_end(it["title"]), "i") if it["title"] else "")
        else:                                          # no author: the title leads, then the year
            out = _p((_end(it["title"]), "i") if it["title"] else "", " " + _end(_y(it)))
        out += _p(f" {_end(it['report'])}" if it["report"] else "", f" {_end(it['publisher'])}" if it["publisher"] else "")
    link = _doi_url(it)
    return out + _p(" " + _end(link)) if link else out


def chicago_nb(it):
    names = _chicago_names(it["authors"])
    out = _p(_end(names) + " " if names else "")
    if _is_article(it):
        out += _p(f"“{_end(it['title'])}” " if it["title"] else "", (it["container"], "i"))
        if it["volume"]:
            out += _p(f" {it['volume']}")
        if it["issue"]:
            out += _p(f", no. {it['issue']}")
        out += _p(f" ({it['year']})" if it["year"] else "")
        if it["pages"]:
            out += _p(f": {_pages(it['pages'])}")
        out += _p(".")
    else:
        bits = ", ".join(b for b in (it["publisher"], it["year"]) if b)
        out += _p((_end(it["title"]), "i") if it["title"] else "", f" {_end(it['report'])}" if it["report"] else "",
                  f" {_end(bits)}" if bits else "")
    link = _doi_url(it)
    return out + _p(" " + _end(link)) if link else out


def harvard(it):
    au = it["authors"]
    names = (_fam_ini(au[0], space=False) + " et al.") if len(au) > 3 else \
        _join([_fam_ini(a, space=False) for a in au], " and ")
    yr = f"({_y(it, 'no date')})"
    if _is_article(it):
        out = _p(f"{names} {yr} " if names else "", f"‘{it['title']}’" if it["title"] else "",
                 "" if names else f" {yr}", ", ", (it["container"], "i"))
        if it["volume"]:
            out += _p(f", {it['volume']}" + (f"({it['issue']})" if it["issue"] else ""))
        if it["pages"]:
            out += _p(f", pp. {_pages(it['pages'])}")
        out += _p(".")
    else:
        if names:
            out = _p(f"{names} {yr} ", (it["title"], "i") if it["title"] else "")
        else:                                          # no author: the title leads, then the year
            out = _p((it["title"], "i") if it["title"] else "", f" {yr}")
        out += _p(_kind_label(it), f". {it['report']}" if it["report"] else "",
                  f". {it['publisher']}" if it["publisher"] else "", ".")
    link = _doi_url(it)
    return out + _p(f" Available at: {link}.") if link else out


def ieee(it):
    au = it["authors"]
    names = (_ini_fam(au[0]) + " et al.") if len(au) > 6 else _join([_ini_fam(a) for a in au], ", and ", two_sep=" and ")
    out = _p(f"{names}, " if names else "")
    if _is_article(it):
        out += _p(f"“{it['title']},” " if it["title"] else "", (it["container"], "i"))
        bits = [f"vol. {it['volume']}" if it["volume"] else "", f"no. {it['issue']}" if it["issue"] else "",
                f"pp. {_pages(it['pages'])}" if it["pages"] else "", it["year"]]
        bits = [b for b in bits if b]
        out += _p(", " + ", ".join(bits) if bits else "")
    elif it["type"] == "book":
        out += _p((it["title"], "i") if it["title"] else "", ".")
        bits = [b for b in (it["publisher"], it["year"]) if b]
        out += _p(" " + ", ".join(bits) if bits else "")
    else:
        bits = [b for b in (it["publisher"], f"Rep. {it['report']}" if it["report"] else "", it["year"]) if b]
        if not bits:
            out += _p(f"“{_end(it['title'])}”" if it["title"] else "")
            if not it["title"]:
                out = _p(_end(names) if names else "")
            return _ieee_tail(it, out)
        out += _p(f"“{it['title']},”" if it["title"] else "")
        out += _p(" " + ", ".join(bits))
    out += _p(".")
    return _ieee_tail(it, out)


def _ieee_tail(it, out):
    if it["type"] in ("dataset", "software"):
        out += _p(" [Dataset]." if it["type"] == "dataset" else " [Software].")
    if it["doi"]:
        out += _p(f" doi: {it['doi']}.")
    elif it["url"]:
        out += _p(f" [Online]. Available: {it['url']}")
    return out


def _vanc_names(au, cut, keep):
    names = [_fam_ini(a, dots=False, space=False, comma=False) for a in au]
    if len(names) > cut:
        names = names[:keep] + ["et al"]
    return ", ".join(names)


def _vanc_tail(it, vanc=False):
    t = it["year"]
    if it["volume"]:
        t += f";{it['volume']}" + (f"({it['issue']})" if it["issue"] else "")
    if it["pages"]:
        t += f":{_short_pages(_pages(it['pages'], en=False)) if vanc else _pages(it['pages'], en=False)}"
    return t


def _short_pages(p):
    """NLM page ranges drop the repeated leading digits: 123-129 -> 123-9."""
    m = re.fullmatch(r"(\d+)-(\d+)", p)
    if not m or len(m.group(1)) != len(m.group(2)):
        return p
    a, b = m.groups()
    i = 0
    while i < len(a) - 1 and a[i] == b[i]:
        i += 1
    return f"{a}-{b[i:]}"


def vancouver(it):
    names = _vanc_names(it["authors"], 6, 6)
    title = it["title"] + (" [dataset]" if it["type"] == "dataset" else "") if it["title"] else ""
    out = _p(f"{_end(names)} " if names else "", f"{_end(title)} " if title else "")
    if _is_article(it):
        out += _p(f"{_end(it['container'])} {_end(_vanc_tail(it, vanc=True))}")
    else:
        bits = "; ".join(b for b in (it["publisher"], it["year"]) if b)
        out += _p(f"{_end(it['report'])} " if it["report"] else "", _end(bits) if bits else "")
    if it["doi"]:
        out += _p(f" doi:{it['doi']}")
    elif it["url"]:
        out += _p(f" Available from: {it['url']}")
    return out


def ama(it):
    names = _vanc_names(it["authors"], 6, 3)
    out = _p(f"{_end(names)} " if names else "")
    if _is_article(it):
        out += _p(f"{_end(it['title'])} " if it["title"] else "", (_end(it["container"]), "i"), f" {_end(_vanc_tail(it))}")
    else:
        out += _p((_end(it["title"]), "i") if it["title"] else "", " ")
        bits = "; ".join(b for b in (it["publisher"], it["year"]) if b)
        out += _p(f"{_end(it['report'])} " if it["report"] else "", _end(bits) if bits else "")
    if it["doi"]:
        out += _p(f" doi:{it['doi']}")
    elif it["url"]:
        out += _p(f" {it['url']}")
    return out


def acs(it):
    names = "; ".join(_fam_ini(a) for a in it["authors"])
    out = _p(f"{_end(names)} " if names else "")
    if _is_article(it):
        out += _p(f"{_end(it['title'])} " if it["title"] else "", (it["container"], "i"), " ", (_y(it, ""), "b"))
        if it["volume"]:
            out += _p(", ", (it["volume"], "i"))
        if it["issue"]:
            out += _p(f" ({it['issue']})")
        if it["pages"]:
            out += _p(f", {_pages(it['pages'])}")
        out += _p(".")
    elif it["type"] == "book":
        bits = ", ".join(b for b in (it["publisher"], _y(it, "")) if b)
        out += _p((it["title"], "i") if it["title"] else "", f"; {_end(bits)}" if bits else ".")
    else:
        bits = ", ".join(b for b in (it["report"], it["publisher"], _y(it, "")) if b)
        out += _p(f"{_end(it['title'])} " if it["title"] else "", _end(bits) if bits else "")
    if it["doi"]:
        out += _p(f" DOI: {it['doi']}.")
    elif it["url"]:
        out += _p(f" {it['url']}.")
    return out


def nature(it):
    au = it["authors"]
    names = [_fam_ini(a) for a in au]
    names = (names[0] + " et al.") if len(names) > 5 else _join(names, " & ", sep=", ")
    out = _p(f"{_end(names)} " if names else "")
    if _is_article(it):
        out += _p(f"{_end(it['title'])} " if it["title"] else "", (it["container"], "i"))
        if it["volume"]:
            out += _p(" ", (it["volume"], "b"))
        if it["pages"]:
            out += _p(f", {_pages(it['pages'])}")
        out += _p(f" ({it['year']})." if it["year"] else ".")
    else:
        bits = ", ".join(b for b in (it["report"], it["publisher"], it["year"]) if b)
        title = (it["title"], "i") if it["type"] == "book" else it["title"]
        out += _p(title if it["title"] else "", f" ({bits})." if bits else ".")
    link = _doi_url(it)
    return out + _p(" " + link) if link else out


_RENDER = {"apa": apa, "mla": mla, "chicago-ad": chicago_ad, "chicago-nb": chicago_nb, "harvard": harvard,
           "ieee": ieee, "vancouver": vancouver, "ama": ama, "acs": acs, "nature": nature}


def in_text(style, it, n=None):
    """The citation as it appears in the running text."""
    au, y = it["authors"], _y(it)
    if style in NUMERIC:
        return f"[{n}]" if style == "ieee" else (f"({n})" if style == "vancouver" else f"{n}")
    fam = [a["family"] for a in au]
    two = lambda sep: fam[0] if len(fam) == 1 else (f"{fam[0]} {sep} {fam[1]}" if len(fam) == 2 else (f"{fam[0]} et al." if fam else it["title"]))
    if style == "apa":
        return f"({two('&')}, {y})"
    if style == "mla":
        return f"({two('and')})"
    if style == "chicago-nb":                    # notes and bibliography: cited by a numbered footnote, not in the text
        return "(footnote)"
    if style == "chicago-ad":
        who = two("and") if len(fam) != 3 else f"{fam[0]}, {fam[1]}, and {fam[2]}"
        return f"({who} {y})"
    if style == "harvard":                       # Cite Them Right names up to three authors
        who = two("and") if len(fam) != 3 else f"{fam[0]}, {fam[1]} and {fam[2]}"
        return f"({who}, {_y(it, 'no date')})"
    if style == "acs":
        return f"({two('and')} {y})"
    return ""


# ---------------------------------------------------------------- output formats
_LATEX = {"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "$": r"\$", "&": r"\&", "#": r"\#", "_": r"\_",
          "%": r"\%", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def _esc(s, fmt):
    if fmt == "latex":
        return "".join(_LATEX.get(c, c) for c in s)
    if fmt == "html":
        return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    if fmt == "markdown":
        return re.sub(r"([*_\[\]\\`<>$])", r"\\\1", s)
    return s


def render(pieces, fmt="text"):
    out = []
    for text, st in pieces:
        t = _esc(text, fmt)
        if st and fmt != "text":
            t = {"latex": {"i": r"\emph{%s}", "b": r"\textbf{%s}"}, "html": {"i": "<i>%s</i>", "b": "<b>%s</b>"},
                 "markdown": {"i": "*%s*", "b": "**%s**"}}[fmt][st] % t
        out.append(t)
    return re.sub(r"\s{2,}", " ", "".join(out)).strip()


# ---------------------------------------------------------------- exports
_BIB_TYPE = {"article-journal": "article", "article": "misc", "report": "techreport", "book": "book", "chapter": "incollection",
             "dataset": "misc", "software": "misc", "standard": "misc", "thesis": "phdthesis", "webpage": "misc",
             "paper-conference": "inproceedings", "document": "misc"}
_BIBLATEX_TYPE = {"article-journal": "article", "article": "online", "report": "report", "book": "book", "chapter": "incollection",
                  "dataset": "dataset", "software": "software", "standard": "standard", "thesis": "thesis", "webpage": "online",
                  "paper-conference": "inproceedings", "document": "misc"}


def _bibval(s):
    """Escape a value for BibTeX: braces first, then the characters LaTeX treats as commands."""
    out = []
    for ch in str(s):
        out.append({"\\": r"\textbackslash{}", "{": r"\textbraceleft{}", "}": r"\textbraceright{}", "&": r"\&", "%": r"\%", "$": r"\$",
                    "#": r"\#", "_": r"\_", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}.get(ch, ch))
    return "".join(out)


def _bibnames(au):
    return " and ".join("{" + _bibval(a["family"]) + "}" if _org(a) else f"{_bibval(a['family'])}, {_bibval(a['given'])}"
                        for a in au)


def bibtex(it, latex_style=False):
    t = (_BIBLATEX_TYPE if latex_style else _BIB_TYPE)[it["type"] if it["type"] in _BIB_TYPE else "document"]
    f = [("author", _bibnames(it["authors"]) + (" and others" if it.get("partial") and it["authors"] else "")), ("title", "{" + _bibval(it["title"]) + "}" if it["title"] else "")]
    if latex_style:
        f += [("date", it["year"]),
              ("journaltitle" if t == "article" else "booktitle" if t in ("incollection", "inproceedings")
               else "series" if t == "report" else "howpublished", _bibval(it["container"]))]
    else:
        f += [("year", it["year"]),
              ("journal" if t == "article" else "booktitle" if t in ("incollection", "inproceedings") else "howpublished" if t == "misc" else "",
               _bibval(it["container"]))]
    f += [("volume", _bibval(it["volume"])),
          ("number", _bibval(it["issue"] or (it["report"] if t in ("techreport", "report") else ""))),
          ("pages", _bibval(_pages(it["pages"], en=False)).replace("-", "--") if it["pages"] else ""),
          ("institution" if t in ("techreport", "report") else "publisher", _bibval(it["publisher"])),
          ("doi", it["doi"]), ("isbn", _bibval(it["isbn"])), ("url", it["url"] if not it["doi"] else ""),
          ("eprint", _bibval(it["arxiv"])), ("eprinttype" if latex_style else "archiveprefix", "arXiv" if it["arxiv"] else "")]
    if it["report"] and t not in ("techreport", "report"):
        f.append(("note", _bibval(it["report"])))
    body = ",\n".join(f"  {k} = {{{v}}}" for k, v in f if k and v)   # a title in double braces keeps its case
    return f"@{t}{{{it['key']},\n{body}\n}}"


_RIS_TYPE = {"article-journal": "JOUR", "article": "GEN", "report": "RPRT", "book": "BOOK", "chapter": "CHAP", "dataset": "DATA",
             "software": "COMP", "standard": "STAND", "thesis": "THES", "webpage": "ELEC", "paper-conference": "CPAPER",
             "document": "GEN"}


def _one_line(v):
    return " ".join(str(v).split())


def ris(it):
    it = {k: (_one_line(v) if isinstance(v, str) else v) for k, v in it.items()}
    it["authors"] = [{k: _one_line(v) for k, v in a.items()} for a in it["authors"]]
    lines = [f"TY  - {_RIS_TYPE.get(it['type'], 'GEN')}"]
    lines += [f"AU  - {a['family'] if _org(a) else a['family'] + ', ' + a['given']}" for a in it["authors"]]
    for tag, v in (("TI", it["title"]), ("T2", it["container"]), ("PY", it["year"]), ("VL", it["volume"]),
                   ("IS", it["issue"]), ("PB", it["publisher"]), ("DO", it["doi"]), ("SN", it["isbn"]),
                   ("M1", it["report"]), ("UR", it["url"] or _doi_url(it) or
                                           (f"https://arxiv.org/abs/{it['arxiv']}" if it["arxiv"] else ""))):
        if v:
            lines.append(f"{tag}  - {v}")
    if it["pages"]:
        sp, _, ep = _pages(it["pages"], en=False).partition("-")
        lines.append(f"SP  - {sp}")
        if ep:
            lines.append(f"EP  - {ep}")
    lines.append(f"ID  - {it['key']}")
    lines.append("ER  - ")
    return "\n".join(lines)


def csl_json(it):
    d = {"id": it["key"], "type": it["type"] if it["type"] != "document" else "document",
         "author": [{"literal": a["family"]} if _org(a) else {"family": a["family"], "given": a["given"]} for a in it["authors"]],
         "title": it["title"], "container-title": it["container"], "volume": it["volume"], "issue": it["issue"],
         "page": _pages(it["pages"], en=False), "publisher": it["publisher"], "DOI": it["doi"], "ISBN": it["isbn"],
         "URL": it["url"] or (f"https://arxiv.org/abs/{it['arxiv']}" if it["arxiv"] and not it["doi"] else ""),
         "number": it["report"]}
    if it["year"]:
        d["issued"] = {"date-parts": [[int(it["year"])]]}
    return {k: v for k, v in d.items() if v not in ("", [], None)}


# ---------------------------------------------------------------- building a list
def warnings_for(led, keys):
    out = []
    for k in keys:
        e = led.entries[k]
        if not is_read(e):
            out.append(f"{k}: recorded with metadata only, not recorded as read")
        src = str(e.get("meta_source", ""))
        if src.startswith("import"):
            out.append(f"{k}: metadata imported from a reference manager (not read from a registry); check it against "
                       "the source")
        elif not src.startswith("registry"):
            out.append(f"{k}: metadata typed by hand (not read from the DOI registry); check it against the source")
        elif e.get("meta_typed"):
            out.append(f"{k}: {', '.join(e['meta_typed'])} {'imported' if 'import' in src else 'typed by hand'} "
                       "(not taken from the registry); check against the source")
        if e.get("meta", {}).get("authors_partial"):
            out.append(f"{k}: the ledger holds only some of the authors; text styles print those it holds "
                       "(BibTeX gets 'and others')")
        missing = [f for f in ("authors", "year", "title") if not e.get("meta", {}).get(f)]
        if missing:
            out.append(f"{k}: the ledger has no {', '.join(missing)}, so the reference leaves them out")
    return out


def sort_keys(led, keys, style):
    if style in NUMERIC:
        return list(keys)
    def k(key):
        it = _item(key, led.entries[key])
        a = it["authors"][0]["family"] if it["authors"] else it["title"]
        return (fold(a), it["year"] or "9999", fold(it["title"]))
    return sorted(keys, key=k)


def _suffixes(led, items):
    """Author-date styles tell apart works by one first author in one year as 2005a, 2005b. The letters are
    given over the whole ledger, by title, which is the rule 'candor cite' reads them back by, so a
    built citation and the check agree even when only some of those works are in this list."""
    for it in items:
        if it["year"] and it["authors"]:
            same = led.by_author_year(it["authors"][0]["family"], it["year"])
            if len(same) > 1:
                order = sorted(same, key=lambda k: fold(led.entries[k]["meta"].get("title", "")))
                it["suffix"] = chr(ord("a") + order.index(it["key"])) if it["key"] in order else ""


def build(led, keys, style="apa", fmt="text", csl=None):
    """(references as text, in-text forms by key). Unknown keys raise KeyError."""
    for k in keys:
        if k not in led.entries:
            raise KeyError(k)
    keys = list(dict.fromkeys(keys))
    if csl:
        return _build_csl(led, keys, csl, fmt)
    keys = sort_keys(led, keys, style)
    items = [_item(k, led.entries[k]) for k in keys]
    if style in AUTHOR_DATE:
        _suffixes(led, items)
    if style == "csl-json":
        return json.dumps([csl_json(i) for i in items], indent=2, ensure_ascii=False), {}
    if style in ("bibtex", "biblatex"):
        return "\n\n".join(bibtex(i, style == "biblatex") for i in items), {}
    if style == "ris":
        return "\n\n".join(ris(i) for i in items), {}
    if style not in _RENDER:
        raise ValueError(f"unknown style {style!r}; choose from {', '.join(STYLES)} or give --csl")
    lines, cites = [], {}
    ordered = style in NUMERIC and fmt in ("html", "latex")       # a numbered list numbers itself
    for n, it in enumerate(items, 1):
        pieces = _RENDER[style](it)
        if it["arxiv"] and not it["doi"] and it["arxiv"] not in "".join(t for t, _ in pieces):
            last = "".join(t for t, _ in pieces).rstrip()
            pieces = pieces + _p(("" if re.search(r"[.?!]$", last) else ".") + f" arXiv:{it['arxiv']}.")
        body = render(pieces, fmt)
        if style in NUMERIC and not ordered:
            body = (f"[{n}] " if style == "ieee" else f"{n}. ") + body
        lines.append(body)
        cites[it["key"]] = in_text(style, it, n)
    env, tag = ("enumerate", "ol") if ordered else ("itemize", "ul")
    if fmt == "latex":
        return f"\\begin{{{env}}}\n" + "\n".join("\\item " + l for l in lines) + f"\n\\end{{{env}}}", cites
    if fmt == "html":
        return f"<{tag}>\n" + "\n".join(f"<li>{l}</li>" for l in lines) + f"\n</{tag}>", cites
    return ("\n\n" if fmt == "markdown" else "\n").join(lines), cites


def _build_csl(led, keys, csl, fmt):
    try:
        from citeproc import Citation, CitationItem, CitationStylesBibliography, CitationStylesStyle, formatter
        from citeproc.source.json import CiteProcJSON
    except ImportError:
        raise RuntimeError("--csl needs citeproc-py: pip install citeproc-py") from None
    style = CitationStylesStyle(csl, validate=False)
    try:
        numeric = style.root.find(".//{*}category[@citation-format='numeric']") is not None
    except Exception:
        numeric = False
    if not numeric:                       # an author-date or note style lists its bibliography by author
        keys = sort_keys(led, keys, "apa")
    items = [csl_json(_item(k, led.entries[k])) for k in keys]
    for d in items:
        for a in d.get("author", []):
            if "literal" in a:                                   # citeproc-py reads organisations as a family name
                a["family"] = a.pop("literal")
    src = CiteProcJSON(items)
    fm = {"html": formatter.html, "text": formatter.plain, "markdown": formatter.plain, "latex": formatter.plain}[fmt]
    bib = CitationStylesBibliography(style, src, fm)
    cits = {}
    for k in keys:
        c = Citation([CitationItem(k)])
        bib.register(c)
        cits[k] = c
    warn = []
    forms = {k: str(bib.cite(c, lambda x: warn.append(str(x)))) for k, c in cits.items()}
    refs = [str(r) for r in bib.bibliography()]
    if fmt == "latex":
        return "\\begin{itemize}\n" + "\n".join("\\item " + _esc(r, "latex") for r in refs) + "\n\\end{itemize}", forms
    return "\n".join(refs), forms

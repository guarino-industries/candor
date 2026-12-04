# Copyright (c) 2026 Guarino Industries LLC. MIT License (see LICENSE).
"""Source ledger and citation check (standard library only, no model in any verdict).

A model can always write a citation it never read. This module cannot stop that; what it does is
make sure such a citation never passes unflagged. Every source a piece of work may cite is first
recorded in a ledger: an append-only JSON Lines file in which each line carries the SHA-256 of the
line before it, so an edit or a deleted line shows when the ledger is verified. An entry records
the source's identifiers (DOI, report number, ISBN, arXiv id, URL), its metadata, how and when it
was retrieved, the SHA-256 of the file that was read, and short excerpts with their locators.
Nothing a model writes can add an entry; a person adds it, or `--resolve` reads the metadata from
the DOI registry.

Then every citation in a text is matched against the ledger:

  verified       the citation names a recorded source that was read (a file hash is on record), and
                 every detail the code could compare (DOI, report number, year, first author, title
                 words) agrees with the ledger. It says the citation points at a source that was read;
                 it never says the source supports the sentence.
  contradicted   the citation names a recorded source, but a detail disagrees: another year, another
                 first author, a title that shares too few words, or a DOI that belongs to another entry.
  unsupported    nothing in the ledger matches: the source was never recorded, so it may not exist
                 or may never have been read.
  not read       the source is recorded with metadata only (no file hash): it exists in the ledger
                 but nobody recorded reading it. Reported, and blocking only with --require-read.
  not checked    the code could not tell which source is meant (two recorded works by the same author
                 and year, a citation it cannot parse). No verdict, not a pass.

A quote (8 characters or more, in double quotes) in a sentence that cites exactly one recorded
source is looked for in that source's recorded excerpts and text file, with Candor's quote matcher
(truth._quote_present). A quote that is not there is unsupported; one that is there gets no verdict,
for the reason given in truth.py: matching words cannot show the quote keeps the source's meaning.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import unicodedata
import urllib.parse
import urllib.request
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path

from .truth import CONTRADICTED, NOT_CHECKED, UNSUPPORTED, VERIFIED, _QUOTE, _quote_present

NOT_READ = "not read"
LABELS = (VERIFIED, CONTRADICTED, UNSUPPORTED, NOT_READ, NOT_CHECKED)
ZERO = "0" * 64
DATA = Path(__file__).resolve().parent / "data"


# ---------------------------------------------------------------- identifiers
def norm_doi(s):
    """'https://doi.org/10.1000/ABC.' -> '10.1000/abc' (DOIs are case-insensitive)."""
    s = (s or "").strip()
    s = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", s, flags=re.I)
    s = s.rstrip(".,;:")
    while s.endswith(")") and s.count(")") > s.count("("):
        s = s[:-1]
    while s.endswith("]") and s.count("]") > s.count("["):
        s = s[:-1]
    return s.lower()


def norm_report(s):
    """'EUR 3113', 'eur-3113' and 'EUR3113' are one key; 'EUR 3114' is another."""
    return re.sub(r"[\s\-\u2010-\u2015_.]+", "", (s or "").upper())


def report_prefix(s):
    m = re.match(r"[A-Za-z]+(?:/[A-Za-z]+)*", (s or "").strip())
    return m.group(0).upper() if m else ""


def norm_arxiv(s):
    s = re.sub(r"^arxiv:\s*", "", (s or "").strip(), flags=re.I)
    return re.sub(r"v\d+$", "", s).lower()


def _isbn_digits(s):
    return re.sub(r"[^0-9Xx]", "", s or "").upper()


def isbn_valid(d):
    if len(d) == 10 and re.fullmatch(r"\d{9}[\dX]", d):
        return sum((10 - i) * (10 if c == "X" else int(c)) for i, c in enumerate(d)) % 11 == 0
    if len(d) == 13 and d.isdigit():
        return sum(int(c) * (1 if i % 2 == 0 else 3) for i, c in enumerate(d)) % 10 == 0
    return False


def norm_isbn(s):
    """Any valid ISBN as its 13-digit form, so ISBN-10 and ISBN-13 of one book match."""
    d = _isbn_digits(s)
    if not isbn_valid(d):
        return ""
    if len(d) == 10:
        core = "978" + d[:9]
        check = (10 - sum(int(c) * (1 if i % 2 == 0 else 3) for i, c in enumerate(core)) % 10) % 10
        return core + str(check)
    return d


def norm_url(s):
    s = (s or "").strip().rstrip(".,;")
    p = urllib.parse.urlsplit(s)
    if not p.scheme or not p.netloc:
        return ""
    host = p.netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    return host + (p.path.rstrip("/") or "") + (("?" + p.query) if p.query else "")


def fold(s):
    """Case, accents and punctuation folded: 'Würtz' and 'wurtz' match."""
    s = unicodedata.normalize("NFKD", s or "")
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^\w]+", " ", s.casefold()).strip()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- the ledger
class LedgerError(Exception):
    pass


def _line_hash(line):
    return hashlib.sha256(line.encode("utf-8")).hexdigest()


def _family(a):
    """An author as {'family','given'}; 'Hartwell, B.' or 'B. Hartwell' or an organisation."""
    if isinstance(a, dict):
        return {"family": (a.get("family") or a.get("literal") or a.get("name") or "").strip(),
                "given": (a.get("given") or "").strip()}
    a = (a or "").strip()
    if "," in a:
        fam, giv = a.split(",", 1)
        return {"family": fam.strip(), "given": giv.strip()}
    return {"family": a, "given": ""}


_ID_FIELDS = ("doi", "report", "isbn", "arxiv", "url")
_META_FIELDS = ("title", "alt_titles", "authors", "year", "container", "volume", "issue", "pages", "publisher", "type")


def clean_entry(e):
    """Normalise an entry before it is written: identifiers as lists of normalised keys."""
    ids = e.get("ids") or {}
    out_ids = {}
    for k in _ID_FIELDS:
        v = ids.get(k)
        vals = v if isinstance(v, list) else ([v] if v else [])
        norm = {"doi": norm_doi, "report": lambda x: x.strip(), "isbn": norm_isbn, "arxiv": norm_arxiv,
                "url": lambda x: x.strip()}[k]
        vals = [norm(x) for x in vals if x and norm(x)]
        if k == "isbn" and len(vals) != len([x for x in (v if isinstance(v, list) else [v]) if x]):
            raise LedgerError("an ISBN in the entry is not a valid ISBN-10 or ISBN-13 (checksum)")
        if vals:
            out_ids[k] = list(dict.fromkeys(vals))
    meta = dict(e.get("meta") or {})
    if "authors" in meta:
        meta["authors"] = [_family(a) for a in meta["authors"] if _family(a)["family"]]
    if meta.get("year") not in (None, ""):
        y = str(meta["year"]).strip()
        if not re.fullmatch(r"\d{4}", y):
            raise LedgerError(f"year must be four digits, got {y!r}")
        meta["year"] = y
    out = {"key": (e.get("key") or "").strip(), "ids": out_ids,
           "meta": {k: meta[k] for k in _META_FIELDS if meta.get(k) not in (None, "", [])},
           "meta_source": e.get("meta_source") or "manual",
           "retrieval": {k: v for k, v in (e.get("retrieval") or {}).items() if v not in (None, "")},
           "excerpts": [x for x in (e.get("excerpts") or []) if (x or {}).get("text")],
           "note": e.get("note") or ""}
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:\-]*", out["key"]):
        raise LedgerError(f"key must be letters, digits and _.:- (got {out['key']!r})")
    if not out_ids and not out["meta"].get("title"):
        raise LedgerError("an entry needs at least one identifier or a title")
    return out


@dataclass
class Ledger:
    path: str
    entries: dict = field(default_factory=dict)       # key -> entry (amendments applied)
    lines: int = 0
    head: str = ZERO
    problems: list = field(default_factory=list)       # chain or format problems found on load

    @classmethod
    def load(cls, path, strict=True):
        led = cls(str(path))
        p = Path(path)
        if not p.exists():
            return led
        raw = p.read_bytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            raise LedgerError(f"{path}: not UTF-8") from None
        if text and not text.endswith("\n"):
            led.problems.append(f"line {text.count(chr(10)) + 1}: the last line has no newline (cut off?)")
        prev = ZERO
        for n, line in enumerate(text.split("\n")[:-1] if text.endswith("\n") else text.split("\n"), 1):
            if not line.strip():
                led.problems.append(f"line {n}: blank line")
                continue
            try:
                rec = json.loads(line)
            except ValueError as e:
                led.problems.append(f"line {n}: not JSON ({e})")
                prev = _line_hash(line)
                continue
            if rec.get("seq") != n:
                led.problems.append(f"line {n}: seq is {rec.get('seq')!r}, expected {n} (a line removed or moved?)")
            if rec.get("prev") != prev:
                led.problems.append(f"line {n}: prev hash does not match line {n - 1} (edited or removed line)")
            try:
                led._apply(rec)
            except LedgerError as e:
                led.problems.append(f"line {n}: {e}")
            prev = _line_hash(line)
            led.lines = n
        led.head = prev
        if strict and led.problems:
            raise LedgerError(f"{path}: " + "; ".join(led.problems[:5]) +
                              (f" (and {len(led.problems) - 5} more)" if len(led.problems) > 5 else ""))
        return led

    def _apply(self, rec):
        op = rec.get("op")
        if op == "add":
            e = rec.get("entry") or {}
            k = e.get("key")
            if k in self.entries:
                raise LedgerError(f"key {k!r} added twice")
            self.entries[k] = e
        elif op == "amend":
            k = rec.get("key")
            if k not in self.entries:
                raise LedgerError(f"amends unknown key {k!r}")
            e = json.loads(json.dumps(self.entries[k]))
            for part in ("ids", "meta", "retrieval"):
                for f, v in (rec.get("set", {}).get(part) or {}).items():
                    if v in (None, "", []):
                        e[part].pop(f, None)
                    else:
                        e[part][f] = v
            e["excerpts"] = e.get("excerpts", []) + (rec.get("add_excerpts") or [])
            e.setdefault("amendments", []).append({"at": rec.get("at"), "reason": rec.get("reason")})
            self.entries[k] = e
        else:
            raise LedgerError(f"unknown op {op!r}")

    def _append(self, rec):
        if self.problems:
            raise LedgerError("the ledger has problems; run 'candor sources verify' before adding to it")
        rec = {"seq": self.lines + 1, "prev": self.head, "at": _now(), **rec}
        self._apply(rec)
        line = json.dumps(rec, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        with open(self.path, "a", encoding="utf-8", newline="\n") as f:
            f.write(line + "\n")
        self.lines += 1
        self.head = _line_hash(line)
        return rec

    def add(self, entry):
        e = clean_entry(entry)
        if e["key"] in self.entries:
            raise LedgerError(f"key {e['key']!r} is already in the ledger; use amend")
        for k, vals in e["ids"].items():
            if k == "report":                  # sections of one report series can share a number (NUREG-0800)
                continue
            for v in vals:
                other = self.find_id(k, v)
                if other:
                    raise LedgerError(f"{k} {v} is already recorded as {other!r}")
        return self._append({"op": "add", "entry": e})

    def amend(self, key, reason, ids=None, meta=None, retrieval=None, excerpts=None):
        if key not in self.entries:
            raise LedgerError(f"no entry {key!r}")
        if not (reason or "").strip():
            raise LedgerError("an amendment needs a reason")
        probe = clean_entry({**self.entries[key], "ids": {**self.entries[key]["ids"], **(ids or {})},
                             "meta": {**self.entries[key]["meta"], **(meta or {})}})
        return self._append({"op": "amend", "key": key, "reason": reason.strip(),
                             "set": {"ids": {k: probe["ids"].get(k, []) for k in (ids or {})},
                                     "meta": {k: probe["meta"].get(k, "") for k in (meta or {})},
                                     "retrieval": retrieval or {}},
                             "add_excerpts": [x for x in (excerpts or []) if x.get("text")]})

    # lookups
    def find_ids(self, kind, value):
        """Every key recording this identifier (only a report number can belong to more than one)."""
        n = {"doi": norm_doi, "report": norm_report, "isbn": norm_isbn, "arxiv": norm_arxiv, "url": norm_url}[kind]
        v = n(value)
        if not v:
            return []
        hits = [key for key, e in self.entries.items() if any(n(x) == v for x in e.get("ids", {}).get(kind, []))]
        if not hits and kind == "report":
            # A standard cited without its edition ('IEEE Std 603') matches the recorded edition
            # ('IEEE Std 603-1991'); a cited edition never matches another edition.
            ed = re.compile(r"[\-:\s]\d{4}$")
            hits = [key for key, e in self.entries.items() for x in e.get("ids", {}).get("report", [])
                    if ed.search(x.strip()) and n(ed.sub("", x.strip())) == v and not ed.search(value.strip())]
            hits = list(dict.fromkeys(hits))
        return hits

    def find_id(self, kind, value):
        keys = self.find_ids(kind, value)
        return keys[0] if keys else None

    def report_prefixes(self):
        return {report_prefix(x) for e in self.entries.values() for x in e.get("ids", {}).get("report", [])} - {""}

    @staticmethod
    def _same_author(recorded, cited):
        """'Commission' as cited matches 'U.S. Nuclear Regulatory Commission' as recorded: a citation in the
        text often gives only the last word of an organisation (or of a family name with particles)."""
        r, c = fold(recorded), fold(cited)
        return bool(c) and (r == c or (" " not in c and r.split()[-1:] == [c]) or r.endswith(" " + c))

    def by_author_year(self, family, year):
        return [k for k, e in self.entries.items()
                if e.get("meta", {}).get("authors") and self._same_author(e["meta"]["authors"][0]["family"], family)
                and e["meta"].get("year") == year]

    def by_author(self, family):
        return [k for k, e in self.entries.items()
                if e.get("meta", {}).get("authors") and self._same_author(e["meta"]["authors"][0]["family"], family)]

    def verify(self, check_files=True):
        """Every problem in the chain, the entries and the recorded files, as text lines."""
        out = list(self.problems)
        seen = {}
        for key, e in self.entries.items():
            for kind, vals in e.get("ids", {}).items():
                for v in vals:
                    nk = (kind, {"doi": norm_doi, "report": norm_report, "isbn": norm_isbn,
                                 "arxiv": norm_arxiv, "url": norm_url}[kind](v))
                    if nk in seen and seen[nk] != key and kind != "report":
                        out.append(f"{kind} {v} is recorded under two keys: {seen[nk]} and {key}")
                    seen[nk] = key
            if not check_files:
                continue
            r = e.get("retrieval", {})
            for pf, hf in (("file_path", "file_sha256"), ("text_path", "text_sha256")):
                if r.get(pf) and r.get(hf):
                    p = self._resolve(r[pf])
                    if not p.exists():
                        out.append(f"{key}: recorded file {r[pf]} is not there (hash cannot be checked)")
                    elif sha256_file(p) != r[hf]:
                        out.append(f"{key}: {r[pf]} no longer has the recorded SHA-256 (the file changed)")
        return out

    def _resolve(self, p):
        p = Path(p)
        return p if p.is_absolute() else Path(self.path).resolve().parent / p

    def texts_for(self, key):
        """The recorded excerpts and the recorded text file (only if its hash still matches)."""
        e = self.entries[key]
        texts = [x["text"] for x in e.get("excerpts", []) if x.get("text")]
        r = e.get("retrieval", {})
        if r.get("text_path") and r.get("text_sha256"):
            p = self._resolve(r["text_path"])
            if p.exists() and sha256_file(p) == r["text_sha256"]:
                texts.append(p.read_text(encoding="utf-8-sig", errors="replace"))
        return texts


def _now():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def is_read(e):
    return bool((e.get("retrieval") or {}).get("file_sha256"))


def retrieval_from_file(path, how="", text_path="", relative_to=None):
    """Hash a file that was read (and optionally a text extraction of it, used for quote checks)."""
    r = {"how": how, "file_sha256": sha256_file(path), "file_bytes": Path(path).stat().st_size,
         "file_path": _rel(path, relative_to), "read_at": _now()}
    if text_path:
        r["text_sha256"] = sha256_file(text_path)
        r["text_path"] = _rel(text_path, relative_to)
    return r


def _rel(p, base):
    p = Path(p).resolve()
    if base:
        try:
            return str(p.relative_to(Path(base).resolve().parent))
        except ValueError:
            pass
    return str(p)


# ---------------------------------------------------------------- DOI registry (opt-in network)
def _fetch_csl(doi, timeout=20):
    url = "https://doi.org/" + urllib.parse.quote(norm_doi(doi), safe="/:;()._-")
    req = urllib.request.Request(url, headers={"accept": "application/vnd.citationstyles.csl+json",
                                               "user-agent": "candor-sources/1"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def resolve_doi(doi, fetch=None):
    """Metadata as the registry (Crossref or DataCite, through doi.org) holds it, never as remembered."""
    csl = (fetch or _fetch_csl)(doi)
    year = ""
    for k in ("issued", "published-print", "published-online", "created"):
        parts = ((csl.get(k) or {}).get("date-parts") or [[None]])[0]
        if parts and parts[0]:
            year = str(parts[0])
            break
    title = csl.get("title")
    title = title[0] if isinstance(title, list) and title else (title or "")
    cont = csl.get("container-title")
    cont = cont[0] if isinstance(cont, list) and cont else (cont or "")
    meta = {"title": " ".join(str(title).split()), "year": year, "container": cont,
            "volume": str(csl.get("volume") or ""), "issue": str(csl.get("issue") or ""),
            "pages": str(csl.get("page") or ""), "publisher": csl.get("publisher") or "",
            "type": csl.get("type") or "",
            "authors": [_family(a) for a in (csl.get("author") or [])]}
    return {k: v for k, v in meta.items() if v not in ("", [], None)}


# ---------------------------------------------------------------- reading citations out of text
_DOI_RE = re.compile(r"(?:https?://(?:dx\.)?doi\.org/|\bdoi:\s*)?\b(10\.\d{4,9}/[^\s\"<>{}\\]+)", re.I)
_ARXIV_RE = re.compile(r"\barXiv:\s*(\d{4}\.\d{4,5}(?:v\d+)?|[a-z\-]+(?:\.[A-Z]{2})?/\d{7}(?:v\d+)?)", re.I)
_ISBN_RE = re.compile(r"\bISBN(?:-1[03])?:?\s*((?:97[89][\s\-]?)?\d[\d\s\-]{7,15}[\dXx])\b")
_URL_RE = re.compile(r"https?://[^\s\"<>{}\\]+")
_YEAR = r"(?:1[5-9]\d\d|20\d\d)"
_SERIES = None


def report_series():
    global _SERIES
    if _SERIES is None:
        try:
            _SERIES = json.loads((DATA / "report_series.json").read_text(encoding="utf-8"))["prefixes"]
        except (OSError, ValueError, KeyError):
            _SERIES = []
    return _SERIES


def _report_re(prefixes):
    if not prefixes:
        return None
    alts = "|".join(sorted((re.escape(p).replace("/", r"\s*/\s*") for p in prefixes), key=len, reverse=True))
    return re.compile(r"(?<![A-Za-z/])(?P<r>(?:" + alts + r")(?:\s*/\s*[A-Z]{1,4})*[\s\-]?(?:[A-Z]{1,3}[\-\s])?"
                      r"\d[\dA-Z]*(?:[\-/.]\d[\dA-Z]*)*)(?![\w])")


def detex(text):
    """Enough of LaTeX removed to read citations: \\mbox{..}, \\allowbreak, \\href, \\url, \\emph."""
    t = re.sub(r"\\allowbreak\s*", "", text)
    t = re.sub(r"\\-", "", t)
    t = re.sub(r"\\href\{([^{}]*)\}\{([^{}]*)\}", r"\1 \2", t)
    for _ in range(3):
        t = re.sub(r"\\(?:mbox|url|emph|textit|textbf|textsc|textup|nolinkurl|path)\{([^{}]*)\}", r"\1", t)
    t = t.replace("~", " ").replace("\\&", "&").replace("\\%", "%").replace("\\_", "_")
    t = re.sub(r"``|''", '"', t)
    return t


@dataclass
class Citation:
    text: str                      # the citation as found
    kind: str                      # doi, report, arxiv, isbn, url, author-year, cite-key, reference
    line: int
    label: str = NOT_CHECKED
    reason: str = ""
    key: str = ""                  # the ledger entry it was matched to
    in_references: bool = False


_REF_HEAD = re.compile(r"^\s*(?:#{1,6}\s*|\\(?:sub)*section\*?\{|\\chapter\*?\{|\*\*)?\s*(?:\d+(?:\.\d+)*\.?\s+)?"
                       r"(?:references|bibliography|works cited|literature cited|reference list)\s*(?:\*\*)?\}?\s*:?\s*"
                       r"(?:\\[A-Za-z]+\*?(?:\[[^\]]*\])?(?:\{[^{}]*\})*\s*)*$", re.I)   # '\section*{References}\small' too
_ANY_HEAD = re.compile(r"^\s*(?:#{1,6}\s+\S|\\(?:sub)*section\*?\{|\\chapter\*?\{|\\end\{document\})")


def split_references(text):
    """(body, [(line_no, entry_text)]): the reference list, if the text has one, as separate entries."""
    lines = text.split("\n")
    start = next((i for i, l in enumerate(lines) if _REF_HEAD.match(l) or "\\begin{thebibliography}" in l), None)
    if start is None:
        return text, []
    end = next((j for j in range(start + 1, len(lines)) if _ANY_HEAD.match(lines[j])
                or "\\end{thebibliography}" in lines[j]), len(lines))
    body = "\n".join(lines[:start] + [""] * (end - start) + lines[end:])
    block = lines[start + 1:end]
    entries, cur, cur_line = [], [], None
    item = re.compile(r"^\s*(?:\\item\b|\\bibitem(?:\[[^\]]*\])?\{[^}]*\}|[-*\u2022]\s+|\[\d+\]\s*|\d+[.)]\s+)")
    items = any(item.match(l) for l in block)
    paragraphs = not items and any(not l.strip() for l in block) and sum(1 for l in block if l.strip()) > 1

    def flush():
        if cur and " ".join(cur).strip():
            entries.append((cur_line, " ".join(x.strip() for x in cur)))

    for i, l in enumerate(block, start + 2):
        st = l.strip()
        if not st or re.match(r"\\(?:begin|end|small|footnotesize|normalsize|raggedright|setlength|vspace|noindent)\b", st):
            flush(); cur, cur_line = [], None
            continue
        m = item.match(l)
        if items:
            # In a list, an entry starts at an item marker and runs until a blank line or the list ends.
            # Lines outside any item ("External:", "Programme records:") are group labels, not references.
            if m:
                flush(); cur, cur_line = [], i
                cur.append(l[m.end():])
            elif cur_line is not None:
                cur.append(l)
            continue
        if not paragraphs and cur and not l[:1].isspace() and not cur[-1].rstrip().endswith(("-", ",")):
            flush(); cur, cur_line = [], None
        if cur_line is None:
            cur_line = i
        cur.append(l)
    flush()
    return body, entries


def _ids_in(s, prefixes):
    found = []
    for m in _DOI_RE.finditer(s):
        found.append(("doi", norm_doi(m.group(1)), m.group(0)))
    for m in _ARXIV_RE.finditer(s):
        found.append(("arxiv", norm_arxiv(m.group(1)), m.group(0)))
    for m in _ISBN_RE.finditer(s):
        n = norm_isbn(m.group(1))
        found.append(("isbn", n, m.group(0)) if n else ("isbn-invalid", m.group(1), m.group(0)))
    rr = _report_re(prefixes)
    if rr:
        stripped = _DOI_RE.sub(" ", _URL_RE.sub(" ", s))
        for m in rr.finditer(stripped):
            found.append(("report", m.group("r").strip(), m.group("r").strip()))
    doi_spans = " ".join(m.group(0) for m in _DOI_RE.finditer(s))
    for m in _URL_RE.finditer(s):
        if "doi.org/" in m.group(0).lower() or m.group(0) in doi_spans:
            continue
        found.append(("url", m.group(0).rstrip(".,;)"), m.group(0)))
    return found


_NAME = r"(?:(?:van|von|de|der|den|du|da|di|del|le|la|al|el|ten|ter)\s+)*[^\W\d_](?:[^\W\d_]|['\u2019\-](?=[^\W\d_]))*"
_NOT_NAMES = {fold(w) for w in (
    "In On At By For From With Since Until During After Before As Table Tables Figure Figures Fig Eq Eqs Equation "
    "Section Sections Chapter Appendix Version Versions Phase Part Note Notes Item Items Step Steps Run Runs Test Tests "
    "January February March April May June July August September October November December Jan Feb Mar Apr Jun Jul "
    "Aug Sep Sept Oct Nov Dec Spring Summer Autumn Fall Winter The A An This That These Those See Cf Also And Or But "
    "Published Released Revised Updated Accessed Retrieved Copyright Ref Refs Vol No Pp Page Pages Model Models Paper "
    "Record Records Report Reports Dataset Data Year Years Edition Issue Volume Total Since").split()}
_AUTH = rf"(?P<a1>{_NAME})(?:\s+(?:et\s+al\.?|(?:and|&)\s+(?P<a2>{_NAME})))?"
_NARR = re.compile(_AUTH + rf"\s*\((?P<y>{_YEAR})(?P<s>[a-z])?(?:,\s*(?:p|pp)\.?\s*[\w\-\u2013]+)?\)")
_PAREN = re.compile(rf"\(([^()]*?\b{_YEAR}[a-z]?\b[^()]*)\)")
_PART = re.compile(rf"^\s*(?:(?:see|e\.g\.|cf\.|also|i\.e\.)[,\s]+)*{_AUTH}\s*,?\s+(?P<y>{_YEAR})(?P<s>[a-z])?"
                   r"(?:\s*,\s*(?:p|pp|ch|sec|table|fig)\.?\s*[\w\-\u2013.]+)?\s*$", re.I)
_CITEKEY = re.compile(r"\\(?:cite|citep|citet|citealp|citeauthor|citeyear|parencite|textcite|autocite)\*?(?:\[[^\]]*\])*\{([^}]*)\}")


def _is_name(w):
    return bool(w) and w[0].isupper() and fold(w) not in _NOT_NAMES and len(fold(w)) > 1


def _author_years(sentence):
    out, taken = [], []
    for m in _NARR.finditer(sentence):
        if _is_name(m.group("a1").split()[-1]) and (not m.group("a2") or _is_name(m.group("a2").split()[-1])):
            out.append((m.group(0), m.group("a1"), m.group("a2"), m.group("y"), m.group("s")))
            taken.append(m.span())
    for m in _PAREN.finditer(sentence):
        if any(a <= m.start() < b for a, b in taken):
            continue
        for part in m.group(1).split(";"):
            pm = _PART.match(part)
            if pm and _is_name(pm.group("a1").split()[-1]) and (not pm.group("a2") or _is_name(pm.group("a2").split()[-1])):
                out.append((part.strip(), pm.group("a1"), pm.group("a2"), pm.group("y"), pm.group("s")))
    return out


def _sentences(body):
    """(line_no, sentence) pairs; a sentence never spans a blank line."""
    out = []
    for i, line in enumerate(body.split("\n"), 1):
        if line.strip():
            parts = re.split(r"(?<=[.!?])\s+(?=[A-Z\"\u201c])", line)
            merged = []
            for p in parts:                     # never split after 'et al.', 'e.g.', 'Fig.', an initial and the like
                if merged and re.search(r"(?:\bet al|\be\.g|\bi\.e|\bcf|\bvs|\bFig|\bFigs|\bEq|\bEqs|\bNo|\bVol|\bpp?|"
                                        r"\bch|\bSec|\bRef|\bRefs|\bDr|\bProf|\bSt|\bJr|\bSr|\b[A-Z])\.$", merged[-1]):
                    merged[-1] += " " + p
                else:
                    merged.append(p)
            for s in merged:
                if s.strip():
                    out.append((i, s))
    return out


# ---------------------------------------------------------------- matching
_STOP = {"the", "and", "for", "with", "from", "into", "onto", "over", "under", "their", "this", "that", "what",
         "when", "where", "which", "while", "about", "between", "through", "using", "based", "study", "some", "vers"}


_GENERIC = {"report", "reports", "series", "technical", "note", "notes", "paper", "papers", "thesis", "dissertation",
            "memorandum", "document", "publication", "proceedings", "conference", "journal", "volume", "edition",
            "test", "data", "dataset", "version", "revision", "draft", "final", "interim", "progress"}


def _sig_words(s):
    return {w for w in fold(s).split() if len(w) >= 4 and w not in _STOP and not w.isdigit()}


def _title_agrees(e, ref_text):
    """None if no title to compare; else True/False. A title of fewer than three significant words is
    not compared, because a short title can sit inside an unrelated reference by chance."""
    titles = [e["meta"]["title"]] if e["meta"].get("title") else []
    titles += list(e["meta"].get("alt_titles") or [])
    sets = [w for w in (_sig_words(t) for t in titles) if len(w) >= 3]
    if not sets:
        return None
    # A reference that gives no title ("Ferraro, G. (1966). Test series report TSTR 3113.") is not a
    # wrong title: compare only when the reference has a title to compare. In author-year style the
    # title is the sentence after "(year)."; a quoted title counts too; otherwise the reference must
    # carry at least six significant words before its words are compared at all.
    seg = re.search(rf"\({_YEAR}[a-z]?(?:,[^()]*)?\)\.?\s*(.+?)(?:\.(?:\s|$)|$)", ref_text) or \
        re.search(r"[\"“‘']([^\"”’']{12,})[\"”’']", ref_text)
    have = _sig_words(ref_text)
    if seg:
        t = seg.group(1)
        t = _DOI_RE.sub(" ", t)
        t = re.sub(r"\b[A-Z]{2,}(?:/[A-Z]+)*(?:[\s\-][A-Z]{1,3})?[\s\-]?\d[\w\-/.:]*", " ", t)   # report numbers
        if len(_sig_words(t) - _GENERIC) < 3:
            return None
    elif len(have) < 6:
        return None
    return any(len(w & have) / len(w) >= 0.5 for w in sets)


def _title_ratio(e, ref_text):
    w = _sig_words(e["meta"].get("title", ""))
    return len(w & _sig_words(ref_text)) / len(w) if w else 0.0


def _title_strong(e, ref_text):
    """For references with no author-year form (standards, regulations): the recorded title, of four or
    more significant words, appears almost whole in the reference."""
    w = _sig_words(e["meta"].get("title", ""))
    return len(w) >= 4 and len(w & _sig_words(ref_text)) / len(w) >= 0.8


def _first_author(ref):
    """The first author's family name, or '' when the code cannot tell (then it is not compared).
    'Hartwell, B., and Novak, D.R. (2016)' -> 'Hartwell'; 'U.S. Nuclear Regulatory Commission (2007)' -> the
    whole name; 'B. Hartwell, D. Novak, ...' -> 'Hartwell'; 'ISO 5725-2:2025. ...' -> ''."""
    s = re.sub(r"^\W+", "", ref)
    m = re.match(rf"(.+?)\s*\((?:{_YEAR}[a-z]?|n\.\s?d\.)(?:,[^()]*)?\)", s)
    cut = m.group(1) if m else s
    fam = cut.split(",")[0].strip().rstrip(".").strip() if "," in cut else (cut.strip().rstrip(".") if m else "")
    fam = re.sub(r"\s+(?:et\s+al\.?|and|&)$", "", fam).strip()
    ini = r"[A-Z]\.(?:-?[A-Z]\.)*"
    first = re.split(r"\s+(?:and|&)\s+", fam)[0]
    if re.fullmatch(rf"(?:{ini}\s+)+[^\W\d_][\w'\u2019\-]*", first):    # IEEE: 'B. Hartwell and D. Novak'
        fam = first.split()[-1]
    toks = fam.split()
    if len(toks) > 1 and all(re.fullmatch(r"[A-Z]{1,3}", t) for t in toks[1:]):   # Vancouver: 'Hartwell B'
        fam = toks[0]
    if not fam or re.search(r"\d", fam) or len(fam.split()) > 6 or not fam[0].isalpha():
        return ""
    return fam


def _ref_year(ref, ids):
    s = ref
    for _, _, raw in ids:
        s = s.replace(raw, " ")
    m = re.search(rf"\(({_YEAR})[a-z]?\)", s) or re.search(rf"(?<![\d.\-/]){_YEAR}(?=[a-z]?(?![\d\-/]))", s)
    return (m.group(1) if m.lastindex else m.group(0)) if m else ""


def check_reference(led, ref, line, require_read=False):
    prefixes = set(report_series()) | led.report_prefixes()
    ids = _ids_in(ref, prefixes)
    c = Citation(ref if len(ref) <= 160 else ref[:157] + "...", "reference", line, in_references=True)
    matched = []                                       # (identifier text, set of keys recording it)
    for kind, val, raw in ids:
        if kind == "isbn-invalid":
            c.label, c.reason = CONTRADICTED, f"ISBN {raw.strip()} fails its checksum (a mistyped or invented number)"
            return c
        ks = led.find_ids(kind, val)
        if ks:
            matched.append((f"{kind} {val}", set(ks)))
    unknown = [(kind, val) for kind, val, _ in ids if not led.find_ids(kind, val) and kind != "url"]
    fam, year = _first_author(ref), _ref_year(ref, ids)
    keys = {}
    if matched:
        common = set.intersection(*(ks for _, ks in matched))
        if not common:
            c.label, c.reason = CONTRADICTED, "its identifiers belong to different recorded sources: " + \
                "; ".join(f"{t} ({', '.join(sorted(ks))})" for t, ks in matched)
            return c
        if len(common) > 1:                            # a shared report number: tell the sections apart
            fits = [k for k in sorted(common) if (not year or led.entries[k]["meta"].get("year") in (None, year))
                    and _title_agrees(led.entries[k], ref) is True]
            if len(fits) != 1:
                c.label, c.reason = NOT_CHECKED, "several recorded sources share " + \
                    ", ".join(t for t, _ in matched) + f": {', '.join(sorted(common))}"
                return c
            common = set(fits)
        keys = {next(iter(common)): [t for t, _ in matched]}
    if keys:
        key = next(iter(keys))
    else:
        cands = led.by_author_year(fam, year) if fam and year else []
        if unknown:
            # One recorded work with this first author, year and title, but another identifier of a kind it
            # has: the reference names a known work with a wrong identifier, which is a contradiction. Anything
            # less certain (no title to compare, several works) stays unsupported, with the candidates named.
            same = [k for k in cands if _title_agrees(led.entries[k], ref) is True
                    and any(kind in led.entries[k]["ids"] for kind, _ in unknown)]
            if len(same) == 1:
                e = led.entries[same[0]]
                c.key = same[0]
                c.label, c.reason = CONTRADICTED, f"{same[0]}: " + "; ".join(
                    f"{kind} {val} is not the recorded {kind} ({', '.join(e['ids'][kind])})"
                    for kind, val in unknown if kind in e["ids"])
                return c
            c.label, c.reason = UNSUPPORTED, "not in the ledger: " + ", ".join(f"{k} {v}" for k, v in unknown)
            if cands:
                c.reason += f" (the ledger has {', '.join(cands)} by {fam} {year} under other identifiers)"
            return c
        if not cands:
            by_title = [k for k, e in led.entries.items() if _title_strong(e, ref)]
            cands = by_title if len(by_title) == 1 else []
        if not cands:
            others = led.by_author(fam) if fam else []
            c.label = UNSUPPORTED
            c.reason = "no recorded source with this first author and year" + \
                (f" (recorded by {fam}: " + ", ".join(f"{k} {led.entries[k]['meta'].get('year', '?')}" for k in others) + ")"
                 if others else "")
            return c
        if len(cands) > 1:
            fits = [k for k in cands if _title_agrees(led.entries[k], ref)]
            if len(fits) != 1:
                c.label, c.reason = NOT_CHECKED, f"several recorded sources by {fam} {year}: {', '.join(cands)}"
                return c
            cands = fits
        key = cands[0]
    e = led.entries[key]
    c.key = key
    problems = []
    for kind, val in unknown:
        if kind in e["ids"]:
            problems.append(f"{kind} {val} is not the recorded {kind} ({', '.join(e['ids'][kind])})")
    if e["meta"].get("year") and year and year != e["meta"]["year"]:
        problems.append(f"year {year}, ledger has {e['meta']['year']}")
    if e["meta"].get("authors") and fam and not Ledger._same_author(e["meta"]["authors"][0]["family"], fam):
        problems.append(f"first author {fam}, ledger has {e['meta']['authors'][0]['family']}")
    t = _title_agrees(e, ref)
    if t is False:
        problems.append(f"title words do not match the recorded title {e['meta']['title']!r}")
    elif matched:
        # Works that share an identifier (sections of one report): the title must not fit another one better.
        rivals = set().union(*(ks for _, ks in matched)) - {key}
        mine = _title_ratio(e, ref)
        better = [k for k in sorted(rivals) if _title_ratio(led.entries[k], ref) >= max(0.8, mine + 0.2)]
        if better:
            problems.append(f"the title is that of {better[0]} ({led.entries[better[0]]['meta'].get('title', '')!r})")
    if problems:
        c.label, c.reason = CONTRADICTED, f"{key}: " + "; ".join(problems)
    elif not is_read(e):
        c.label, c.reason = NOT_READ, f"{key} is recorded with metadata only (no file hash): not recorded as read"
    else:
        checked = [x for x, ok in (("identifier", bool(keys)), ("year", bool(year and e['meta'].get('year'))),
                                   ("first author", bool(fam and e['meta'].get('authors'))), ("title", t is True)) if ok]
        c.label, c.reason = VERIFIED, f"{key}: agrees on " + (", ".join(checked) or "nothing it could compare")
        if not checked or checked == ["identifier"] and not year and not fam:
            c.label, c.reason = VERIFIED, f"{key}: identifier recorded and read (no other detail to compare)"
    return c


def check_text(led, text, latex=None, require_read=False):
    """Every citation in the text, each with a label. A reference list, when the text has one, is
    checked entry by entry; citations in the body are matched by identifier, citation key or
    author and year; quotes in a sentence that cites one recorded source are looked for in it."""
    if latex is None:
        latex = "\\begin{document}" in text or "\\section" in text or "\\cite{" in text
    if latex:
        if "\\begin{document}" in text:          # the preamble (running heads, PDF metadata) is not the work's text
            pre, _, rest = text.partition("\\begin{document}")
            text = "\n" * pre.count("\n") + rest
        text = detex(text)
    body, refs = split_references(text)
    out = [check_reference(led, r, n, require_read) for n, r in refs]
    prefixes = set(report_series()) | led.report_prefixes()
    for n, s in _sentences(body):
        first = len(out)
        cites_here = []
        for kind, val, raw in _ids_in(s, prefixes):
            if kind == "url" and not led.find_id("url", val):
                continue                                           # a link is not a citation unless recorded
            c = Citation(raw.strip(), kind, n)
            if kind == "isbn-invalid":
                c.label, c.reason = CONTRADICTED, "fails the ISBN checksum"
            else:
                ks = led.find_ids(kind, val)
                k = ks[0] if len(ks) == 1 else None
                if not ks:
                    c.label, c.reason = UNSUPPORTED, f"{kind} {val} is not in the ledger"
                elif len(ks) > 1:
                    c.reason = f"several recorded sources share {kind} {val}: {', '.join(ks)}"
                else:
                    c.key = k
                    c.label, c.reason = (VERIFIED, f"{k}: recorded and read") if is_read(led.entries[k]) else \
                        (NOT_READ, f"{k} is recorded with metadata only")
            out.append(c)
            cites_here.append(c)
        if latex:
            for m in _CITEKEY.finditer(s):
                for key in (x.strip() for x in m.group(1).split(",") if x.strip()):
                    c = Citation(key, "cite-key", n)
                    if key not in led.entries:
                        c.label, c.reason = UNSUPPORTED, f"citation key {key} is not in the ledger"
                    else:
                        c.key = key
                        c.label, c.reason = (VERIFIED, f"{key}: recorded and read") if is_read(led.entries[key]) \
                            else (NOT_READ, f"{key} is recorded with metadata only")
                    out.append(c)
                    cites_here.append(c)
        for raw, a1, a2, y, suf in _author_years(s):
            fam = a1.split()[-1] if not re.search(r"\b(?:van|von|de|der|den|du|da|di|del|le|la|al|el|ten|ter)\s", a1) else a1
            c = Citation(raw.strip(), "author-year", n)
            cands = led.by_author_year(fam, y) or (led.by_author_year(a1, y) if a1 != fam else [])
            if a2 and cands and all(len(led.entries[k]["meta"]["authors"]) > 1 for k in cands):
                cands = [k for k in cands if len(led.entries[k]["meta"]["authors"]) > 1
                         and fold(led.entries[k]["meta"]["authors"][1]["family"]) == fold(a2.split()[-1])] or \
                        [k for k in cands if any(fold(a["family"]) == fold(a2.split()[-1])
                                                 for a in led.entries[k]["meta"]["authors"])]
                if not cands:
                    c.label, c.reason = CONTRADICTED, f"the recorded {fam} {y} does not list {a2} as an author"
                    out.append(c)
                    continue
            if not cands:
                others = led.by_author(fam)
                c.label = UNSUPPORTED
                c.reason = f"no recorded source by {fam} in {y}" + \
                    (" (recorded by this author: " + ", ".join(f"{k} {led.entries[k]['meta'].get('year', '?')}"
                                                              for k in others) + ")" if others else "")
            elif len(cands) > 1:
                c.label, c.reason = NOT_CHECKED, f"several recorded sources by {fam} {y}: {', '.join(cands)}"
            else:
                c.key = cands[0]
                c.label, c.reason = (VERIFIED, f"{c.key}: recorded and read") if is_read(led.entries[c.key]) else \
                    (NOT_READ, f"{c.key} is recorded with metadata only")
            out.append(c)
            cites_here.append(c)
        quotes = [q for q in _QUOTE.findall(s)]
        if quotes:
            keys = {c.key for c in cites_here if c.key}
            for q in quotes:
                c = Citation(f'"{q}"', "quote", n)
                if len(keys) != 1:
                    c.reason = ("no recorded source is cited in the sentence" if not keys else
                                "the sentence cites several sources, so the code cannot tell which one is quoted")
                else:
                    k = next(iter(keys))
                    texts = led.texts_for(k)
                    c.key = k
                    if not texts:
                        c.reason = f"{k} has no recorded excerpt or text file to look in"
                    elif _quote_present(q, texts):
                        c.reason = (f"the quoted words appear in the recorded text of {k}; a match cannot show "
                                    "the quote keeps their meaning, so it gets no verdict")
                    else:
                        c.label, c.reason = UNSUPPORTED, f"quoted passage not found in the recorded text of {k}"
                out.append(c)
        # citations in the order they appear in the sentence (numbered styles number them in that order)
        here = out[first:]
        pos = lambda c: (s.find(c.text.strip('"')) if s.find(c.text.strip('"')) >= 0 else len(s))
        out[first:] = sorted(here, key=pos)
    return out


def blocking(cites, require_read=False):
    bad = {CONTRADICTED, UNSUPPORTED} | ({NOT_READ} if require_read else set())
    return [c for c in cites if c.label in bad]


def summary(cites):
    n = {lab: sum(c.label == lab for c in cites) for lab in LABELS}
    return (f"{len(cites)} citation(s) and quote(s): {n[VERIFIED]} verified (a recorded, read source; every detail "
            f"compared agrees), {n[CONTRADICTED]} contradicted, {n[UNSUPPORTED]} unsupported (not in the ledger), "
            f"{n[NOT_READ]} not read (metadata only), {n[NOT_CHECKED]} not checked (no verdict, not a pass)")


# ---------------------------------------------------------------- calibration with planted fakes
def format_reference(e):
    """A plain reference line for an entry, in a common author-year style."""
    m = e["meta"]
    au = m.get("authors") or []
    names = ", ".join(f"{a['family']}, {a['given']}".rstrip(", ") for a in au[:3]) + (", et al." if len(au) > 3 else "")
    parts = [f"{names or 'Anon.'} ({m.get('year', 'n.d.')}). {m.get('title', '')}."]
    if m.get("container"):
        parts.append(f"{m['container']}" + (f" {m['volume']}" if m.get("volume") else "") +
                     (f", {m['pages']}" if m.get("pages") else "") + ".")
    for k in ("report", "isbn", "arxiv"):
        for v in e["ids"].get(k, [])[:1]:
            parts.append({"report": v, "isbn": f"ISBN {v}", "arxiv": f"arXiv:{v}"}[k] + ".")
    for v in e["ids"].get("doi", [])[:1]:
        parts.append(f"doi:{v}")
    return " ".join(parts)


_FAKE_SURNAMES = ["Hartley", "Okafor", "Lindqvist", "Moreau", "Tanaka", "Ivanova", "Castellano", "Brennan",
                  "Nakamura", "Feldman", "Osei", "Kowalczyk", "Haddad", "Sorensen", "Delgado", "Whitcombe"]


def plant(led, seed=0, per_entry=1):
    """Faithful references from the ledger, plus fakes made by changing one detail of a faithful one
    (an invented DOI, a year moved, another first author, a report number off by one, an invented
    author-year). Returns [(reference_text, is_fake, how)]."""
    rng = random.Random(seed)
    out = []
    keys = sorted(led.entries)
    for k in keys:
        e = led.entries[k]
        good = format_reference(e)
        out.append((good, False, "faithful"))
        for _ in range(per_entry):
            m = e["meta"]
            ways = []
            if e["ids"].get("doi"):
                d = e["ids"]["doi"][0]
                pre, suf = d.split("/", 1)
                ways.append(("invented DOI", good.replace(f"doi:{d}", f"doi:{pre}/{suf[:-1]}{rng.choice('0123456789xq')}x")))
            if m.get("year"):
                y = int(m["year"]) + rng.choice([-3, -2, -1, 1, 2, 3])
                ways.append(("year moved", good.replace(f"({m['year']})", f"({y})", 1)))
            if m.get("authors"):
                fam = m["authors"][0]["family"]
                fake = rng.choice([s for s in _FAKE_SURNAMES if fold(s) != fold(fam)])
                ways.append(("first author swapped", good.replace(fam, fake, 1)))
            if e["ids"].get("report"):
                r = e["ids"]["report"][0]
                dm = list(re.finditer(r"\d", r))[-1]
                nd = str((int(dm.group(0)) + 1) % 10)
                ways.append(("report number off by one", good.replace(r, r[:dm.start()] + nd + r[dm.end():])))
            fam = rng.choice(_FAKE_SURNAMES)
            ways.append(("invented work", f"{fam}, A. ({rng.randint(1960, 2025)}). "
                                          f"{' '.join(rng.sample(['Flow', 'boiling', 'limits', 'heat', 'transfer', 'regimes', 'tubes', 'pressure', 'critical', 'study'], 5))}."))
            how, text = rng.choice(ways)
            if text != good:
                out.append((text, True, how))
    rng.shuffle(out)
    return out


def calibrate(led, seed=0, per_entry=1):
    """Catch rate on planted fakes and false-alarm rate on faithful references, with Wilson intervals."""
    from .harness import wilson
    rows = plant(led, seed, per_entry)
    caught = missed = alarms = clean = 0
    miss_list, alarm_list = [], []
    for text, fake, how in rows:
        c = check_reference(led, text, 0)
        flagged = c.label in (CONTRADICTED, UNSUPPORTED)
        if fake:
            caught += flagged
            missed += not flagged
            if not flagged:
                miss_list.append((how, text, c.label, c.reason))
        else:
            alarms += flagged
            clean += not flagged
            if flagged:
                alarm_list.append((text, c.label, c.reason))
    nf, nt = caught + missed, alarms + clean
    return {"fakes": nf, "caught": caught, "catch_rate_95ci": wilson(caught, nf) if nf else None,
            "faithful": nt, "false_alarms": alarms, "false_alarm_rate_95ci": wilson(alarms, nt) if nt else None,
            "missed": miss_list, "alarms": alarm_list, "seed": seed}

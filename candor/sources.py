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
    if a.startswith("{") and a.endswith("}"):           # '{National Academies of Sciences, Engineering, and Medicine}'
        return {"family": a[1:-1].strip(), "given": ""}
    if "," in a:
        fam, giv = a.split(",", 1)
        return {"family": fam.strip(), "given": giv.strip()}
    return {"family": a, "given": ""}


_ID_FIELDS = ("doi", "report", "isbn", "arxiv", "url")
_META_FIELDS = ("title", "alt_titles", "authors", "authors_partial", "year", "container", "volume", "issue", "pages",
                "publisher", "type")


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
           "meta_typed": sorted(e.get("meta_typed") or []),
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
            if not isinstance(rec, dict):
                led.problems.append(f"line {n}: not a ledger record (a JSON {type(rec).__name__})")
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
        # The chain shows an edit to any line but the last; the head file, written after every addition,
        # shows an edit, removal or addition at the end. A rewrite of both is not detectable from inside:
        # anchor the head elsewhere (a commit, a deposit) to guard against that.
        hp = Path(str(path) + ".head")
        if hp.exists():
            try:
                h = json.loads(hp.read_text(encoding="utf-8"))
                if h.get("lines") != led.lines or h.get("head") != led.head:
                    led.problems.append(f"the ledger does not match its head file ({hp.name}): it records "
                                        f"{h.get('lines')} line(s) ending {str(h.get('head'))[:12]}, the file has "
                                        f"{led.lines} ending {led.head[:12]} (a line at the end edited, removed or added)")
            except (ValueError, OSError, AttributeError):
                led.problems.append(f"the head file {hp.name} cannot be read")
        elif led.lines:
            led.problems.append(f"the head file {hp.name} is missing, so the last line cannot be checked")
        if strict and led.problems:
            raise LedgerError(f"{path}: " + "; ".join(led.problems[:5]) +
                              (f" (and {len(led.problems) - 5} more)" if len(led.problems) > 5 else ""))
        return led

    def _dup(self, key, ids):
        for kind, vals in (ids or {}).items():
            if kind == "report" or kind not in _ID_FIELDS:   # sections of one report series can share a number
                continue
            for v in vals if isinstance(vals, list) else [vals]:
                other = [k for k in self.find_ids(kind, v) if k != key]
                if other:
                    raise LedgerError(f"{kind} {v} is already recorded as {other[0]!r}")

    def _apply(self, rec):
        op = rec.get("op")
        if op == "add":
            e = rec.get("entry") or {}
            k = e.get("key")
            if k in self.entries:
                raise LedgerError(f"key {k!r} added twice")
            self._dup(k, e.get("ids"))
            self.entries[k] = e
        elif op == "amend":
            k = rec.get("key")
            if k not in self.entries:
                raise LedgerError(f"amends unknown key {k!r}")
            self._dup(k, (rec.get("set") or {}).get("ids"))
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
        hp = Path(self.path + ".head")
        tmp = hp.with_name(hp.name + ".tmp")
        tmp.write_text(json.dumps({"lines": self.lines, "head": self.head}) + "\n", encoding="utf-8")
        tmp.replace(hp)
        return rec

    def add(self, entry):
        e = clean_entry(entry)
        if e["key"] in self.entries:
            raise LedgerError(f"key {e['key']!r} is already in the ledger; use amend")
        self._dup(e["key"], e["ids"])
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
_DOI_RE = re.compile(r"(?:https?://(?:dx\.)?doi\.org/|\bdoi:\s*)?\b(10\.\d{4,9}/[^\s\"<>{}\\\u201c\u201d\u2018\u2019]+)", re.I)
_ARXIV_RE = re.compile(r"\barXiv:\s*(\d{4}\.\d{4,5}(?:v\d+)?|[a-z\-]+(?:\.[A-Z]{2})?/\d{7}(?:v\d+)?)", re.I)
_ISBN_RE = re.compile(r"\bISBN(?:-1[03])?:?\s*((?:97[89][\s\-]?)?\d[\d\s\-]{7,15}[\dXx])\b")
_URL_RE = re.compile(r"https?://[^\s\"<>{}\\\u201c\u201d\u2018\u2019]+")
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


_NOT_REPORT_AFTER = re.compile(r"\s*(?:million|billion|thousand|trillion|bn|mn|m|k|per|a\s+year)\b|[,.]\d", re.I)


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
    kind: str                      # doi, report, arxiv, isbn, url, author-year, cite-key, reference, quote, possible
    line: int
    label: str = NOT_CHECKED
    reason: str = ""
    key: str = ""                  # the ledger entry it was matched to
    in_references: bool = False


_REF_HEAD = re.compile(r"^\s*(?:#{1,6}\s*|\\(?:sub)*section\*?\{|\\chapter\*?\{|\*\*)?\s*(?:\d+(?:\.\d+)*\.?\s+)?"
                       r"(?:references|bibliography|works cited|literature cited|reference list|sources|"
                       r"works consulted|cited works)\s*(?:\*\*)?\}?\s*:?\s*"
                       r"(?:\\[A-Za-z]+\*?(?:\[[^\]]*\])?(?:\{[^{}]*\})*\s*)*$", re.I)   # '\section*{References}\small' too
_ANY_HEAD = re.compile(r"^\s*(?:#{1,6}\s+\S|\\(?:sub)*section\*?\{|\\chapter\*?\{|\\end\{document\})")
_ITEM = re.compile(r"^\s*(?:\\item\b|\\bibitem(?:\[[^\]]*\])?\{[^}]*\}|[-*\u2022]\s+|\[\d+\]\s*|\d+[.)]\s+)")
_LATEX_LINE = re.compile(r"\\(?:begin|end|small|footnotesize|normalsize|raggedright|setlength|vspace|noindent)\b")
_UPI = r"[^\W\d_]"                                       # any letter
_REF_START = re.compile(
    r"^\s*(?:"
    rf"(?:{_UPI}[\w'\u2019\-]*\s+){{0,3}}{_UPI}[\w'\u2019\-]*,\s+(?:{_UPI}\.|{_UPI}[\w'\u2019\-]+[,.])"   # Family, I. / Family, Given,
    rf"|(?:{_UPI}\.\s*(?:-\s*{_UPI}\.\s*)?){{1,3}}\s*{_UPI}[\w'\u2019\-]+\s*(?:,|and\b|&)"               # I. Family,
    rf"|(?:{_UPI}[\w'\u2019\-]+\s+){{1,4}}[A-Z]{{1,3}}[,.]"                                               # Family IN,
    rf"|[^\n]{{1,120}}?\((?:{_YEAR}[a-z]?|n\.\s?d\.|in press)[^)]*\)"                                    # anything (year)
    r")")


def _is_label(line):
    """A group label between reference lists ('External:', 'Programme records (on Zenodo):')."""
    st = line.strip()
    return st.endswith(":") or (len(st.split()) <= 8 and not re.search(_YEAR, st) and "(" not in st and "doi" not in st.lower())


def split_references(text):
    """(body, [(line_no, entry_text)]): the reference list, if the text has one, as separate entries.
    Lines of the reference section that are neither references nor group labels stay in the body."""
    lines = text.split("\n")
    start = next((i for i, l in enumerate(lines) if _REF_HEAD.match(l) or "\\begin{thebibliography}" in l), None)
    if start is None:
        return text, []
    end = next((j for j in range(start + 1, len(lines)) if _ANY_HEAD.match(lines[j])
                or "\\end{thebibliography}" in lines[j]), len(lines))
    used = set(range(start, end))                       # line indexes removed from the body
    block = list(range(start + 1, end))
    entries = []
    items = any(_ITEM.match(lines[i]) for i in block)
    if items:
        cur, cur_line, open_item = [], None, False
        for i in block:
            l = lines[i]
            st = l.strip()
            m = _ITEM.match(l)
            if m:
                if cur:
                    entries.append((cur_line, " ".join(cur)))
                cur, cur_line, open_item = [l[m.end():].strip()], i + 1, True
            elif not st or _LATEX_LINE.match(st):
                if cur:
                    entries.append((cur_line, " ".join(cur)))
                cur, cur_line, open_item = [], None, False
            elif open_item:
                cur.append(st)                          # a wrapped line of the open item
            elif not _is_label(l):
                used.discard(i)                         # prose after a list: back to the body, checked there
        if cur:
            entries.append((cur_line, " ".join(cur)))
    else:
        para = []

        def flush_para():
            if not para:
                return
            starts = [j for j, (i, l) in enumerate(para) if _REF_START.match(l)]
            every_line_dated = len(para) > 1 and all(re.search(_YEAR, l) for _, l in para)
            if len(starts) >= 2 or every_line_dated:
                # One reference per line (no blank lines between): split at each line that starts one.
                cuts = starts if len(starts) >= 2 else list(range(len(para)))
                if cuts[0] != 0:
                    cuts = [0] + cuts
                for a, b in zip(cuts, cuts[1:] + [len(para)]):
                    entries.append((para[a][0] + 1, " ".join(l.strip() for _, l in para[a:b])))
            else:
                if len(para) == 1 and _is_label(para[0][1]):
                    return
                entries.append((para[0][0] + 1, " ".join(l.strip() for _, l in para)))

        for i in block:
            st = lines[i].strip()
            if not st or _LATEX_LINE.match(st):
                flush_para()
                para = []
                continue
            para.append((i, lines[i]))
        flush_para()
    body = "\n".join(l if i not in used else "" for i, l in enumerate(lines))
    return body, entries


def _ids_in(s, prefixes):
    found = []
    for m in _DOI_RE.finditer(s):
        d = m.group(1)
        if "](" in d:                                      # a Markdown link [doi](url): the link text only
            d = d.split("](", 1)[0]
        if "]" in d and "[" not in d:
            d = d.split("]", 1)[0]
        found.append(("doi", norm_doi(d), m.group(0)))
    for m in _ARXIV_RE.finditer(s):
        found.append(("arxiv", norm_arxiv(m.group(1)), m.group(0)))
    for m in _ISBN_RE.finditer(s):
        n = norm_isbn(m.group(1))
        found.append(("isbn", n, m.group(0)) if n else ("isbn-invalid", m.group(1), m.group(0)))
    rr = _report_re(prefixes)
    if rr:
        stripped = _DOI_RE.sub(lambda m: " " * len(m.group(0)), _URL_RE.sub(lambda m: " " * len(m.group(0)), s))
        for m in rr.finditer(stripped):
            r = m.group("r").strip()
            if _NOT_REPORT_AFTER.match(stripped, m.end()):
                continue                                   # 'EUR 300 million', 'EUR 1,200': money, not a report
            if re.fullmatch(rf"[A-Za-z/ ]+[\s\-]?{_YEAR}", r) and re.match(r"\s+[A-Z]", stripped[m.end():]):
                continue                                   # 'ASME 2016 International ...': a year, not a number
            found.append(("report", r, r))
    doi_spans = " ".join(m.group(0) for m in _DOI_RE.finditer(s))
    for m in _URL_RE.finditer(s):
        if "doi.org/" in m.group(0).lower() or m.group(0) in doi_spans:
            continue
        found.append(("url", m.group(0).rstrip(".,;)]"), m.group(0)))
    return found


_PARTICLES = "van|von|de|der|den|du|da|di|del|le|la|al|el|ten|ter|dos|das|bin|ibn"
_NAME = rf"(?:\b(?:{_PARTICLES})\s+)*[^\W\d_](?:[^\W\d_]|['\u2019\-](?=[^\W\d_]))*"
_CAPW = r"[^\W\d_a-z](?:[^\W\d_]|['\u2019\-](?=[^\W\d_]))*"
_NAMEW = rf"{_NAME}(?:\s+(?:of\s+|the\s+|and\s+|for\s+)?{_CAPW}){{0,5}}"     # inside brackets: several words
_NOT_NAMES = {fold(w) for w in (
    "In On At By For From With Since Until During After Before As Table Tables Figure Figures Fig Eq Eqs Equation "
    "Section Sections Chapter Appendix Version Versions Phase Part Note Notes Item Items Step Steps Run Runs Test Tests "
    "January February March April May June July August September October November December Jan Feb Mar Apr Jun Jul "
    "Aug Sep Sept Oct Nov Dec Spring Summer Autumn Fall Winter The A An This That These Those See Cf Also And Or But "
    "Published Released Revised Updated Accessed Retrieved Copyright Ref Refs Vol No Pp Page Pages Model Models Paper "
    "Record Records Report Reports Dataset Data Year Years Edition Issue Volume Total Since Reaffirmed Issued Est "
    "Founded Born Died Circa Ca Approx About Around Here There Now Then When Today Yesterday").split()}
_YFORM = rf"(?P<y>{_YEAR})(?P<s>[a-z])?(?:\s*/\s*(?P<y2>{_YEAR}))?|(?P<nd>n\.\s?d\.)|(?P<ip>in\s+press|forthcoming)"


def _auth(name):
    return (rf"(?P<a1>{name})(?:(?P<more>(?:\s*,\s*{name})*\s*,?\s+(?:and|&)\s+(?P<a2>{name}))"
            rf"|(?P<etal>\s+et\s+al\.?))?")


_NARR = re.compile(_auth(_NAME) + rf"\s*\((?:{_YFORM})(?:,\s*(?:p|pp)\.?\s*[\w\-\u2013]+)?\)")
_PAREN = re.compile(r"\(([^()]*)\)")
_PART = re.compile(rf"^\s*(?:(?:see|e\.g\.|cf\.|also|i\.e\.)[,\s]+)*{_auth(_NAMEW)}\s*,?\s+(?:{_YFORM})"
                   r"(?:\s*,\s*(?:p|pp|ch|sec|table|fig)\.?\s*[\w\-\u2013.]+)?\s*$", re.I)
_CITECMD = re.compile(r"\\[A-Za-z]*[Cc]ite[A-Za-z]*\*?((?:\s*\[[^\]]*\])*(?:\s*\{[^{}]*\}(?:\s*\[[^\]]*\])*)+)")
_LATEX_HINT = re.compile(r"\\[A-Za-z]*[Cc]ite[A-Za-z]*\*?\s*[\[{]|\\begin\{|\\section|\\documentclass")
_YEARISH = re.compile(rf"\b{_YEAR}[a-z]?\b|\bn\.\s?d\.|\bin\s+press\b", re.I)


def _is_name(w):
    return bool(w) and w[0].isupper() and fold(w) not in _NOT_NAMES and len(fold(w)) > 1


def _family_of(name):
    """'van der Berg' stays whole; 'World Health Organization' stays whole; a plain name is itself."""
    return name.strip()


def _cite_from_match(m):
    y = m.group("y") or ""
    form = "range" if m.group("y2") else ("nd" if m.group("nd") else ("press" if m.group("ip") else "year"))
    return {"a1": m.group("a1"), "a2": m.group("a2"), "y": y, "s": m.group("s") or "", "form": form,
            "etal": bool(m.group("etal"))}


def _split_parts(inner):
    """'Ferraro et al. 1966, Wirth 1978, Rowan 1994' -> three parts; ';' always separates."""
    out = []
    for part in inner.split(";"):
        if _PART.match(part):
            out.append(part)
            continue
        pieces = re.split(rf",\s+(?=[^\W\d_][^,;]*?\s(?:{_YEAR}|n\.\s?d\.))", part)
        if len(pieces) > 1 and all(_PART.match(p) for p in pieces):
            out.extend(pieces)
        else:
            out.append(part)
    return out


def _author_years(sentence, prefixes=()):
    """[(raw text, fields)] for every author-year citation read in the sentence, and the spans of every
    bracket that looks like a citation but could not be read (so it can be listed, not dropped)."""
    out, taken, unread = [], [], []
    for m in _NARR.finditer(sentence):
        if _is_name(m.group("a1").split()[-1]) and (not m.group("a2") or _is_name(m.group("a2").split()[-1])):
            out.append((m.group(0), _cite_from_match(m)))
            taken.append(m.span())
    for m in _PAREN.finditer(sentence):
        if any(a <= m.start() < b for a, b in taken):
            continue
        inner = m.group(1)
        if not _YEARISH.search(inner):
            continue
        got = False
        for part in _split_parts(inner):
            pm = _PART.match(part)
            if pm and _is_name(pm.group("a1").split()[-1]) and (not pm.group("a2") or _is_name(pm.group("a2").split()[-1])):
                out.append((part.strip(), _cite_from_match(pm)))
                got = True
            elif _YEARISH.search(part) and any(_is_name(w) for w in re.findall(r"[^\W\d_][\w'\u2019\-]*", part)) \
                    and not any(k != "url" for k, _, _ in _ids_in(part, prefixes)):
                unread.append(part.strip())                # (a bracket that names a report or DOI is read as that)
                got = True
        if not got:
            continue
    return out, unread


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


_REPORTISH = re.compile(r"\b[A-Z]{2,}(?:/[A-Z]+)*(?:[\s\-][A-Z]{1,3})?[\s\-]?\d[\w\-/.:]*")


def _ref_title(ref):
    """The reference's own title as written, or None when the code cannot tell where it is.
    Returns (text, had_identifier): the second says the place held a report number or DOI."""
    for q in re.finditer(r"[\"\u201c\u2018]([^\"\u201d\u2019]{3,}?)[,.]?[\"\u201d\u2019]", ref):
        if not re.match(r"\s*(?:https?://|doi:|10\.\d)", q.group(1), re.I):     # a quoted link is not a title
            return q.group(1), False
    m = re.search(rf"\((?:{_YEAR}[a-z]?|n\.\s?d\.|in press)(?:,[^()]*)?\)\.?\s*(.+?)(?:\.(?:\s|$)|$)", ref)
    if m and m.group(1).strip():
        t = m.group(1)
        had = bool(_DOI_RE.search(t) or _REPORTISH.search(t))
        return _REPORTISH.sub(" ", _DOI_RE.sub(" ", t)), had
    return None, False


def _title_ratio(e, ref_text):
    w = _sig_words(e["meta"].get("title", ""))
    return len(w & _sig_words(ref_text)) / len(w) if w else 0.0


def _title_agrees(e, ref_text):
    """None if there is nothing to compare; else True/False.
    Where the reference's title can be found (quoted, or after '(year).'), it is compared word for word
    with the recorded title, whatever its length. A place that holds only a report description
    ('Euratom report EUR 3113') is not a title. Where no title can be found, the recorded title (three or
    more significant words) must appear for at least half its words in the reference, if the reference
    has six or more significant words; otherwise there is no verdict on the title."""
    titles = [e["meta"]["title"]] if e["meta"].get("title") else []
    titles += list(e["meta"].get("alt_titles") or [])
    recorded = [w for w in (_sig_words(t) for t in titles) if w]
    if not recorded:
        return None
    t, had_id = _ref_title(ref_text)
    if t is not None:
        tw = _sig_words(t) - _GENERIC
        if had_id and 0 < len(tw) < 3:
            return None                                    # a report description, not a title
        if tw:
            return any(len(w & tw) >= max(1, 0.5 * min(len(w), len(tw))) for w in recorded)
    # No title place found: compare the words left once the recorded authors, journal, publisher,
    # identifiers and generic words are taken out. Three or more such words are taken to include a title.
    m = e["meta"]
    known = set()
    for a in m.get("authors") or []:
        known |= set(fold(a.get("family", "")).split()) | set(fold(a.get("given", "")).split())
    for f in ("container", "publisher"):
        known |= _sig_words(m.get(f, ""))
    rest = _REPORTISH.sub(" ", _URL_RE.sub(" ", _DOI_RE.sub(" ", ref_text)))
    have = _sig_words(rest) - known - _GENERIC - {"https", "http", "available", "online", "accessed", "retrieved"}
    if len(have) < 3:
        return None
    return any(len(w & have) / len(w) >= 0.5 for w in recorded)


def _title_strong(e, ref_text):
    """For references with no author-year form (standards, regulations): the recorded title, of four or
    more significant words, appears almost whole in the reference."""
    w = _sig_words(e["meta"].get("title", ""))
    return len(w) >= 4 and len(w & _sig_words(ref_text)) / len(w) >= 0.8


def _is_initials(tok):
    return bool(re.fullmatch(r"(?:[^\W\d_]\.-?)+", tok)) and all(c.isupper() for c in tok if c.isalpha())


def _first_author(ref):
    """The first author's family name, or '' when the code cannot tell (then it is not compared).
    'Hartwell, B., and Novak, D.R. (2016)' -> 'Hartwell'; 'U.S. Nuclear Regulatory Commission (2007)' -> the
    whole name; 'B. Hartwell, D. Novak, ...' -> 'Hartwell'; 'van der Berg A, ...' -> 'van der Berg';
    'ISO 5725-2:2025. ...' -> ''."""
    s = re.sub(r"^\W+", "", ref)
    m = re.match(rf"(.+?)\s*\((?:{_YEAR}[a-z]?|n\.\s?d\.|in press)(?:,[^()]*)?\)", s)
    cut = m.group(1) if m else s
    v = re.match(r"([^\W\d_][^.,;:()\"\u201c]{0,80}?)\.\s+(?:[^\W\d_a-z\"\u201c]|\d)", s)
    if v and not m and (len(v.group(1)) > 3 or " " in v.group(1)):
        cut = v.group(1)                                    # 'Hartwell BR. Title.' or 'Organisation. Title.'
        return _clean_family(cut)
    fam = cut.split(",")[0].strip().rstrip(".").strip() if "," in cut else (cut.strip().rstrip(".") if m else "")
    return _clean_family(fam)


def _clean_family(fam):
    fam = re.sub(r"\s+(?:et\s+al\.?|and|&)$", "", fam.strip()).strip()
    first = re.split(r"\s+(?:and|&)\s+", fam)[0]
    ft = first.split()
    if len(ft) > 1 and all(_is_initials(t) for t in ft[:-1]):           # IEEE: 'B. Hartwell and D. Novak'
        fam = ft[-1]
    toks = fam.split()
    while len(toks) > 1 and re.fullmatch(r"[^\W\d_a-z]{1,3}", toks[-1]) and not toks[0].isupper():
        toks = toks[:-1]                                                  # Vancouver: 'Hartwell BR', 'van der Berg A'
    fam = " ".join(toks)
    if not fam or re.search(r"\d", fam) or len(fam.split()) > 6 or not fam[0].isalpha():
        return ""
    return fam


def _ref_year(ref, ids):
    """(year, suffix) of a reference: a year in brackets if there is one, else the last year outside
    quotes and identifiers (so a year inside a title or a page range is not taken)."""
    s = ref
    for _, _, raw in ids:
        s = s.replace(raw, " ")
    s = re.sub(r"[\"\u201c\u2018][^\"\u201d\u2019]*[\"\u201d\u2019]", " ", s)
    m = re.search(rf"\(({_YEAR})([a-z]?)\b", s)
    if m:
        return m.group(1), m.group(2)
    yrs = list(re.finditer(rf"(?<![\d.\-/\u2013]){_YEAR}([a-z]?)(?![\d\-/\u2013])", s))
    return (yrs[-1].group(0)[:4], yrs[-1].group(1)) if yrs else ("", "")


_W = r"[^\W\d_][\w'\u2019\-]*"
_INI = r"(?:[^\W\d_]\.\s?(?:-\s?[^\W\d_]\.\s?)*)+"
_FAMP = rf"(?:(?:{_PARTICLES})\s+)*{_CAPW}(?:[\s\-]+(?:(?:{_PARTICLES})\s+)*{_CAPW}){{0,2}}"   # 'and' never part of a name
_FI = rf"(?P<f>{_FAMP}),\s+{_INI}"                                     # Hartwell, B. R.   (APA, ACS, Nature, Harvard)
_IF = rf"{_INI}\s*(?P<f>{_FAMP})"                                      # B. R. Hartwell     (IEEE)
_VF = rf"(?P<f>{_FAMP})\s+[^\W\d_a-z]{{1,3}}(?![\w'\u2019\-])"           # Hartwell BR        (Vancouver, AMA)
_SEP = r"\s*(?:[,;]\s*(?:&\s*|and\s+)?|,?\s*&\s*|,?\s*and\s+)"


def _listed_families(ref):
    """Family names the reference lists as authors, read only where the whole author list at its start
    has one of the forms 'Family, I.', 'I. Family' or 'Family IN'. Lists cut with 'et al.' or '...'
    give the names shown."""
    s = re.sub(r"^\W+", "", ref)
    for one, end in ((_FI, r"(?=\s*(?:\(|[^\W\d_]|$))"), (_IF, r"\s*,"), (_VF, r"\s*[.,]")):
        unit = one.replace("(?P<f>", "(?:")
        m = re.match(rf"{unit}(?:{_SEP}(?:\.\s\.\s\.\s)?{unit})*", s)
        if not m or m.end() < 4:
            continue
        fams = [x.group("f") for x in re.finditer(one, m.group(0))]
        fams = [f for f in fams if _is_name(f.split()[-1]) and fold(f) not in ("et al",)]
        if fams:
            return fams
    return []


def _suffix_pick(led, cands, suffix):
    """With a year suffix ('2005b') pick among works of one author and year by APA's order (title)."""
    if not suffix:
        return cands, ""
    if len(cands) < 2:
        return [], (f"the citation's year has the suffix '{suffix}', but the ledger holds "
                    f"{'one work' if cands else 'no work'} by this author in that year, so it cannot tell which is meant")
    order = sorted(cands, key=lambda k: fold(led.entries[k]["meta"].get("title", "")))
    i = ord(suffix) - ord("a")
    return ([order[i]], "") if 0 <= i < len(order) else ([], f"suffix '{suffix}' but only {len(order)} works recorded")


def _org_candidates(led, ref, year):
    """Organisation authors whose full recorded name opens the reference (names with commas included)."""
    f = fold(ref)
    return [k for k, e in led.entries.items()
            if e.get("meta", {}).get("authors") and not e["meta"]["authors"][0].get("given")
            and f.startswith(fold(e["meta"]["authors"][0]["family"])) and (not year or e["meta"].get("year") == year)]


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
    fam = _first_author(ref)
    year, suffix = _ref_year(ref, ids)
    orgs = _org_candidates(led, ref, "")
    if orgs and fam and not any(Ledger._same_author(led.entries[k]["meta"]["authors"][0]["family"], fam) for k in orgs):
        fam = led.entries[orgs[0]]["meta"]["authors"][0]["family"]       # an organisation name with commas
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
        cands = (led.by_author_year(fam, year) if fam and year else []) or _org_candidates(led, ref, year)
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
        if suffix:
            cands, why = _suffix_pick(led, cands, suffix)
            if not cands:
                c.label, c.reason = NOT_CHECKED, why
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
    problems, unrecorded = [], []
    for kind, val in unknown:
        if kind in e["ids"]:
            problems.append(f"{kind} {val} is not the recorded {kind} ({', '.join(e['ids'][kind])})")
        else:
            unrecorded.append(f"{kind} {val}")
    if e["meta"].get("year") and year and year != e["meta"]["year"]:
        problems.append(f"year {year}, ledger has {e['meta']['year']}")
    au = e["meta"].get("authors") or []
    if au and fam and not Ledger._same_author(au[0]["family"], fam) and not _org_candidates(led, ref, "") == [key]:
        problems.append(f"first author {fam}, ledger has {au[0]['family']}")
    if au and not e["meta"].get("authors_partial"):
        rec = [fold(a["family"]) for a in au]
        extra = [f for f in _listed_families(ref)
                 if not any(r == fold(f) or r.split()[-1:] == fold(f).split()[-1:] for r in rec)]
        if extra and not _org_candidates(led, ref, ""):
            problems.append(f"lists {', '.join(dict.fromkeys(extra))}, not a recorded author")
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
    elif unrecorded:
        c.label, c.reason = UNSUPPORTED, (f"{key} matches, but {', '.join(unrecorded)} is not recorded for it; "
                                          "record it with 'sources amend' if it is right")
    elif not is_read(e):
        c.label, c.reason = NOT_READ, f"{key} is recorded with metadata only (no file hash): not recorded as read"
    else:
        checked = [x for x, ok in (("identifier", bool(keys)), ("year", bool(year and e['meta'].get('year'))),
                                   ("first author", bool(fam and au)), ("title", t is True)) if ok]
        c.label, c.reason = VERIFIED, f"{key}: agrees on " + (", ".join(checked) or "nothing it could compare")
        if not checked or checked == ["identifier"] and not year and not fam:
            c.label, c.reason = VERIFIED, f"{key}: identifier recorded and read (no other detail to compare)"
    return c


def _read_label(led, k):
    return (VERIFIED, f"{k}: recorded and read") if is_read(led.entries[k]) else \
        (NOT_READ, f"{k} is recorded with metadata only")


def _check_author_year(led, raw, f, n):
    c = Citation(raw.strip(), "author-year", n)
    a1 = f["a1"].strip()
    fam = a1 if re.search(rf"\b(?:{_PARTICLES})\s", a1) or " " in a1 else a1
    if f["form"] in ("range", "press"):
        c.reason = "a year range or 'in press' is not matched by the code"
        return c
    year = "" if f["form"] == "nd" else f["y"]
    if f["form"] == "nd":
        cands = [k for k in led.by_author(fam) if not led.entries[k]["meta"].get("year")]
    else:
        cands = led.by_author_year(fam, year)
        if not cands and " " in fam:
            cands = led.by_author_year(fam.split()[-1], year)
    if f["s"] and cands:
        cands, why = _suffix_pick(led, cands, f["s"])
        if not cands:
            c.reason = why
            return c
    if f["a2"] and cands:
        a2 = fold(f["a2"].split()[-1])
        keep = []
        for k in cands:
            au = led.entries[k]["meta"].get("authors") or []
            if any(fold(a["family"]).split()[-1:] == [a2] for a in au[1:]):
                keep.append(k)
            elif led.entries[k]["meta"].get("authors_partial"):
                keep.append(k)
        if not keep:
            c.label, c.reason = CONTRADICTED, f"the recorded {fam} {year or 'n.d.'} does not list {f['a2']} as an author"
            return c
        cands = keep
    if not cands:
        others = led.by_author(fam)
        c.label = UNSUPPORTED
        c.reason = f"no recorded source by {fam} in {year or 'n.d.'}" + \
            (" (recorded by this author: " + ", ".join(f"{k} {led.entries[k]['meta'].get('year', '?')}"
                                                      for k in others) + ")" if others else "")
    elif len(cands) > 1:
        c.reason = f"several recorded sources by {fam} {year}: {', '.join(cands)}"
    else:
        c.key = cands[0]
        c.label, c.reason = _read_label(led, c.key)
    return c


def check_text(led, text, latex=None, require_read=False):
    """Every citation in the text, each with a label. A reference list, when the text has one, is
    checked entry by entry; a line of the body that is itself a full reference is checked as one;
    citations in the body are matched by identifier, citation key or author and year; quotes in a
    sentence that cites one recorded source are looked for in it; a bracket that looks like a citation
    but cannot be read is listed as 'not checked' rather than dropped."""
    if latex is None:
        latex = bool(_LATEX_HINT.search(text))
    if latex:
        if "\\begin{document}" in text:          # the preamble (running heads, PDF metadata) is not the work's text
            pre, _, rest = text.partition("\\begin{document}")
            text = "\n" * pre.count("\n") + rest
        text = detex(text)
    body, refs = split_references(text)
    out = [check_reference(led, r, n, require_read) for n, r in refs]
    prefixes = set(report_series()) | led.report_prefixes()
    blines = body.split("\n")
    for i, l in enumerate(blines):           # a reference written in the body, with no heading over it
        st = re.sub(r"^\s*(?:[-*\u2022]\s+|\[\d+\]\s*|\d+[.)]\s+)", "", l)
        if re.match(rf"\s*{_FI}", st) and re.search(rf"\((?:{_YEAR}[a-z]?|n\.\s?d\.)\)\.", st) and len(st.split()) >= 6:
            c = check_reference(led, st.strip(), i + 1, require_read)
            c.in_references = False
            out.append(c)
            blines[i] = ""
    body = "\n".join(blines)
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
                if not ks:
                    c.label, c.reason = UNSUPPORTED, f"{kind} {val} is not in the ledger"
                elif len(ks) > 1:
                    c.reason = f"several recorded sources share {kind} {val}: {', '.join(ks)}"
                else:
                    c.key = ks[0]
                    c.label, c.reason = _read_label(led, ks[0])
            out.append(c)
            cites_here.append(c)
        if latex:
            for m in _CITECMD.finditer(s):
                groups = re.findall(r"\{([^{}]*)\}", m.group(1))
                for key in (x.strip() for g in groups for x in g.split(",") if x.strip()):
                    if key == "*":
                        continue
                    c = Citation(key, "cite-key", n)
                    if key not in led.entries:
                        c.label, c.reason = UNSUPPORTED, f"citation key {key} is not in the ledger"
                    else:
                        c.key = key
                        c.label, c.reason = _read_label(led, key)
                    out.append(c)
                    cites_here.append(c)
        cites, unread = _author_years(s, prefixes)
        for raw, f in cites:
            c = _check_author_year(led, raw, f, n)
            out.append(c)
            cites_here.append(c)
        for raw in unread:
            out.append(Citation(raw, "possible", n, NOT_CHECKED,
                                "looks like a citation (a name and a year in brackets), but the code could not read it"))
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


def blocking(cites, require_read=False, strict=False):
    bad = {CONTRADICTED, UNSUPPORTED} | ({NOT_READ} if require_read else set()) | ({NOT_CHECKED} if strict else set())
    return [c for c in cites if c.label in bad and not (c.kind == "quote" and c.label == NOT_CHECKED)]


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


_TITLE_WORDS = ["Neural", "networks", "predict", "protein", "folding", "quantum", "gravity", "market", "volatility",
                "coral", "reef", "migration", "patterns", "urban", "traffic", "glacier", "retreat", "language", "learning"]
_LISTS_COAUTHORS = {"apa", "harvard", "acs", "nature", "ieee", "vancouver", "ama"}     # styles whose author lists the check reads in full


def plant(led, seed=0, per_entry=1, styles=None):
    """Faithful references from the ledger and fakes made by changing one detail of one, each written in
    a built-in style picked at random, so the check is tested on every format it claims to read.
    Fakes: an invented DOI, a year moved, another first author, an added co-author, an invented title,
    a report number off by one, an unrecorded DOI added, and an invented work.
    Returns [(reference_text, is_fake, how)] where how names the change and the style."""
    from . import citestyles as C
    rng = random.Random(seed)
    styles = list(styles or sorted(C.AUTHOR_DATE | C.NUMERIC))
    out = []
    for k in sorted(led.entries):
        e = led.entries[k]
        for _ in range(per_entry):
            st = rng.choice(styles)
            good_it = C._item(k, e)
            good = C.render(C._RENDER[st](good_it))
            out.append((good, False, f"faithful ({st})"))
            ways = []
            m = e["meta"]
            if good_it["doi"]:
                pre, suf = good_it["doi"].split("/", 1)
                ways.append(("invented DOI", {"doi": f"{pre}/{suf[:-1]}{rng.choice('0123456789q')}x"}))
            else:
                ways.append(("unrecorded DOI added", {"doi": f"10.5555/invented.{rng.randint(100, 999)}"}))
            if m.get("year"):
                ways.append(("year moved", {"year": str(int(m["year"]) + rng.choice([-3, -2, -1, 1, 2, 3]))}))
            if m.get("authors"):
                fam = m["authors"][0]["family"]
                fake = rng.choice([x for x in _FAKE_SURNAMES if fold(x) != fold(fam)])
                ways.append(("first author swapped", {"authors": [{**m["authors"][0], "family": fake}] + m["authors"][1:]}))
                if st in _LISTS_COAUTHORS and not m.get("authors_partial") and m["authors"][0].get("given"):
                    co = rng.choice([x for x in _FAKE_SURNAMES if fold(x) not in {fold(a["family"]) for a in m["authors"]}])
                    added = {"authors": m["authors"] + [{"family": co, "given": "Q."}]}
                    if co in C.render(C._RENDER[st]({**good_it, **added})):     # only if the style shows the name
                        ways.append(("co-author added", added))
            if m.get("title"):
                ways.append(("invented title", {"title": " ".join(rng.sample(_TITLE_WORDS, 4)).capitalize()}))
            if good_it["report"]:
                r = good_it["report"]
                dm = list(re.finditer(r"\d", r))[-1]
                ways.append(("report number off by one", {"report": r[:dm.start()] + str((int(dm.group(0)) + 1) % 10) + r[dm.end():]}))
            ways.append(("invented work", {"authors": [{"family": rng.choice(_FAKE_SURNAMES), "given": "A."}],
                                           "year": str(rng.randint(1960, 2025)), "doi": "", "report": "", "isbn": "",
                                           "url": "", "title": " ".join(rng.sample(_TITLE_WORDS, 5)).capitalize()}))
            how, change = rng.choice(ways)
            bad = C.render(C._RENDER[st]({**good_it, **change}))
            if bad != good:
                out.append((bad, True, f"{how} ({st})"))
    rng.shuffle(out)
    return out


def calibrate(led, seed=0, per_entry=1, styles=None):
    """Catch rate on planted fakes and false-alarm rate on faithful references, with Wilson intervals."""
    from .harness import wilson
    rows = plant(led, seed, per_entry, styles)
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

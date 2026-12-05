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
import os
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
    """'https://doi.org/10.1000/ABC.' -> '10.1000/abc' (DOIs are case-insensitive; %2F is read as /)."""
    s = urllib.parse.unquote((s or "").strip())
    s = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", s, flags=re.I)
    s = s.rstrip(".,;:`'*_|")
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
    s = re.sub(r"^(?:arxiv:?\s*|https?://(?:www\.)?arxiv\.org/(?:abs|pdf)/)", "", (s or "").strip(), flags=re.I)
    s = re.sub(r"\.pdf$", "", s)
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
    s = (s or "").strip().rstrip(".,;`'*|")
    p = urllib.parse.urlsplit(s)
    if not p.scheme or not p.netloc:
        return ""
    host = p.netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    return host + (p.path.rstrip("/") or "") + (("?" + p.query) if p.query else "")


_LETTERS = str.maketrans({"\u00f8": "o", "\u00d8": "O", "\u00e6": "ae", "\u00c6": "AE", "\u00df": "ss", "\u0142": "l",
                          "\u0141": "L", "\u0111": "d", "\u0110": "D", "\u00fe": "th", "\u00de": "Th", "\u0153": "oe",
                          "\u0152": "OE", "\u0131": "i"})


def fold(s):
    """Case, accents and punctuation folded: 'Würtz' and 'wurtz' match, 'Øverby' and 'Overby' too."""
    s = unicodedata.normalize("NFKD", (s or "").translate(_LETTERS))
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
        str_ = lambda v: " ".join(str(v).split()) if isinstance(v, (str, int, float)) and not isinstance(v, bool) else ""
        fam = " ".join(x for x in (str_(a.get("non-dropping-particle")),
                                   str_(a.get("family") or a.get("literal") or a.get("name"))) if x)
        giv = " ".join(x for x in (str_(a.get("given")), str_(a.get("dropping-particle"))) if x)
        out = {"family": fam, "given": giv}
        if str_(a.get("suffix")):
            out["suffix"] = str_(a["suffix"])
        return out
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
    if isinstance(e.get("import_digest"), str) and e["import_digest"]:
        out["import_digest"] = e["import_digest"]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:\-]*", out["key"]):
        raise LedgerError(f"key must be letters, digits and _.:- (got {out['key']!r})")
    if not out_ids and not out["meta"].get("title"):
        raise LedgerError("an entry needs at least one identifier or a title")
    return out


_ID_NORM = {"doi": lambda x: norm_doi(x), "isbn": lambda x: norm_isbn(x), "arxiv": lambda x: norm_arxiv(x),
            "url": lambda x: norm_url(x)}


@dataclass
class Ledger:
    path: str
    entries: dict = field(default_factory=dict)       # key -> entry (amendments applied)
    lines: int = 0
    head: str = ZERO
    problems: list = field(default_factory=list)       # chain or format problems found on load
    heads: list = field(default_factory=list)          # heads[n-1]: the chain head after line n (signatures)
    _idx: dict = field(default_factory=dict, repr=False, compare=False)   # (kind, normalised id) -> keys
    _low: dict = field(default_factory=dict, repr=False, compare=False)   # lower-case key -> key

    def _index(self, key, old, new):
        """Keep the identifier index in step with an entry's identifiers (not report numbers)."""
        for e, add in ((old, False), (new, True)):
            for kind, vals in ((e or {}).get("ids") or {}).items():
                if kind == "report" or kind not in _ID_NORM:
                    continue
                for v in vals if isinstance(vals, list) else []:
                    n = _ID_NORM[kind](v) if isinstance(v, str) else ""
                    if not n:
                        continue
                    keys = self._idx.setdefault((kind, n), [])
                    if add and key not in keys:
                        keys.append(key)
                    elif not add and key in keys:
                        keys.remove(key)

    @classmethod
    def load(cls, path, strict=True):
        led = cls(str(path))
        p = Path(path)
        hp0 = Path(str(path) + ".head")
        if not p.exists():
            if hp0.exists():
                led.problems.append(f"the ledger file is missing but its head file {hp0.name} is there (the ledger was deleted?)")
                if strict:
                    raise LedgerError(f"{path}: " + led.problems[0])
            return led
        raw = p.read_bytes()
        try:
            text = raw.decode("utf-8-sig").replace("\r\n", "\n")      # a BOM or Windows line ends change no record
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
            except (AttributeError, TypeError, KeyError, ValueError) as e:
                led.problems.append(f"line {n}: a field has the wrong type ({type(e).__name__}: {e})")
            prev = _line_hash(line)
            led.lines = n
            led.heads.append(prev)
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

    @staticmethod
    def _typed(rec):
        """Refuse records whose fields have the wrong types, so a damaged line is reported, not a crash."""
        def strlist(d, what):
            if not isinstance(d, dict):
                raise LedgerError(f"{what} is not an object")
            for kind, vals in d.items():
                if not isinstance(vals, list) or not all(isinstance(v, str) for v in vals):
                    raise LedgerError(f"{what}.{kind} is not a list of text")
        def meta(m, what):
            if not isinstance(m, dict):
                return
            for f, v in m.items():
                if v is None:
                    continue
                if f == "authors":
                    if not isinstance(v, list) or not all(isinstance(a, dict) and all(isinstance(x, str) for x in a.values())
                                                          for a in v):
                        raise LedgerError(f"{what}.authors is not a list of names")
                elif f == "alt_titles":
                    if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
                        raise LedgerError(f"{what}.alt_titles is not a list of text")
                elif f == "authors_partial":
                    if not isinstance(v, bool):
                        raise LedgerError(f"{what}.authors_partial is not true or false")
                elif not isinstance(v, str):
                    raise LedgerError(f"{what}.{f} is not text (a {type(v).__name__})")
        if rec.get("op") == "add":
            e = rec.get("entry")
            if not isinstance(e, dict) or not isinstance(e.get("key"), str):
                raise LedgerError("entry is not an object with a text key")
            strlist(e.get("ids") or {}, "ids")
            meta(e.get("meta"), "meta")
            for part in ("meta", "retrieval"):
                if not isinstance(e.get(part) or {}, dict):
                    raise LedgerError(f"{part} is not an object")
            if not isinstance(e.get("excerpts") or [], list):
                raise LedgerError("excerpts is not a list")
        elif rec.get("op") == "amend":
            if not isinstance(rec.get("key"), str) or not isinstance(rec.get("set") or {}, dict):
                raise LedgerError("amendment has no text key or its set is not an object")
            strlist((rec.get("set") or {}).get("ids") or {}, "set.ids")
            meta((rec.get("set") or {}).get("meta"), "set.meta")
            if not isinstance(rec.get("add_excerpts") or [], list):
                raise LedgerError("add_excerpts is not a list")

    def _apply(self, rec):
        self._typed(rec)
        op = rec.get("op")
        if op == "add":
            e = rec.get("entry") or {}
            k = e.get("key")
            if k in self.entries:
                raise LedgerError(f"key {k!r} added twice")
            self._dup(k, e.get("ids"))
            self.entries[k] = e
            self._index(k, None, e)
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
            self._index(k, self.entries[k], e)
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
        self.heads.append(self.head)
        hp = Path(self.path + ".head")
        tmp = hp.with_name(hp.name + ".tmp")
        tmp.write_text(json.dumps({"lines": self.lines, "head": self.head}) + "\n", encoding="utf-8")
        tmp.replace(hp)
        return rec

    def add(self, entry):
        e = clean_entry(entry)
        if e["key"] in self.entries:
            raise LedgerError(f"key {e['key']!r} is already in the ledger; use amend")
        low = {k.lower(): k for k in self.entries} if len(self._low) != len(self.entries) else self._low
        self._low = low
        same = [low[e["key"].lower()]] if e["key"].lower() in low else []
        if same:
            raise LedgerError(f"key {e['key']!r} differs from {same[0]!r} only in capitals; BibTeX treats them as one key")
        self._dup(e["key"], e["ids"])
        rec = self._append({"op": "add", "entry": e})
        self._low[e["key"].lower()] = e["key"]
        return rec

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
        if kind != "report":
            return list(self._idx.get((kind, v), []))
        hits = [key for key, e in self.entries.items() if any(n(x) == v for x in e.get("ids", {}).get(kind, []))]
        if not hits and kind == "report":
            # A standard cited without its edition ('IEEE Std 603') matches the recorded edition
            # ('IEEE Std 603-1991'); a cited edition never matches another edition.
            ed = re.compile(r"[\-:]\d{4}$")
            hits = [key for key, e in self.entries.items() for x in e.get("ids", {}).get("report", [])
                    if ed.search(x.strip()) and n(ed.sub("", x.strip())) == v]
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


_CROSSREF_TYPES = {"journal-article": "article-journal", "book-chapter": "chapter", "proceedings-article": "paper-conference",
                   "posted-content": "article", "dissertation": "thesis", "monograph": "book", "edited-book": "book",
                   "reference-book": "book", "reference-entry": "entry", "report-component": "report",
                   "book-section": "chapter", "book-part": "chapter", "standard": "standard", "dataset": "dataset"}
_GENERIC_TYPES = {"document", "article", "manuscript", "misc", ""}
_LOOSE_TYPES = _GENERIC_TYPES | {"webpage", "post", "post-weblog", "pamphlet", "report", "speech", "interview"}


def csl_type(t):
    """A registry's type as the CSL type the ledger uses ('journal-article' is 'article-journal')."""
    return _CROSSREF_TYPES.get((t or "").strip(), (t or "").strip())


def types_agree(a, b):
    """Two item types that can describe one work: equal, either generic (a .bib @misc, a CSL 'article'),
    or both kinds of article (journal, magazine, newspaper)."""
    a, b = csl_type(a), csl_type(b)
    return a == b or (a.startswith("article") and b.startswith("article")) or \
        ((a in _GENERIC_TYPES or b in _GENERIC_TYPES) and {a, b} <= _LOOSE_TYPES)


def strip_markup(s):
    """A registry title without its HTML or MathML (<i>, <sub>, <mml:math>...), as text."""
    t = re.sub(r"<mml:math\b.*?</mml:math>", lambda m: re.sub(r"<[^>]+>", "", m.group(0)), s or "", flags=re.S | re.I)
    t = re.sub(r"<[^>]+>", "", t)
    for a, b in (("&amp;", "&"), ("&lt;", "<"), ("&gt;", ">"), ("&quot;", '"'), ("&#39;", "'"), ("&nbsp;", " ")):
        t = t.replace(a, b)
    return " ".join(t.split())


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
    sub = csl.get("subtitle")
    sub = sub[0] if isinstance(sub, list) and sub else (sub or "")
    title = strip_markup(str(title))
    main_title = title
    if sub and strip_markup(str(sub)) and not fold(title).endswith(fold(strip_markup(str(sub)))):
        title = f"{title}: {strip_markup(str(sub))}"
    cont = csl.get("container-title")
    cont = cont[0] if isinstance(cont, list) and cont else (cont or "")
    meta = {"title": " ".join(str(title).split()), "year": year, "container": strip_markup(str(cont)),
            "volume": str(csl.get("volume") or ""), "issue": str(csl.get("issue") or ""),
            "pages": str(csl.get("page") or ""), "publisher": csl.get("publisher") or "",
            "type": csl_type(csl.get("type")),
            "authors": [_family(a) for a in (csl.get("author") or [])]}
    out = {k: v for k, v in meta.items() if v not in ("", [], None)}
    if main_title != title:
        out["_main_title"] = main_title          # the registry's own title field, before its subtitle field
    return out


def _fetch_arxiv(arxiv_id, timeout=20):
    url = "https://export.arxiv.org/api/query?id_list=" + urllib.parse.quote(norm_arxiv(arxiv_id), safe="/.-")
    req = urllib.request.Request(url, headers={"user-agent": "candor-sources/1"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", "replace")


_ORG_WORDS = re.compile(r"\b(?:collaboration|consortium|group|team|committee|project|network|initiative|"
                        r"association|society|institute|laboratory|center|centre|organi[sz]ation|commission|"
                        r"academ(?:y|ies)|agency|council|board|department|ministry|office|foundation|university|"
                        r"bureau|administration|authority|service|corporation|company|federation|union)\b", re.I)


def arxiv_name(name):
    """An arXiv author name ('Given [particles] Family [Jr.]') as family and given: lower-case particles
    (de, van, von, da, ...) belong to the family name, Jr., Sr., II, III to the suffix, and a collaboration
    or other body is one name."""
    if re.search(r"\b(?:collaboration|consortium)\b", name, re.I) or \
            (len(name.split()) >= 3 and _ORG_WORDS.search(name)):
        return {"family": name, "given": ""}
    words = name.split()
    suffix = ""
    if len(words) > 2 and re.fullmatch(r"(?:Jr|Sr)\.?|I{2,3}|IV", words[-1].rstrip(",")):
        suffix = words.pop().rstrip(",")
        words[-1] = words[-1].rstrip(",")
    if len(words) == 1:
        out = {"family": words[0], "given": ""}
    else:
        start = len(words) - 1
        while start > 1 and words[start - 1][:1].islower():
            start -= 1
        out = {"family": " ".join(words[start:]), "given": " ".join(words[:start])}
    if suffix:
        out["suffix"] = suffix
    return out


def _preprint_container(c):
    """A journal field that names arXiv itself ('arXiv', 'arXiv:ID', 'arXiv preprint arXiv:ID', 'arXiv e-prints',
    DBLP's 'CoRR'): the record is the preprint, not a published article."""
    raw = " ".join(str(c or "").split())
    if raw == "CoRR" or re.fullmatch(r"CoRR,? abs/\S+", raw) or re.fullmatch(r"Computing Research Repository \(CoRR\)",
                                                                             raw, re.I):
        return True                     # DBLP writes CoRR in that case; 'CORR' and 'J. Corr. Sci.' are journals
    if re.fullmatch(r"arxiv\s*\[[^\]]+\]", raw, re.I):        # 'arXiv [physics.flu-dyn]'
        return True
    return bool(re.fullmatch(r"(?:(?:e ?prints?|preprint) )?arxiv(?: org)?(?: (?:e ?prints?|preprint|e print archive))?"
                             r"(?: arxiv)?(?: \d[\d ]*\d(?: ?v\d+)?| [a-z]+(?: [a-z]+)? \d{7}(?: ?v\d+)?)?", fold(raw)))


def _is_preprint(meta):
    """The record is the arXiv preprint itself: its journal field is arXiv's name or an arXiv id (the same forms
    the importer reads an id from), or DBLP's CoRR with an abs/ID volume."""
    from .importers import arxiv_journal_id
    c = meta.get("container") or ""
    return bool(_preprint_container(c) or arxiv_journal_id(c)
                or (fold(c) == "corr" and re.fullmatch(r"\s*abs/\S+\s*", str(meta.get("volume") or ""))))


def arxiv_names_agree(mine, theirs):
    """Export names (split) against arXiv's (one string each, split here only by guess): each export name, given
    and family together, must be the arXiv name, or the export's family name must end the arXiv name and its
    given name (or initials) match the words before. A bare family name is not enough: 'Lopez' does not agree
    with 'Maria Garcia Lopez', since arXiv cannot say whether the family name is 'Lopez' or 'Garcia Lopez'."""
    if len(mine) > len(theirs):
        return False
    for a, b in zip(mine, theirs):
        a, b = _family(a), _family(b)
        full = lambda n: fold(" ".join(x for x in (n.get("given", ""), n["family"], n.get("suffix", "")) if x))
        if full(a) == full(b):
            continue
        if a.get("suffix") and fold(a.get("suffix", "")) != fold(b.get("suffix", "")):
            return False                     # an export may leave a suffix out; it may not give another one
        whole = fold(" ".join(x for x in (b.get("given", ""), b["family"]) if x))
        fam, giv = fold(a["family"]), fold(a.get("given", ""))
        if not whole.endswith(" " + fam):
            return False
        rest = whole[:-len(fam)].split()
        gw = giv.split()
        if not gw:
            return False
        if rest and all(len(w) == 1 for w in rest):           # arXiv gives initials: the export's must agree
            if "".join(w[:1] for w in gw)[:len(rest)] != "".join(rest):
                return False
            continue
        if all(len(w) == 1 for w in gw):
            if "".join(gw) != "".join(w[:1] for w in rest)[:len(gw)] or len(gw) > len(rest):
                return False
        elif gw != rest[:len(gw)]:
            return False
    return True


def resolve_arxiv(arxiv_id, fetch=None):
    """Metadata as arXiv holds it (its API), never as remembered: title, authors, the year of the first
    version, and the DOI of the published version when arXiv records one."""
    import xml.etree.ElementTree as ET
    ns = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}
    root = ET.fromstring((fetch or _fetch_arxiv)(arxiv_id))
    ent = root.find("a:entry", ns)
    if ent is None or ent.find("a:title", ns) is None or (ent.findtext("a:id", "", ns) or "").endswith("/api/errors"):
        raise LedgerError(f"arXiv has no record of {arxiv_id}")
    got = norm_arxiv(re.sub(r"^.*/abs/", "", ent.findtext("a:id", "", ns) or ""))
    if got and got != norm_arxiv(arxiv_id):
        raise LedgerError(f"arXiv returned {got} for {arxiv_id}")
    authors = []
    for a in ent.findall("a:author", ns):
        name = " ".join((a.findtext("a:name", "", ns) or "").split())
        if name:
            authors.append(arxiv_name(name))
    meta = {"title": " ".join((ent.findtext("a:title", "", ns) or "").split()),
            "year": (ent.findtext("a:published", "", ns) or "")[:4], "authors": authors,
            "container": "arXiv", "publisher": "arXiv", "type": "article"}
    doi = (ent.findtext("x:doi", "", ns) or "").strip()
    return {k: v for k, v in meta.items() if v not in ("", [], None)}, doi


_COMPARED = ("title", "year", "container", "volume", "issue", "pages", "publisher", "type")


def _differences(a_meta, b_meta, a_ids=None, b_ids=None):
    """The fields two records both hold and give differently, and identifiers one holds that the other lacks.
    Authors are compared in order: the family name, the given names (an export's initials or a shorter given
    name that the entry's names cover add nothing; any other given name, or one the entry lacks, differs) and
    the suffix (one the entry lacks, or another, differs)."""
    out = []
    for f in _COMPARED:
        x, y = a_meta.get(f), b_meta.get(f)
        if x and y:
            same = _pages_agree(x, y) if f == "pages" else _title_fold(x) == _title_fold(y) if f == "title" \
                else types_agree(x, y) if f == "type" else fold(str(x)) == fold(str(y))
            if not same:
                out.append(f"{f}: {x!r} / {y!r}")
        elif x and not y and f != "type":
            out.append(f"{f} {x!r} only in the export")
    aa, ba = a_meta.get("authors") or [], b_meta.get("authors") or []
    if aa and ba:
        def same_person(x, y):            # x from the export, y from the entry
            x, y = dict(_family(x)), dict(_family(y))
            for n in (x, y):                  # RIS 'Lund, Eric Jr.': a suffix written after the given name
                g = n.get("given", "").split()
                if len(g) > 1 and not n.get("suffix") and fold(g[-1]) in ("jr", "sr", "ii", "iii", "iv"):
                    n["given"], n["suffix"] = " ".join(g[:-1]), g[-1]
            if fold(x["family"]) != fold(y["family"]):
                return False
            if x.get("suffix") and fold(x["suffix"]) != fold(y.get("suffix", "")):
                return False
            return _given_covered(x.get("given", ""), y.get("given", ""))
        if len(aa) > len(ba) or not all(same_person(x, y) for x, y in zip(aa, ba)):
            nm = lambda a: ", ".join(" ".join(x for x in (_family(a).get("given", ""), _family(a)["family"]) if x)
                                     for a in a)
            out.append(f"authors: {nm(aa)} / {nm(ba)}")
    if aa and not ba:
        out.append("authors only in the export")
    for kind in _ID_FIELDS:
        x = {_ID_NORM.get(kind, str)(v) for v in (a_ids or {}).get(kind, [])} - {""}
        y = {_ID_NORM.get(kind, str)(v) for v in (b_ids or {}).get(kind, [])} - {""}
        if x and y and not (x & y):
            out.append(f"{kind}: {sorted(x)[0]} / {sorted(y)[0]}")
        elif x and not y:
            out.append(f"{kind} {sorted(x)[0]} only in the export")
    return out


def _given_covered(mine, theirs):
    """True when the given names 'mine' add nothing to 'theirs': none, or each word the same as the word in
    its place in 'theirs' or its initial ('J.', 'J. Q.' and 'John' are covered by 'John Quincy'; 'Jane' and
    'John Q.' are not covered by 'John'). Run-together initials ('JQ') are read letter by letter."""
    m = [w for w in re.split(r"[\s.\-]+", fold(mine)) if w]
    t = [w for w in re.split(r"[\s.\-]+", fold(theirs)) if w]
    if "".join(m) == "".join(t) and all(len(w) > 1 for w in m + t):
        return True                     # 'Xiao-Ming' and 'Xiaoming', 'LEE' and 'Lee'; never initials ('J. A.', 'Ja')
    run = re.sub(r"[\s.]", "", mine)
    if len(m) == 1 and len(t) > 1 and 1 < len(run) <= 4 and run.isalpha() and run.isupper():
        m = list(fold(run).replace(" ", ""))      # run-together initials: 'JQ' for 'John Quincy'
    if len(m) > len(t):
        return False
    return all(x == y or (len(x) == 1 and y.startswith(x)) for x, y in zip(m, t))


def _looks_same(a_meta, b_meta):
    """The same title and year, and the same first author (family name, and initial when both have one) or
    none on both sides: two records that may describe one work."""
    if not a_meta.get("title") or _title_fold(a_meta["title"]) != _title_fold(b_meta.get("title", "")):
        return False
    if a_meta.get("year", "") != b_meta.get("year", ""):
        return False
    fa, fb = (a_meta.get("authors") or [None])[0], (b_meta.get("authors") or [None])[0]
    if bool(fa) != bool(fb):
        return False
    if fa:
        a, b = _family(fa), _family(fb)
        ga, gb = fold(a.get("given", "")), fold(b.get("given", ""))
        if fold(a["family"]) == fold(b["family"]) and not (ga and gb and ga[:1] != gb[:1]):
            return True
        # a name kept whole ('Pemberton JA') may be the same person as Pemberton, J. A.: looked at, never merged
        whole = lambda n: fold(n["family"] + " " + "".join(w[:1] for w in fold(n.get("given", "")).split()))
        return (not ga and fold(a["family"]) == whole(b)) or (not gb and fold(b["family"]) == whole(a))
    return True


def _title_fold(t):
    return fold(re.sub(r"[$^_{}\\]", "", strip_markup(t)))


def _titles_agree(mine, reg, reg_main=""):
    """Equal after folding (markup and TeX math marks removed), or equal to the registry's own title field
    when the registry keeps its subtitle in a field of its own (many exports leave that field out). A title
    is never cut at a colon or a full stop by guesswork: 'Flux' and 'Flux: Part II' disagree."""
    a = _title_fold(mine)
    return a == _title_fold(reg) or bool(reg_main) and a == _title_fold(reg_main)


def _page_range(p):
    bits = [x.lower() for x in re.split(r"\s*[-\u2010-\u2015]+\s*", p.strip()) if x]
    if len(bits) == 2 and bits[0].isdigit() and bits[1].isdigit() and len(bits[1]) < len(bits[0]):
        bits[1] = bits[0][:len(bits[0]) - len(bits[1])] + bits[1]          # 101-18 is 101-118
    return bits


def _pages_agree(mine, reg):
    a, b = _page_range(mine), _page_range(reg)
    return a == b or (min(len(a), len(b)) == 1 and bool(a) and bool(b) and a[0] == b[0])


def import_entries(led, cands, fmt=None, resolve=False, fetch_doi=None, fetch_arxiv=None, dry_run=False):
    """Add a reference manager's records to the ledger, one by one: (key, status, detail) for each.

    status: added; duplicate (the same work is already recorded and the record adds nothing to it: skipped);
    refused (not written). A record is refused when it cannot be told apart from a recorded work with
    certainty: it shares an identifier, or a key, or a title, year and first author with one but gives other
    details, or its identifier is recorded for another work. It is also refused when the registry disagrees
    (--resolve), a lookup fails, or the ledger cannot hold it. Nothing is ever recorded as read, and nothing is
    guessed: a refusal names what differs, so the writer decides. A dry run reports what a real run would.
    Each candidate may carry its own 'fmt' (several files in one run)."""
    from .importers import make_key
    out = []
    keys_low = {k.lower(): k for k in led.entries}
    staged, staged_ids, by_title = {}, {}, {}
    reserved = {(c.get("key") or "").strip().lower() for c in cands if (c.get("key") or "").strip()}
    by_digest = {}
    for k, e in led.entries.items():
        by_title.setdefault((_title_fold(e["meta"].get("title", "")), e["meta"].get("year", "")), []).append(k)
        if e.get("import_digest"):
            by_digest.setdefault(e["import_digest"], k)

    def entry_of(k):
        return staged.get(k) or led.entries.get(k)

    def id_hits(ids):
        hits = []
        for kind in _ID_FIELDS:
            if kind == "report":
                continue
            for v in ids.get(kind, []):
                n = _ID_NORM[kind](v) if isinstance(v, str) else ""
                hits += [(kind, k) for k in led.find_ids(kind, v)]
                if n and (kind, n) in staged_ids:
                    hits.append((kind, staged_ids[(kind, n)]))
        return list(dict.fromkeys(hits))

    for c in cands:
        try:
            cfmt = c.get("fmt") or fmt or "import"
            ids, meta = c.get("ids") or {}, dict(c.get("meta") or {})
            digest = hashlib.sha256(json.dumps({"key": c.get("key") or "", "ids": ids, "meta": meta}, sort_keys=True,
                                               ensure_ascii=False).encode("utf-8")).hexdigest()
            key0 = (c.get("key") or "").strip()
            notes = list(c.get("notes") or [])
            if c.get("problem"):
                out.append((key0 or "(no key)", "refused", c["problem"]))
                continue
            if digest in by_digest:            # the very record an entry was imported from, however amended since
                k = by_digest[digest]
                out.append((key0 or k, "duplicate", f"already recorded as {k!r} (imported from a record with the same "
                            "contents, as far as the ledger holds them"
                            + ("; the entry has been amended since)" if entry_of(k).get("amendments") else ")")
                            + ("; " + "; ".join(notes) if notes else "")))
                continue
            if key0 and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:\-]*", key0):
                notes.append(f"its key {key0!r} cannot be a citation key here (letters, digits and _.:- only), so a "
                             "key was made")
                key0 = ""
            hits = id_hits(ids)
            if hits:
                works = list(dict.fromkeys(k for _, k in hits))
                kind, k = hits[0]
                old = entry_of(k)
                if len(works) > 1:
                    named = ", ".join(f"{w!r} ({entry_of(w)['meta'].get('title', '')[:50]!r})" for w in works)
                    out.append((key0 or k, "refused", f"its identifiers are recorded for different works: {named}"))
                else:
                    # an entry imported from this very record (its fingerprint is stored) adds nothing, whatever the
                    # registry wrote in its place; any other record is compared field by field with the entry
                    diff = [] if old.get("import_digest") == digest else _differences(meta, old["meta"], ids, old["ids"])
                    if diff:
                        out.append((key0 or k, "refused", f"its {kind} is recorded as {k!r}, which gives other details ("
                                    + "; ".join(diff) + "; export / ledger): the same work with corrected details, or "
                                    f"another work with a wrong {kind}; amend the entry, or correct the export"))
                    else:
                        out.append((key0 or k, "duplicate", f"already recorded as {k!r} (same {kind})"
                                    + (f" under the key {k!r}" if key0 and key0 != k else "")))
                continue
            look = [k for k in by_title.get((_title_fold(meta.get("title", "")), meta.get("year", "")), [])
                    if _looks_same(meta, entry_of(k)["meta"])]
            if key0 and key0.lower() in keys_low:
                k = keys_low[key0.lower()]
                if k not in look and _looks_same(meta, entry_of(k)["meta"]):
                    look.insert(0, k)
                if k not in look:
                    cap = "" if k == key0 else f" ({k!r} differs from it only in capitals, which BibTeX treats as one key)"
                    diff = _differences(meta, entry_of(k)["meta"], ids, entry_of(k)["ids"])
                    out.append((key0, "refused", f"the key {key0!r} is already used for a work that differs from this "
                                f"record{cap} ({'; '.join(diff) or 'title, year or first author'}; export / ledger): "
                                "rename it in the export, leave the key out to have one made, or amend the entry"))
                    continue
            if look:
                k = look[0]
                old = entry_of(k)
                diff = [] if old.get("import_digest") == digest else _differences(meta, old["meta"], ids, old["ids"])
                if not diff:
                    out.append((key0 or k, "duplicate", f"already recorded as {k!r} (same title, year, authors and "
                                "details" + (f"; the export calls it {key0!r})" if key0 and key0.lower() != k.lower() else ")")))
                else:
                    out.append((key0 or k, "refused", f"it looks like {k!r} (same title, year and first author) but "
                                f"gives other details ({'; '.join(diff)}; export / ledger): the same work with more or "
                                "corrected details, or a different work; amend the entry, or give the export an "
                                "identifier or another key"))
                continue
            key = key0 or make_key(c, set(keys_low.values()) | reserved)
            source, typed = f"import ({cfmt})", []
            if resolve and not (ids.get("doi") or ids.get("arxiv")):
                notes.append("no DOI or arXiv id, so nothing was looked up: the export's metadata is written as it is")
            if resolve and (ids.get("doi") or ids.get("arxiv")):
                try:
                    if ids.get("doi"):
                        reg, where, pub = resolve_doi(ids["doi"][0], fetch=fetch_doi), "doi.org", ""
                    else:
                        reg, pub = resolve_arxiv(ids["arxiv"][0], fetch=fetch_arxiv)
                        where = "arxiv.org"
                        if meta.get("container") and not _is_preprint(meta):
                            notes.append("checked against its arXiv preprint for title and authors only; the journal, "
                                         f"year ({meta.get('year') or 'none'}; the preprint's is {reg.get('year')}), "
                                         "volume and pages are the export's and were not checked")
                            reg = {k: v for k, v in reg.items() if k in ("title", "authors")}
                except Exception as e:                    # network or registry failure: this entry is not written
                    out.append((key, "refused", f"lookup failed: {' '.join(str(e).split())[:160]}"))
                    continue
                reg_main = reg.pop("_main_title", "")
                bad = []
                if meta.get("title") and reg.get("title") and not _titles_agree(meta["title"], reg["title"], reg_main):
                    bad.append("title")
                for k in ("year", "volume", "issue"):
                    if meta.get(k) and reg.get(k) and fold(str(meta[k])) != fold(str(reg[k])):
                        bad.append(k)
                if meta.get("pages") and reg.get("pages") and not _pages_agree(meta["pages"], reg["pages"]):
                    bad.append("pages")
                if meta.get("authors") and reg.get("authors"):
                    mine = [fold(_family(a)["family"]) for a in meta["authors"]]
                    theirs = [fold(_family(a)["family"]) for a in reg["authors"]]
                    if where == "arxiv.org":    # arXiv gives each name as one string: see arxiv_names_agree
                        ok_ = arxiv_names_agree(meta["authors"], reg["authors"])
                    else:
                        ok_ = mine == theirs[:len(mine)]
                    if not ok_ or (len(mine) < len(theirs) and not meta.get("authors_partial")):
                        bad.append("authors")
                if bad:
                    parts = [f"{k}: export {meta.get(k)!r}, registry {reg.get(k)!r}" for k in bad if k != "authors"]
                    if "authors" in bad:
                        nm = lambda a: " ".join(x for x in (_family(a).get("given", ""), _family(a)["family"]) if x)
                        shown = [nm(a) for a in reg["authors"]] if where == "arxiv.org" else \
                            [_family(a)["family"] for a in reg["authors"]]
                        parts.append(f"authors: export {[_family(a)['family'] for a in meta['authors']]}, registry "
                                     f"{shown}")
                    out.append((key, "refused", f"the registry ({where}) disagrees: " + "; ".join(parts)))
                    continue
                if meta.get("pages") and reg.get("pages") and len(_page_range(meta["pages"])) > len(_page_range(reg["pages"])):
                    notes.append(f"the registry gives only the first page ({reg['pages']}); the export's range "
                                 f"{meta['pages']} was kept, and its last page was not checked")
                    reg.pop("pages")            # kept from the export, so a build warns about it
                differs = [f for f in ("container", "publisher") if meta.get(f) and reg.get(f)
                           and fold(meta[f]) != fold(reg[f])]
                if reg_main and meta.get("title") and _title_fold(meta["title"]) != _title_fold(reg["title"]):
                    differs.append("title (the export leaves out the registry's subtitle)")
                if meta.get("authors") and reg.get("authors") and where != "arxiv.org":
                    for a, b in zip(meta["authors"], reg["authors"]):
                        ga = fold(_family(a).get("given", "")).split()
                        gb = fold(_family(b).get("given", "")).split()
                        if ga and gb:
                            x, y = ga[0], gb[0]
                            if not (x == y or (len(x) == 1 and y.startswith(x)) or (len(y) == 1 and x.startswith(y))):
                                differs.append(f"given name of {_family(b)['family']}")
                if meta.get("type") and reg.get("type") and fold(meta["type"]).replace("journal article", "article journal") \
                        != fold(reg["type"]).replace("journal article", "article journal"):
                    differs.append("type")
                if differs:
                    notes.append("the export differs from the registry on " + ", ".join(differs)
                                 + "; the registry's value was written")
                if pub:
                    notes.append(f"arXiv records the published version as doi {pub}")
                if where == "arxiv.org" and not meta.get("authors") and reg.get("authors"):
                    names = ", ".join(" ".join(x for x in (_family(a).get("given", ""), _family(a)["family"]) if x)
                                      for a in reg["authors"])
                    notes.append(f"the export has no authors; arXiv lists {names}, but gives each as one string, so they "
                                 "were not written (where a family name begins would be a guess); add them with "
                                 "'sources amend --author'")
                    reg.pop("authors")
                if where == "arxiv.org" and meta.get("authors"):
                    reg.pop("authors", None)  # the export's names are split into family and given; arXiv's are not
                    if meta.get("authors_partial"):
                        notes.append("the export lists only some authors; arXiv's further names were not written, "
                                     "since arXiv does not split them into family and given names")
                typed = sorted(k for k in meta if k not in reg and k not in ("alt_titles", "type", "authors_partial")
                               and not (k == "authors" and where == "arxiv.org"))
                meta = {**meta, **reg}
                if reg.get("authors"):
                    meta.pop("authors_partial", None)
                source = f"registry ({where}); import ({cfmt})"
            entry = {"key": key, "ids": ids, "meta": meta, "meta_source": source, "meta_typed": typed,
                     "retrieval": {}, "excerpts": [], "note": "", "import_digest": digest}
            by_digest.setdefault(digest, key)
            e = clean_entry(entry)
            if not dry_run:
                led.add(entry)
            staged[key] = e
            for kind, vals in e["ids"].items():
                for v in vals:
                    n = _ID_NORM[kind](v) if kind in _ID_NORM else ""
                    if n:
                        staged_ids.setdefault((kind, n), key)
            keys_low[key.lower()] = key
            by_title.setdefault((_title_fold(e["meta"].get("title", "")), e["meta"].get("year", "")), []).append(key)
            detail = source + (f"; fields the registry lacks, kept from the export: {', '.join(typed)}" if typed else "")
            out.append((key, "added", "; ".join([detail] + notes)))
        except LedgerError as e:
            out.append(((c.get("key") or "(no key)"), "refused", str(e)))
        except (TypeError, ValueError, KeyError, AttributeError) as e:
            out.append(((c.get("key") or "(no key)"), "refused", f"cannot be read as an entry ({type(e).__name__}: {e})"))
    return out


# ---------------------------------------------------------------- reading citations out of text
_DOI_RE = re.compile(r"(?:https?://(?:dx\.)?doi\.org/|\bdoi:\s*)?\b(10\.\d{4,9}/[^\s\"<>{}\\\u201c\u201d\u2018\u2019]+)", re.I)
_ARXIV_RE = re.compile(r"(?:\barXiv:?\s*|arxiv\.org/(?:abs|pdf)/)(\d{4}\.\d{4,5}(?:v\d+)?|[a-z\-]+(?:\.[A-Z]{2})?/\d{7}(?:v\d+)?)", re.I)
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
    return re.compile(r"(?<![A-Za-z/])(?P<r>(?:" + alts + r")(?:\s*/\s*[A-Z]{1,4})*[\s\-/]?(?:[A-Z]{1,3}[\-\s])?"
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


_HEAD_WORDS = (r"(?:references?|reference\s+list|bibliograph(?:y|ies|ie)|bibliograf[ií]a|literature(?:\s+cited)?|"
               r"literaturverzeichnis|literatur|literatura|r[ée]f[ée]rences(?:\s+bibliographiques)?|referencias|"
               r"refer[êe]ncias|riferimenti(?:\s+bibliografici)?|works\s+cited|works\s+consulted|cited\s+works|"
               r"sources(?:\s+cited)?|citations|notes|endnotes|footnotes|further\s+reading|selected\s+bibliography|"
               r"(?:references|notes)\s+(?:and|&)\s+(?:notes|references)|references\s+cited|"
               r"references\s+(?:and|&)\s+further\s+reading|works\s+referenced|sources\s+consulted|reading\s+list|"
               r"quellen(?:verzeichnis)?|referenze|bronnen|kaynaklar|\u53c2\u8003\u6587\u732e|"
               r"\u0441\u043f\u0438\u0441\u043e\u043a\s+\u043b\u0438\u0442\u0435\u0440\u0430\u0442\u0443\u0440\u044b|"
               r"\u0431\u0438\u0431\u043b\u0438\u043e\u0433\u0440\u0430\u0444\u0438\u044f)")
_REF_HEAD = re.compile(
    r"^\s*(?:#{1,6}\s*|\\(?:sub)*section\*?\{|\\chapter\*?\{|\*\*|__|<h[1-6][^>]*>\s*)?\s*(?:\d+(?:\.\d+)*\.?\s+)?"
    r"(?:selected\s+|cited\s+)?" + _HEAD_WORDS + r"\s*[.:]?\s*(?:\*\*|__)?\}?\s*[.:]?\s*(?:</h[1-6]>)?\s*"
    r"(?:\\[A-Za-z]+\*?(?:\[[^\]]*\])?(?:\{[^{}]*\})*\s*)*$", re.I)   # '\section*{References}\small' too
_ANY_HEAD = re.compile(r"^\s*(?:#{1,6}\s+\S|\\(?:sub)*section\*?\{|\\chapter\*?\{|\\end\{document\}|<h[1-6][\s>])", re.I)
_ITEM = re.compile(r"^\s*(?:\\item\b|\\bibitem(?:\[[^\]]*\])?\{[^}]*\}|[-*\u2022]\s+|\[\d+\]\s*|\d{1,3}[.)]\s+|"
                   r"\[\^[^\]]+\]:\s*)")
_LATEX_LINE = re.compile(r"\\(?:begin|end|small|footnotesize|normalsize|raggedright|setlength|vspace|noindent)\b")
_UPI = r"[^\W\d_]"                                       # any letter
_REF_START = re.compile(                                 # a line that opens a reference with an author list
    r"^\s*(?:"
    rf"(?:{_UPI}[\w'\u2019\-]*\s+){{0,3}}{_UPI}[\w'\u2019\-]*,\s+(?:{_UPI}\.|{_UPI}[\w'\u2019\-]+[,.])"   # Family, I. / Family, Given,
    rf"|(?:{_UPI}\.\s*(?:-\s*{_UPI}\.\s*)?){{1,3}}\s*(?:{_UPI}[\w'\u2019\-]+\s+){{0,3}}{_UPI}[\w'\u2019\-]+\s*(?:,|and\b|&)"   # I. Family,
    rf"|(?:{_UPI}[\w'\u2019\-]+\s+){{1,4}}[A-Z]{{1,3}}[,.]"                                               # Family IN,
    r")")
_REF_ANY = re.compile(rf"^\S[^\n]{{0,160}}?(?:\((?:{_YEAR}[a-z]?|n\.\s?d\.|in press)[^)]*\)|\b{_YEAR}[a-z]?\.)")


def _is_label(line):
    """A group label between reference lists ('External:', 'Programme records (on Zenodo):'): six words or
    fewer ending in a colon, with no digit, no full stop inside and no link. Anything else in a reference
    section is read as a reference, so that nothing written there is dropped."""
    st = line.strip().strip("*_").strip()
    return (st.endswith(":") and len(st.split()) <= 6 and not re.search(r"\d|doi|https?://", st, re.I)
            and "." not in st[:-1])


_ANYYEAR = re.compile(rf"(?<!\d){_YEAR}[a-z]?(?!\d)|\bn\.\s?d\.|\bno\s+date\b|\bin\s+press\b|\bforthcoming\b", re.I)
_ENDS_LINK = re.compile(r"(?:https?://\S+|\b10\.\d{4,9}/\S+|\barXiv:\S+)$")


def _complete(cur):
    """Whether the entry read so far is a whole reference, so that the next line, even with no marker or
    blank line before it, starts another one: it ends with a link, or it ends with a full stop and has a
    year with the title on one side of it. An author list and a year alone ('Hartwell, B. (2016).') is
    only the head of a reference wrapped onto the next line."""
    t = cur.rstrip()
    if _ENDS_LINK.search(t):
        return True
    if not t.endswith((".", ">")):
        return False
    m = _ANYYEAR.search(t)
    if not m:
        return False
    if len(t[m.end():].split()) >= 3:
        return True
    ale = _author_list_end(t)
    return not (ale is not None and m.start() - ale <= 3)


_LINK_LEAD = re.compile(r"\s*(?:available\s+(?:at|from|online)|retrieved|accessed|\[online\]|online|url|doi|https?://|"
                        r"10\.\d{4,9}/|arxiv|isbn|pmid|pmcid)\b", re.I)


def _starts_ref(lines, j, cur=""):
    l = lines[j]
    if cur and _LINK_LEAD.match(l):
        return False                                    # 'Available at: https://...' ends the reference above it
    head = re.split(r"(?i)\b(?:available\s+(?:at|from|online)|retrieved|accessed|\[online\]|doi:?|https?://)", l)[0]
    if cur and len(_URL_RE.sub("", _DOI_RE.sub("", head)).split()) < 4 and not _REF_START.match(l):
        return False                                    # 'Example Repository. https://doi.org/...': the tail of the one above
    if cur:
        return _complete(cur) and not l[:1].isspace() and len(l.split()) >= 3 and \
            bool(_REF_START.match(l) or _REF_ANY.match(l) or (_ANYYEAR.search(l) or _DOI_RE.search(l) or _URL_RE.search(l))
                 and bool(re.match(r"[\"\u201c\u2018'(\[]?[^\W\d_a-z]", l.strip())) and not _REPORTISH.match(l.strip()))
    if _REF_START.match(l):
        return True
    prev = lines[j - 1].rstrip() if j else ""
    return bool(_REF_ANY.match(l)) and not l[:1].isspace() and (not prev or prev.endswith((".", ">")))


def _is_ref_head(line):
    """A reference-section heading, after Unicode compatibility folding (full-width letters), with
    zero-width characters, spaced-out letters, '=== ... ===', '{#id}', '.. rubric::', a section number
    ('VII.', 'A.') or 'Appendix:' taken off."""
    t = unicodedata.normalize("NFKC", line).replace("\u200b", "").replace("\u200c", "").replace("\ufeff", "")
    if re.fullmatch(r"\s*(?:\w\s){3,}\w\s*", t):
        t = re.sub(r"\s", "", t)
    t = re.sub(r"^\s*(?:={2,}|\.\.\s+rubric::)\s*|\s*={2,}\s*$|\s*\{#[^}]*\}\s*$", "", t)
    t = re.sub(r"^(\s*(?:#{1,6}\s*)?)(?:appendix(?:\s+[A-Z0-9]{1,3})?\s*[:.\-]\s*|[IVXLC]{1,6}\.\s+|[A-Z]\.\s+)", r"\1",
               t, flags=re.I)
    return bool(_REF_HEAD.match(t))


def split_references(text):
    """(body, [(line_no, entry_text)]): every reference section of the text, as separate entries.
    Every line of a reference section is part of an entry unless it is a group label; a line that
    opens a reference starts a new entry even with no marker or blank line before it. Prose that does
    not look like a reference goes back to the body, where its citations are read."""
    lines = text.split("\n")
    starts = [i for i, l in enumerate(lines) if _is_ref_head(l) or "\\begin{thebibliography}" in l]
    if not starts:
        return text, []
    used, entries = set(), []
    for start in starts:
        if start in used:
            continue
        end = next((j for j in range(start + 1, len(lines)) if _ANY_HEAD.match(lines[j]) or j in starts
                    or "\\end{thebibliography}" in lines[j]), len(lines))
        used |= set(range(start, end))                  # line indexes removed from the body
        _read_section(lines, start, end, used, entries)
    body = "\n".join(l if i not in used else "" for i, l in enumerate(lines))
    return body, entries


def _read_section(lines, start, end, used, entries):
    block = list(range(start + 1, end))
    cur, cur_line = [], None

    def flush():
        nonlocal cur, cur_line
        if cur and " ".join(cur).strip():
            entries.append((cur_line, " ".join(x.strip() for x in cur)))
        cur, cur_line = [], None

    texts = [lines[i] for i in block]
    for n, i in enumerate(block):
        l = lines[i]
        st = l.strip()
        if not st or _LATEX_LINE.match(st):
            flush()
            continue
        m = _ITEM.match(l)
        if m:
            flush()
            cur, cur_line = [l[m.end():]], i + 1
            continue
        if _is_label(l):
            flush()
            continue
        if cur and not _starts_ref(texts, n, " ".join(x.strip() for x in cur)):
            if _complete(" ".join(x.strip() for x in cur)) and not _ANYYEAR.search(l) and not _DOI_RE.search(l) \
                    and not _REF_START.match(l) and len(l.split()) >= 8:
                flush()                                 # prose after a finished reference: back to the body
                used.discard(i)
                continue
            cur.append(l)                               # a wrapped line of the entry being read
            continue
        if not cur and not _starts_ref(texts, n) and not _DOI_RE.search(l) and not re.search(_YEAR, l):
            para = []                                   # the rest of this paragraph, up to a blank line or marker
            for t in texts[n + 1:]:
                if not t.strip() or _ITEM.match(t) or _is_label(t):
                    break
                para.append(t)
            if not any(_DOI_RE.search(t) or re.search(_YEAR, t) for t in para[:4]):
                used.discard(i)                         # prose with no year or link: back to the body
                continue
        flush()
        cur, cur_line = [l], i + 1
    flush()


def _ids_in(s, prefixes):
    found = []
    for m in _DOI_RE.finditer(s):
        d = m.group(1)
        parts = d.split("](", 1) if "](" in d else [d]       # a Markdown link [doi](url): text and target both
        for k, d in enumerate(parts):
            d = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/)", "", d, flags=re.I)
            if "]" in d and "[" not in d:
                d = d.split("]", 1)[0]
            if ")" in d and d.count(")") > d.count("("):
                d = d[:d.rindex(")")] if k else d
            if re.match(r"10\.\d{4,9}/\S", d):
                found.append(("doi", norm_doi(d), m.group(0) if len(parts) == 1 else d))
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
    "Founded Born Died Circa Ca Approx About Around Here There Now Then When Today Yesterday FY CY Fiscal").split()}
_EVENT_HEADS = {fold(w) for w in (      # a bracket opening with one of these names an event or a thing, not an author
    "Hurricane Storm Typhoon Cyclone Tropical Operation Project Windows Apollo Gemini Artemis Mission Building Room "
    "Lake Mount Fort Camp Route Highway Interstate Flight Battle War Treaty Act Super Expo Olympics Covid "
    "Unit Station Reactor Plant Ship USS HMS").split()}
_YFORM = rf"(?P<y>{_YEAR})(?P<s>[a-z])?(?:\s*/\s*(?P<y2>{_YEAR}))?|(?P<nd>n\.\s?d\.|no\s+date|undated)|(?P<ip>in\s+press|forthcoming)"


def _auth(name):
    return (rf"(?P<a1>{name})(?:(?P<more>(?:\s*,\s*{name})*\s*,?\s+(?:and|&)\s+(?P<a2>{name}))"
            rf"|(?P<etal>\s+et\s+al\.?))?")


_NARR = re.compile(_auth(_NAME) + rf"\s*[(\[](?:{_YFORM})(?:,\s*(?:p|pp)\.?\s*[\w\-\u2013]+)?[)\]]")
_PAREN = re.compile(r"[(\[]([^()\[\]]*)[)\]]")
_PART = re.compile(rf"^\s*(?:(?i:see|e\.g\.|cf\.|also|i\.e\.)[,\s]+)*{_auth(_NAMEW)}\s*,?\s+(?:{_YFORM})"
                   r"(?:\s*,\s*(?i:p|pp|ch|sec|table|fig)\.?\s*[\w\-\u2013.]+)?\s*$")
_CITECMD = re.compile(r"\\[A-Za-z]*[Cc]ite[A-Za-z]*\*?((?:\s*\([^()]*\))*(?:\s*\[[^\]]*\])*(?:\s*\{[^{}]*\}"
                      r"(?:\s*\[[^\]]*\])*)+)")
_LATEX_HINT = re.compile(r"\\[A-Za-z]*[Cc]ite[A-Za-z]*\*?\s*[\[{]|\\begin\{|\\section|\\documentclass")
_YEARISH = re.compile(rf"\b{_YEAR}[a-z]?\b|\bn\.\s?d\.|\bno\s+date\b|\bin\s+press\b", re.I)


def _is_name(w):
    return bool(w) and w[0].isupper() and fold(w) not in _NOT_NAMES and len(fold(w)) > 1


def _family_of(name):
    """'van der Berg' stays whole; 'World Health Organization' stays whole; a plain name is itself."""
    return name.strip()


def _cite_from_match(m, name=None):
    y = m.group("y") or ""
    form = "range" if m.group("y2") else ("nd" if m.group("nd") else ("press" if m.group("ip") else "year"))
    co = []
    if m.group("more"):
        co = [x.strip() for x in re.split(r"\s*,\s*(?:and\s+|&\s*)?|\s+(?:and|&)\s+", m.group("more")) if x.strip()]
    return {"a1": m.group("a1"), "a2": m.group("a2"), "co": co, "y": y, "s": m.group("s") or "", "form": form,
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


def _author_years(sentence, prefixes=(), orgs=()):
    """[(raw text, fields)] for every author-year citation read in the sentence, and the spans of every
    bracket that looks like a citation but could not be read (so it can be listed, not dropped).
    orgs: recorded organisation names with commas in them, read whole before a bracket is split at commas."""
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
        for org in orgs:                                   # '(Northfield Institute of Testing, Standards, and ..., 2010)'
            om = re.match(re.escape(org) + rf",?\s+(?:(?P<y>{_YEAR})(?P<s>[a-z])?|(?P<nd>n\.\s?d\.))\s*(?:[;]|$)",
                          inner.strip(), re.I)
            if om:
                out.append((om.group(0).rstrip("; "), {"a1": org, "a2": None, "co": [], "y": om.group("y") or "",
                            "s": om.group("s") or "", "form": "nd" if om.group("nd") else "year", "etal": False}))
                inner = inner.strip()[om.end():]
                got = True
                break
        for part in (_split_parts(inner) if inner.strip() else []):
            pm = _PART.match(part)
            if pm and fold(pm.group("a1").split()[0]) in _EVENT_HEADS:
                unread.append(part.strip())                # '(Hurricane Ellis, 2011)': listed, not judged
                got = True
                continue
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


def _clean_title_text(t):
    return _REPORTISH.sub(" ", _URL_RE.sub(" ", _DOI_RE.sub(" ", t)))


def _title_places(ref):
    """Where a reference's title can stand, as (kind, text): a quoted title; the sentence after
    '(year).'; the text before '(year)' when no author list is there (an author-less work); the
    sentence after the author list; the sentence after a bare 'Year.' (Chicago author-date)."""
    out = []
    for q in list(re.finditer(r"[\"“‘]([^\"”’]{2,}?)[,.]?[\"”’]", ref)) + \
            list(re.finditer(r"(?<![\w'])'([^']{8,}?)[,.]?'(?![\w'])", ref)):
        if not re.match(r"\s*(?:https?://|doi:|10\.\d)", q.group(1), re.I):     # a quoted link is not a title
            out.append(("quoted", q.group(1)))
    m = re.search(rf"[(\[](?:{_YEAR}[a-z]?|n\.\s?d\.|no date|in press)(?:,[^()\[\]]*)?[)\]]\.?\s*(.*?)(?:\.(?:\s|$)|$)", ref)
    if m:
        out.append(("after year", m.group(1)))
        before = ref[:m.start()].strip()
        if before and not _listed_families(before + " ") and not _first_author(ref):
            out.append(("before year", before))
    span = _author_list_end(ref)
    if span:
        rest = re.sub(rf"^\s*[(\[]?(?:{_YEAR}[a-z]?|n\.\s?d\.)[)\]]?\.?\s*", "", ref[span:])
        if not re.match(r"\s*(?:and|&)\b", rest):          # the list goes on in another form (MLA): not read
            s2 = re.match(r"\s*(.+?)(?:\.(?:\s|$)|$)", rest)
            if s2:
                out.append(("after authors", s2.group(1)))
    b = re.search(rf"(?:^|\.\s)(?:{_YEAR}[a-z]?)\.\s+(.+?)(?:\.(?:\s|$)|$)", ref)
    if b:
        out.append(("after bare year", b.group(1)))
    # a title ends before '; Publisher' (ACS) or a closing '(Publisher, Year)' (Nature)
    out = [(k, re.sub(r"\s*\([^()]*\)\s*$", "", t.split(";")[0])) for k, t in out]
    return [(k, t) for k, t in out           # a place that holds only a link or identifier is not a title
            if not re.fullmatch(r"\s*(?:https?://\S+|doi:\s*\S+|10\.\d{4,9}/\S+|arXiv:\s*\S+|\[online\].*|"
                                r"available\s+(?:at|from).*)\s*", t, re.I)]


def _second_sentence(ref):
    """The sentence after the first full stop that does not close an initial (a last resort)."""
    for m in re.finditer(r"\.\s+", ref):
        before = ref[:m.start()].split()
        if before and re.fullmatch(r"[^\W\d_](?:\.[^\W\d_])*", before[-1].rstrip(".")) and len(before[-1].rstrip(".")) <= 3 \
                and before[-1].rstrip(".").isupper():
            continue
        s2 = re.match(r"(.+?)(?:\.(?:\s|$)|$)", ref[m.end():])
        return s2.group(1) if s2 else ""
    return ""


def _stem(ws):
    return {w[:-1] if len(w) > 4 and w.endswith("s") else w for w in ws}


def _twords(t):
    return _stem(_sig_words(_clean_title_text(t)) - _GENERIC)


def _title_fits(e, words):
    """The words of a title as written fit the recorded title (or an alternative title): none is
    foreign to it, and they cover at least 80% of it, or of its main title before a colon."""
    m = e["meta"]
    for t in [m.get("title", "")] + list(m.get("alt_titles") or []):
        rec = _twords(t)
        if not rec:
            continue
        if words - rec:
            continue
        main = _twords(t.split(":")[0]) if ":" in t else set()
        if len(words & rec) >= 0.8 * len(rec) or (main and len(words & main) >= 0.9 * len(main)):
            return True
    return False


def _title_ratio(e, ref_text):
    w = _sig_words(e["meta"].get("title", ""))
    return len(w & _sig_words(ref_text)) / len(w) if w else 0.0


def _title_agrees(e, ref_text):
    """None if there is nothing to compare; else True/False. Each place a title can stand is read; the
    title agrees if any of them fits the recorded title closely (no foreign word, 80% of its words). If
    a title place holds words and none fits, it disagrees. A place that holds only a report number or a
    description such as 'Test series report' is not a title. With no title place at all, the words left
    once the recorded authors, journal, publisher and identifiers are removed are compared instead."""
    m = e["meta"]
    if not any(_twords(t) for t in [m.get("title", "")] + list(m.get("alt_titles") or [])):
        return None
    raw = _title_places(ref_text)
    places = [(k, _twords(t), bool(_clean_title_text(t).strip(" .,;:"))) for k, t in raw]
    filled = [(k, w) for k, w, _ in places if w]
    if any(_title_fits(e, w) for _, w in filled):
        return True
    if filled:
        return False
    if any(text for _, _, text in places):      # only a description where a title goes ('Test series report')
        return None
    known = set()
    for a in m.get("authors") or []:
        known |= set(fold(a.get("family", "")).split()) | set(fold(a.get("given", "")).split())
    for f in ("container", "publisher"):
        known |= _sig_words(m.get(f, ""))
    w2 = _stem(_sig_words(_clean_title_text(_second_sentence(ref_text))) - known - _GENERIC)
    if w2:
        return _title_fits(e, w2)
    have = _stem(_sig_words(_clean_title_text(ref_text)) - known - _GENERIC
                 - {"https", "http", "available", "online", "accessed", "retrieved"})
    if len(have) < 3:
        return None
    rec = _twords(m.get("title", ""))
    return len(have & rec) >= 0.5 * len(rec)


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
    one = re.match(rf"(?:{_INI})\s*((?:(?:{_PARTICLES})\s+)*[^\W\d_][\w'\u2019\-]+)\.\s", s)
    if one and _is_name(one.group(1).split()[-1]):
        return one.group(1)                                  # 'C. Mooney. Title.' (abbrv, plain: one author)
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
    if len(ft) > 1 and _is_initials(ft[0]):                            # IEEE: 'B. Hartwell', 'B. R. van der Berg'
        rest = ft[:]
        while len(rest) > 1 and _is_initials(rest[0]):
            rest = rest[1:]
        if re.fullmatch(rf"(?:(?:{_PARTICLES})\s+)*\S+", " ".join(rest)):
            fam = " ".join(rest)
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


def _author_list_end(ref):
    """Where the author list at the start of a reference ends, for the forms 'Family, I.', 'I. Family'
    and 'Family IN' (with 'et al.' after it); None for any other form."""
    lead = len(ref) - len(re.sub(r"^\W+", "", ref))
    s = ref[lead:]
    for one in (_FI, _IF, _VF):
        unit = one.replace("(?P<f>", "(?:")
        m = re.match(rf"{unit}(?:{_SEP}(?:\.\s\.\s\.\s)?{unit})*(?:,?\s*et\s+al\.?)?[,.]?", s)
        if m and m.end() >= 4 and any(_is_name(x.group("f").split()[-1]) for x in re.finditer(one, m.group(0))):
            return lead + m.end()
    return None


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


def _second_reference(ref):
    """The start of a second reference inside one entry ('... 29. https://doi.org/x Brightwater, Lena, and
    ...', '...; see also Moss, K. (2014)', 'Also: Moss K. ...', '(reprinted in Brightwater, L., 2014'): an
    author list after a sentence end, a semicolon, a colon or 'in'/'see'/'also', past the first year, with a
    year after it. '' when there is none."""
    y = _ANYYEAR.search(ref)
    if not y:
        return ""
    for m in re.finditer(r"(?:[.;:)\]]|\S/\S+)\s+(?:(?:see\s+also|see|also|reprinted\s+in|in)[:\s]+)?|"
                         r"\(\s*(?:(?:see\s+also|see|also|reprinted\s+in|in)\s+)?|\b(?:see\s+also|also|reprinted\s+in)[:\s]+",
                         ref, re.I):
        p = m.end()
        if p <= y.end() or p >= len(ref) - 10:
            continue
        rest = ref[p:]
        if (_REF_START.match(rest) and (_author_list_end(rest) or re.match(rf"\s*{_FI}", rest)
                                        or re.match(r"[^\W\d_][\w'\-]+,\s+[^\W\d_][\w'\-]+[,.]", rest))
                and _ANYYEAR.search(rest[:220])):
            return rest[:40]
    return ""


def check_reference(led, ref, line, require_read=False):
    prefixes = set(report_series()) | led.report_prefixes()
    ids = _ids_in(ref, prefixes)
    c = Citation(ref if len(ref) <= 160 else ref[:157] + "...", "reference", line, in_references=True)
    blocks = re.findall(rf"\((?:{_YEAR}[a-z]?|n\.\s?d\.)\)\.", ref)
    second = _second_reference(ref)
    if len(blocks) > 1 or second:
        c.reason = (f"the entry seems to hold two references ({', '.join(blocks) if len(blocks) > 1 else second!r}); "
                    "split it so each is checked on its own")
        return c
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
    yform = re.search(rf"\((?:(?P<nd>n\.\s?d\.|no\s+date)|(?P<ip>in\s+press|forthcoming)|"
                      rf"(?P<rg>{_YEAR}\s*[\-\u2013/]\s*{_YEAR}))\)", ref, re.I)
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
            wrong = [k for k in sorted(common) if (year and led.entries[k]["meta"].get("year") not in (None, year))
                     or _title_agrees(led.entries[k], ref) is False]
            if not fits and len(wrong) == len(common):
                c.label, c.reason = CONTRADICTED, ", ".join(t for t, _ in matched) + \
                    f" is recorded for {', '.join(sorted(common))}, but the reference's title and year fit none of them"
                return c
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
    if yform and yform.group("nd") and e["meta"].get("year"):
        problems.append(f"no date given, ledger has {e['meta']['year']}")
    if suffix and e["meta"].get("year") and not problems:
        same = led.by_author_year((e["meta"].get("authors") or [{"family": ""}])[0]["family"], e["meta"]["year"])
        if len(same) > 1:
            order = sorted(same, key=lambda k: fold(led.entries[k]["meta"].get("title", "")))
            want = chr(ord("a") + order.index(key)) if key in order else ""
            if want and want != suffix:
                problems.append(f"year suffix '{suffix}', but by the ledger's order (title) {key} is {e['meta']['year']}{want}")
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
    elif yform and (yform.group("ip") or yform.group("rg")):
        c.label, c.reason = NOT_CHECKED, (f"{key} by its other details, but the year is given as "
                                          f"{yform.group(0)}, which the code does not judge")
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


def _same_name(recorded, cited):
    """'Pemberton-Vale' and 'Pemberton Vale' match; a cited last word matches a recorded multi-word name."""
    r, c = fold(recorded), fold(cited)
    return bool(c) and (r == c or r.endswith(" " + c) or (" " not in c and r.split()[-1:] == [c]))


def _check_author_year(led, raw, f, n):
    a1 = f["a1"].strip()
    two = re.match(r"(.+?)\s+(?:and|&)\s+(.+)$", a1)
    if two and not f.get("a2") and not led.by_author(a1) and led.by_author(two.group(1)):
        f = {**f, "a1": two.group(1), "a2": two.group(2), "co": [two.group(2)] + list(f.get("co") or [])}
        a1 = f["a1"]
    c = Citation(raw.strip(), "author-year", n)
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
    names = [x for x in (f.get("co") or ([f["a2"]] if f["a2"] else [])) if x]
    if (names or f["etal"]) and cands:
        keep, why = [], ""
        for k in cands:
            m = led.entries[k]["meta"]
            au = m.get("authors") or []
            if m.get("authors_partial"):
                keep.append(k)
                continue
            missing = [x for x in names if not any(_same_name(a["family"], x) for a in au[1:])]
            if missing:
                why = f"the recorded {fam} {year or 'n.d.'} does not list {', '.join(missing)} as an author"
            elif f["etal"] and len(au) == 1:
                why = f"cites '{fam} et al.', but the recorded {fam} {year or 'n.d.'} has one author"
            else:
                keep.append(k)
        if not keep:
            c.label, c.reason = CONTRADICTED, why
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


_BODY_YEAR = re.compile(rf"\((?:{_YEAR}[a-z]?|n\.\s?d\.|in\s+press|forthcoming)\)|(?<!\d){_YEAR}[a-z]?(?!\d)|\b10\.\d{{4,9}}/")


def _body_ref(line):
    """A line of the body that is itself a reference: it opens with an author list in one of the usual
    forms and has a year or DOI, and five words or more."""
    st = line.strip()
    ale = _author_list_end(st)
    if ale is not None and not re.match(r"\s*(?:[(\[]|[\"\u201c\u2018'0-9]|[^\W\d_a-z]|et\s+al)", st[ale:]):
        return False                                   # 'Mendez, R., the treasurer, reported ...': prose
    return (len(st.split()) >= 5 and bool(_REF_START.match(st)) and bool(_BODY_YEAR.search(st))
            and (ale is not None or bool(re.match(rf"\s*{_FI}", st))))


_OPENERS = {"the", "a", "an", "we", "this", "these", "those", "it", "its", "in", "our", "they", "there", "here",
            "however", "as", "for", "on", "at", "to", "if", "when", "while", "since", "results", "i", "you", "he",
            "she", "after", "before", "during", "all", "each", "both", "some", "most", "many", "one", "two", "data"}


def _loose_ref(p):
    """A paragraph of the body that is a reference in a form with no author-initials pattern ('Agency.
    Title. Report. Publisher; 2007.', 'Delgado, Avery J. 1999. Title.'): it opens like a reference,
    has a year or identifier, and is made of three or more short parts closed by full stops."""
    words = p.split()
    if not 5 <= len(words) <= 120 or not (_ANYYEAR.search(p) or _DOI_RE.search(p)):
        return False
    if not (_REF_ANY.match(p) or _REF_START.match(p)):
        return False
    y = _ANYYEAR.search(p)
    if y and not re.match(r"[a-z]?(?:\)?[.,;:]|\)\s+[\"\u201c\u2018'A-Z])", p[y.end():]):
        return False                                    # 'Hartwell and Novak (2016) measured it': prose
    segs = [x for x in re.split(r"(?<=[.\u201d\"])\s+", p) if x.strip()]
    first = re.sub(r"[^\w\s]", " ", segs[0]).split()
    return len(segs) >= 3 and len(first) <= 12 and bool(first) and fold(first[0]) not in _OPENERS


def _id_ref(p):
    """A short paragraph of the body that ends with an identifier, in two or more parts ('Title. DOI: 10...'):
    it may be a reference that opens with its title."""
    p = p.strip()
    segs = [x for x in re.split(r"(?<=[.\u201d\"])\s+", p) if x.strip()]
    return len(p.split()) <= 30 and len(segs) >= 2 and bool(re.search(
        r"(?:https?://\S+|\b10\.\d{4,9}/\S+|arXiv:\S+)$", p))


_CITE_ANY = re.compile(r"\\[A-Za-z]*[Cc]ite[A-Za-z]*\*?((?:\s*\([^()]*\))*(?:\s*\[[^\]]*\])*(?:\s*\{(?:[^{}%]|(?<=\\)%|%[^\n]*\n)*\}"
                       r"(?:\s*\[[^\]]*\])*)+)")
_PANDOC_GROUP = re.compile(r"\[([^\[\]]{0,2000}?(?<![\w.@])-?@[\w{][^\[\]]{0,2000}?)\]")
_PANDOC_KEY = re.compile(r"(?<![\w.@])-?@(?:\{([^{}]+)\}|(\w(?:[\w:.#$%&+?<>~/\-]*\w)?))")
_PANDOC_INTEXT = re.compile(r"(?<![\w.@\[\\])@(?:\{([^{}]+)\}|(\w(?:[\w:.#$%&+?<>~/\-]*\w)?))")


def _comment_spans(text):
    """Spans of LaTeX comments: from an unescaped % to the end of its line, but not inside \\url{} or
    \\href{}, where % is a literal character."""
    masked = re.sub(r"\\(?:url|href|path|nolinkurl)\{(?:[^{}]|\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\})*\}|\\(?:verb|lstinline|mintinline\{[^{}]*\})\*?"
                    r"(?:([^\w\s{])(?:(?!\1)[^\n])*\1|\{[^{}\n]*\})", lambda m: "x" * len(m.group(0)), text)
    return [(m.start(), m.end()) for m in re.finditer(r"(?<!\\)%[^\n]*", masked)]


def _prepare_latex(text, comments):
    """Cite commands rewritten on one line each (keys split over lines, or by a '%' line join, are kept
    whole; the newlines are kept after the command, so line numbers do not move); a cite command inside a
    comment is not read; then, in a real LaTeX file, the comments are removed. A thebibliography written
    on one line gets each \\bibitem on its own line."""
    spans = _comment_spans(text) if comments else []
    def norm(m):
        if any(a <= m.start() < b for a, b in spans):
            return m.group(0)
        g = m.group(0)
        g2 = re.sub(r"(?<!\\)%[^\n]*\n[ \t]*", "", g) if comments else g
        head = g2[:g2.index(m.group(1)[:1]) if m.group(1) else len(g2)]
        body = re.sub(r"\{([^{}]*)\}", lambda b: "{" + ",".join(x.strip() for x in b.group(1).split(",")) + "}",
                      g2[len(head):])
        return head + re.sub(r"\s*\n\s*", " ", body) + "\n" * g.count("\n")
    out = _CITE_ANY.sub(norm, text)
    # a Pandoc citation group split over lines is put on one line (its newlines kept after it)
    out = re.sub(r"\[[^\[\]]{0,2000}?@[^\[\]]{0,2000}?\]", lambda m: m.group(0) if "\n" not in m.group(0) else
                 re.sub(r"\s*\n\s*", " ", m.group(0)) + "\n" * m.group(0).count("\n"), out)
    if comments:
        spans = _comment_spans(out)
        for a, b in reversed(spans):
            out = out[:a] + out[b:]
    out = re.sub(r"(\\begin\{thebibliography\}(?:\{[^{}]*\})?)[ \t]*(?=\S)", r"\1\n", out)
    out = re.sub(r"(?<=\S)[ \t]*(\\item\b|\\end\{(?:itemize|enumerate|description)\})", r"\n\1", out)
    out = re.sub(r"(\\(?:sub)*section\*?\{[^{}]*\}|\\begin\{(?:itemize|enumerate|description)\})[ \t]*(?=\S)", r"\1\n", out)
    out = re.sub(r"(?<=\S)[ \t]*(\\bibitem\b|\\end\{thebibliography\})", r"\n\1", out)
    return out


def _prepare_markup(text):
    """HTML lists and Markdown emphasis read as plain text: '<li>' starts a line, other tags and the
    emphasis marks around a title are removed, entities and Markdown escapes are undone."""
    import html as _html
    if re.search(r"<(?:li|ul|ol|p|i|b|em|strong|br)\b[^>]*>", text, re.I):
        text = re.sub(r"\s*<li\b[^>]*>\s*", "\n- ", text, flags=re.I)
        text = re.sub(r"</?(?:ul|ol|li|p|i|b|em|strong|span|div|cite|sup|sub|a)\b[^>]*>|<br\s*/?>", " ", text, flags=re.I)
        text = _html.unescape(text)
    def row(m):                                 # a Markdown table row: its longer cells, one per line
        cells = [c.strip() for c in m.group(1).split("|")]
        if all(re.fullmatch(r":?-{2,}:?|", c) for c in cells):
            return ""
        long = [c for c in cells if len(c.split()) >= 4]
        return "\n".join("- " + c for c in long) if long else " ".join(cells)
    text = re.sub(r"(?m)^[ \t]*\|(.*)\|[ \t]*$", row, text)
    text = re.sub(r"(?m)^[ \t]*(?:>[ \t]?)+", "", text)           # block quotes
    text = re.sub(r"(?<![\w*\\])(\*{1,2}|_{1,2})(?=[^\s*_])([^\n]*?[^\s\\])\1(?![\w*])", r"\2", text)
    return re.sub(r"\\([*_\[\]`<>#])", r"\1", text)


def _lift_notes(text):
    """Footnotes (\\footnote{...}, \\endnote{...}, Pandoc's ^[...]) read as paragraphs of their own, so a
    reference written in one is read as a reference. Their text is moved to the end; the lines before stay put."""
    notes = []
    out, i = [], 0
    for m in re.finditer(r"\\(?:footnote|endnote|footnotetext)\*?(?:\[[^\]]*\])?(?=\{)|\^\[", text):
        if m.start() < i:
            continue
        if m.group(0) == "^[":
            depth, j = 1, m.end()
            while j < len(text) and depth:
                depth += text[j] == "["
                depth -= text[j] == "]"
                j += 1
            body, end = (text[m.end():j - 1], j) if depth == 0 else (None, m.end())
        else:
            body, end = _braced(text, m.end())
        if body is None:
            continue
        out.append(text[i:m.start()] + " " + "\n" * body.count("\n"))
        notes.append(" ".join(body.split()))
        i = end
    out.append(text[i:])
    return "".join(out) + "".join("\n\n" + n for n in notes if n) + ("\n" if notes else "")


def _is_latex_doc(text):
    return bool(re.search(r"\\documentclass|\\begin\{document\}|\\begin\{thebibliography\}", text))


_RESIDUE = [
    ("a bracket with a year", re.compile(rf"[(\[][^()\[\]\n]*?(?<![\w]){_YEAR}[a-z]?(?!\d)[^()\[\]\n]*[)\]]")),
    ("a bracket with 'n.d.' or 'in press'", re.compile(r"[(\[][^()\[\]\n]*?\b(?:n\.\s?d\.|in\s+press|forthcoming)[^()\[\]\n]*[)\]]", re.I)),
    ("a numbered citation", re.compile(r"\[\d{1,3}(?:\s*[,\u2013\-]\s*\d{1,3})*\]|<sup>\s*\d|\[\^[^\]]+\]")),
    ("a name and page in brackets", re.compile(r"\([^\W\d_][\w'\u2019\-]+(?:\s+(?:and|&)\s+[^\W\d_][\w'\u2019\-]+|\s+et\s+al\.)?"
                                            r"\s+\d{1,4}(?:[\-\u2013]\d{1,4})?\)")),
    ("a reference section", re.compile(r"(?m)^.*\\begin\{thebibliography\}.*$")),
]


def _residue(text, seen):
    """seen: (line, text) of items already listed that are not quotes or keys; only those hide a residue item."""
    """Citation-like text that is not a citation key, for --keys-only: every bracket with a year or a
    page, every numbered citation or footnote mark, and every reference section, unless already listed."""
    masked = _CITE_ANY.sub(lambda m: " " * len(m.group(0)), text)
    masked = _PANDOC_GROUP.sub(lambda m: " " * len(m.group(0)), masked)
    out = []
    lines = masked.split("\n")
    for i, l in enumerate(lines, 1):
        if _REF_HEAD.match(l):
            out.append(Citation(l.strip(), "not-a-key", i, NOT_CHECKED, "a reference section: --keys-only accepts "
                                "only keyed citations, so a reference list is not trusted"))
            continue
        for what, rx in _RESIDUE:
            for m in rx.finditer(l):
                t = m.group(0).strip()
                if (i, t) in seen or any(t in x or x in t for (j, x) in seen if j == i and x):
                    continue
                out.append(Citation(t, "not-a-key", i, NOT_CHECKED, f"{what}, not a citation key (--keys-only)"))
                seen.add((i, t))
    return out


_MLA_CITE = re.compile(r"\(([^\W\d_a-z][\w'\u2019\-]+(?:\s+(?:and|&)\s+[^\W\d_][\w'\u2019\-]+|\s+et\s+al\.)?)"
                       r"\s+(\d{1,4}(?:[\-\u2013]\d{1,4})?)\)")
_NOT_AUTHORS = {fold(w) for w in ("figure", "fig", "figs", "table", "tables", "chapter", "section", "sec", "eq", "equation",
                                  "page", "pages", "appendix", "step", "phase", "level", "grade", "model", "version",
                                  "item", "rule", "article", "part", "volume", "vol", "box", "exhibit", "line", "lines",
                                  "case", "test", "run", "tier", "type", "group", "round", "week", "day", "year",
                                  "chart", "slide", "plate", "note", "notes", "column", "row", "unit", "lesson")}


# ---------------------------------------------------------------- the compiled record (the guaranteed check)
def _braced(s, i):
    """(content, end) of the balanced {...} that starts at s[i] == '{'; (None, i) if it does not close."""
    depth, j = 0, i
    while j < len(s):
        ch = s[j]
        if ch == "\\":
            j += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
        j += 1
    return None, i


_AUX_CMD = re.compile(r"\\(citation|abx@aux@cite|bibcite|@input|bibdata|bibstyle)(?=\{)")


def _aux_items(path):
    """(command, argument, line) for every \\citation, \\abx@aux@cite, \\bibcite, \\@input and \\bibdata
    of one .aux file, read with balanced braces ('\\citation{fa{ke}2020}' gives 'fa{ke}2020')."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    out = []
    for m in _AUX_CMD.finditer(text):
        line = text.count("\n", 0, m.start()) + 1
        arg, end = _braced(text, m.end())
        if arg is None:
            continue
        if m.group(1) == "abx@aux@cite" and end < len(text) and text[end] == "{":      # \abx@aux@cite{0}{key}
            arg2, _ = _braced(text, end)
            if arg2 is not None:
                arg = arg2
        out.append((m.group(1), arg, line))
    return out


def keys_from_aux(path, _seen=None):
    """[(key, where)] from a LaTeX .aux file: every key LaTeX itself recorded as cited, whatever command,
    macro, included file or preamble it came from (BibTeX's \\citation{a,b} and biblatex's
    \\abx@aux@cite{..}{key}), and every entry LaTeX typeset in the bibliography (\\bibcite{key}, from a .bbl
    or a thebibliography written by hand), following \\@input{} into the .aux files of \\include'd parts."""
    p = Path(path)
    _seen = _seen if _seen is not None else set()
    if p.resolve() in _seen:
        return []
    _seen.add(p.resolve())
    out = []
    for cmd, arg, n in _aux_items(p):
        if cmd in ("citation", "abx@aux@cite"):
            out += [(k.strip(), f"{p.name}:{n}") for k in arg.split(",") if k.strip()]
        elif cmd == "bibcite":
            out.append((arg.strip(), f"{p.name}:{n}, a bibliography entry"))
        elif cmd == "@input":
            sub = p.parent / arg
            if not sub.exists():
                raise LedgerError(f"{p.name}:{n} reads {arg}, which is not there: compile again")
            out += keys_from_aux(sub, _seen)
    return out


def aux_family(path):
    """The .aux files to read for one paper: the one given, the ones it \\@inputs, and every other .aux
    beside it that holds a citation or bibliography entry (packages such as multibib and bibunits write
    their citations to .aux files of their own)."""
    p = Path(path)
    seen = set()
    keys_from_aux(p, seen)
    extra = []
    for q in sorted(p.parent.glob("*.aux")):
        if q.resolve() not in seen and any(c in ("citation", "abx@aux@cite", "bibcite") for c, _, _ in _aux_items(q)):
            extra.append(q)
    return extra


def keys_from_bcf(path):
    """[(key, where)] from biber's control file (.bcf): every <bcf:citekey>, '*' for \\nocite{*}."""
    import xml.etree.ElementTree as ET
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as e:
        raise LedgerError(f"{path}: not a readable .bcf ({e})") from None
    return [((el.text or "").strip(), f"{Path(path).name} citekey {i}") for i, el in
            enumerate((e for e in root.iter() if str(e.tag).endswith("citekey")), 1) if (el.text or "").strip()]


def _pandoc_text(x):
    """The plain text of a Pandoc metadata value."""
    if isinstance(x, str):
        return x
    if isinstance(x, list):
        return "".join(_pandoc_text(v) for v in x)
    if isinstance(x, dict):
        t, c = x.get("t"), x.get("c")
        if t == "Space" or t == "SoftBreak" or t == "LineBreak":
            return " "
        if t in ("Str", "MetaString"):
            return c if isinstance(c, str) else ""
        return _pandoc_text(c) if c is not None else ""
    return ""


def _pandoc_meta(x):
    """A Pandoc metadata value as plain Python (maps, lists, text)."""
    if isinstance(x, dict) and x.get("t") == "MetaMap":
        return {k: _pandoc_meta(v) for k, v in (x.get("c") or {}).items()}
    if isinstance(x, dict) and x.get("t") == "MetaList":
        return [_pandoc_meta(v) for v in x.get("c") or []]
    return _pandoc_text(x).strip()


def keys_from_pandoc_json(path):
    """[(key, where)] from Pandoc's JSON document (pandoc -t json): every citation id of every Cite element,
    in the body and in the metadata (nocite)."""
    return _read_pandoc(path)[0]


def _no_dup_keys(pairs):
    keys = [k for k, _ in pairs]
    dup = sorted({k for k in keys if keys.count(k) > 1})
    if dup:
        raise ValueError(f"a JSON object gives {', '.join(dup)} more than once (readers differ on which copy counts)")
    return dict(pairs)


def _read_pandoc(path):
    try:
        with open(path, encoding="utf-8-sig") as f:
            doc = json.load(f, object_pairs_hook=_no_dup_keys)
    except ValueError as e:
        raise LedgerError(f"{path}: not Pandoc JSON ({e})") from None
    keys, raw = [], []

    def walk(x, where):
        if isinstance(x, dict):
            if x.get("t") == "Cite" and isinstance(x.get("c"), list) and x["c"]:
                for c in x["c"][0] if isinstance(x["c"][0], list) else []:
                    if isinstance(c, dict) and c.get("citationId"):
                        keys.append((str(c["citationId"]), where))
            if x.get("t") in ("RawInline", "RawBlock") and isinstance(x.get("c"), list) and len(x["c"]) == 2:
                fmt, body = x["c"]
                if str(fmt).lower() in ("latex", "tex", "context", "html", "html5", "typst") and \
                        re.search(r"\\[A-Za-z]*cite|\\bibitem|thebibliography|\\nocite|\\bibliography|<cite\b|#cite|#bibliography",
                                  str(body), re.I):
                    raw.append((str(body)[:120], where))
            for k, v in x.items():
                walk(v, "metadata" if k == "meta" else where)
        elif isinstance(x, list):
            for v in x:
                walk(v, where)
    walk(doc, "body")
    meta = {k: _pandoc_meta(v) for k, v in (doc.get("meta") or {}).items()} if isinstance(doc, dict) else {}
    return keys, raw, meta


def keys_from_record(path):
    """The keys of a compiled record, by its kind: .aux, .bcf, or Pandoc .json."""
    suf = Path(path).suffix.lower()
    if suf == ".aux":
        return keys_from_aux(path)
    if suf == ".bcf":
        return keys_from_bcf(path)
    if suf == ".json":
        return keys_from_pandoc_json(path)
    raise LedgerError(f"{path}: a compiled record is a .aux, .bcf or Pandoc .json file")


# ---- the bibliography behind the keys: it must be Candor's own build from the ledger
def _bib_chunks(text):
    """The entries of a .bib file as written by 'sources build --style bibtex': blocks between blank lines."""
    return [c.strip() for c in re.split(r"\n[ \t]*\n", text.replace("\r\n", "\n").replace("\r", "\n").strip()) if c.strip()]


def check_bib_file(led, path):
    """A .bib file is accepted only as Candor's own build from the ledger: every block must be, byte for byte,
    the entry 'sources build --style bibtex' writes for a recorded key, each key once, and nothing else in
    the file (no @string, @preamble, comment, crossref, extra field or second copy). Nothing in the file is
    interpreted, so BibTeX's own reading of it cannot differ from what was checked. [findings]"""
    from . import citestyles as C
    p = Path(path)
    text = p.read_text(encoding="utf-8", errors="replace")
    out, seen = [], set()
    for i, chunk in enumerate(_bib_chunks(text), 1):
        m = re.match(r"@(\w+)\{([^,\s{}]+),\n", chunk + "\n")
        key = m.group(2) if m else ""
        where = f"{p.name}, block {i}"
        if not m:
            out.append(Citation(chunk[:80], "bibliography data", 0, CONTRADICTED,
                                f"{where} is not an entry Candor wrote; build the file with 'sources build --style bibtex'"))
        elif key not in led.entries:
            out.append(Citation(key, "bibliography data", 0, CONTRADICTED,
                                f"{where}: the key {key} is not in the ledger (keys are matched exactly, case included)"))
        elif key in seen:
            out.append(Citation(key, "bibliography data", 0, CONTRADICTED, f"{where}: {key} appears twice"))
        elif chunk != C.bibtex(C._item(key, led.entries[key])).strip():
            out.append(Citation(key, "bibliography data", 0, CONTRADICTED,
                                f"{where}: the entry for {key} is not what the ledger gives (edited, or built before the "
                                "ledger changed); rebuild it with 'sources build --style bibtex'"))
        seen.add(key)
    if not text.strip():
        out.append(Citation(p.name, "bibliography data", 0, CONTRADICTED, f"{p.name} is empty"))
    return out


def check_csl_file(led, path):
    """A CSL-JSON bibliography is accepted only as Candor's own build: every item must equal, as JSON, the item
    'sources build --style csl-json' writes for a recorded id, each id once. [findings]"""
    from . import citestyles as C
    p = Path(path)
    try:
        items = json.loads(p.read_text(encoding="utf-8-sig"), object_pairs_hook=_no_dup_keys)
    except ValueError as e:
        return [Citation(p.name, "bibliography data", 0, CONTRADICTED, f"{p.name}: not CSL-JSON Candor wrote ({e})")]
    if not isinstance(items, list):
        return [Citation(p.name, "bibliography data", 0, CONTRADICTED, f"{p.name} is not a list of CSL-JSON items")]
    out, seen = [], set()
    for i, d in enumerate(items, 1):
        key = str(d.get("id", "")) if isinstance(d, dict) else ""
        where = f"{p.name}, item {i}"
        if key not in led.entries:
            out.append(Citation(key or "?", "bibliography data", 0, CONTRADICTED, f"{where}: the id {key!r} is not in the ledger"))
        elif key in seen:
            out.append(Citation(key, "bibliography data", 0, CONTRADICTED, f"{where}: {key} appears twice"))
        elif d != C.csl_json(C._item(key, led.entries[key])):
            out.append(Citation(key, "bibliography data", 0, CONTRADICTED,
                                f"{where}: the item for {key} is not what the ledger gives; rebuild it with "
                                "'sources build --style csl-json'"))
        seen.add(key)
    return out


def check_bibliography_file(led, path):
    suf = Path(path).suffix.lower()
    if suf == ".bib":
        return check_bib_file(led, path)
    if suf == ".json":
        return check_csl_file(led, path)
    return [Citation(Path(path).name, "bibliography data", 0, CONTRADICTED,
                     f"{Path(path).name}: only a .bib or CSL-JSON file built by Candor is accepted")]


def check_keys(led, keys):
    """Each key of a compiled record against the ledger, once each. '*' (\\nocite{*} or nocite: '@*') is
    contradicted: it cites every entry of the bibliography file, recorded or not."""
    out, done = [], set()
    for key, where in keys:
        if key in done:
            continue
        done.add(key)
        c = Citation(key, "cite-key", 0)
        if key == "*":
            c.label, c.reason = CONTRADICTED, ("\\nocite{*} (or nocite: '@*') cites every entry of the bibliography "
                                               f"file, recorded or not; cite the keys one by one ({where})")
        elif key not in led.entries:
            c.label, c.reason = UNSUPPORTED, f"citation key {key} is not in the ledger ({where})"
        else:
            c.key = key
            c.label, c.reason = _read_label(led, key)
            c.reason += f" ({where})"
        out.append(c)
    return out


def _find_bib(name, base, bibs, bibtex=True):
    """The file BibTeX reads for a \\bibdata name: '.bib' is added unless the name already ends in '.bib'
    (so 'refs.json' means refs.json.bib and 'refs.BIB' means refs.BIB.bib, as BibTeX reads them)."""
    fname = name if (not bibtex or name.endswith(".bib")) else name + ".bib"
    for c in (base / fname,) + ((Path(fname),) if Path(fname).is_absolute() else ()):
        if c.exists():
            return c
    for b in bibs:
        if Path(b).name == Path(fname).name:
            return Path(b)
    return None


_TRIPWIRES = [
    (re.compile(r"\\begin\s*\{filecontents\*?\}"), "writes a file while it compiles (filecontents)"),
    (re.compile(r"\\(?:(?:re|provide)?newcommand\*?|def|gdef|edef|xdef|let|renewenvironment|newenvironment|"
                r"DeclareRobustCommand\*?|(?:Renew|New|Provide|Declare)(?:Expandable)?DocumentCommand|RenewCommandCopy|"
                r"NewCommandCopy|renewrobustcmd\*?|newrobustcmd\*?|robustify|cs_(?:g?set|new)(?:_protected)?(?:_nopar)?:\w+|"
                r"g@addto@macro|addto)\s*\{?\s*"
                r"\\?(?:newblock|bibitem|@bibitem|@lbibitem|@biblabel|bibliography|bibliographystyle|thebibliography|"
                r"bibcite|@cite|@citex|b@cite|cite[pt]?|citename|NAT@\w*|citation|BR@\w*|bibpreamble|"
                r"@openbib@code|@bibsetup|@mkbibitem)\b"), "redefines how the bibliography or citations print"),
    (re.compile(r"\\(?:cs(?:g?def|let|edef|xdef|gappto|appto|preto)|csletcs|cslet)\s*\{\s*@?(?:newblock|bibitem|lbibitem|biblabel|"
                r"thebibliography|endthebibliography|bibcite|cite)\s*\}"), "redefines the bibliography's macros (etoolbox \\cs...)"),
    (re.compile(r"\\(?:x?patchcmd|x?apptocmd|x?pretocmd|appto|preto|gappto|gpreto|eappto|epreto)\s*\{?\s*\\"
                r"(?:@?(?:end)?thebibliography|@?bibitem|@lbibitem|newblock|@biblabel|bibliography|@cite)|"
                r"\\csname\s*@?(?:bibitem|lbibitem|biblabel|newblock|thebibliography|endthebibliography|bibcite|cite)\s*\\endcsname"),
     "patches the bibliography's macros (etoolbox, xpatch or \\csname)"),
    (re.compile(r"\\AtEndDocument\b|\\AtEndEnvironment\b|\\AtBeginEnvironment\b|\\AddToHook(?:Next)?\b|"
                r"\\(?:Before|After)(?:Begin|End)Environment\b|\\(?:pre|ap)to\s*\{?\s*\\"
                r"(?:thebibliography|bibitem|endthebibliography|newblock)"), "adds text through a document or environment hook"),
    (re.compile(r"\\(?:immediate\s*)?\\?(?:openout|write18)\b"), "writes files or runs commands while it compiles"),
]


def build_tripwires(paths, notes=None):
    """Things in a paper's LaTeX source that can change what its bibliography prints without changing the
    record: writing files while compiling, redefining the bibliography's macros, end-of-document hooks.
    They are reported as not checked (and block): the record check assumes the build is not programmed to
    print text of its own. A pattern list, so it is a tripwire, not a proof."""
    out = []
    for f in paths:
        try:
            text = Path(f).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        style_file = Path(f).suffix.lower() in (".cls", ".sty")
        if Path(f).name == "candorstamp.sty":
            continue
        for rx, what in _TRIPWIRES:
            for m in rx.finditer(text):
                line = text.count("\n", 0, m.start()) + 1
                if style_file:                # a journal class or package defines these macros as a matter of course
                    if notes is not None:
                        notes.append(f"{Path(f).name}:{line} {what} (a class or package file: noted, not blocking)")
                    continue
                out.append(Citation(m.group(0)[:60], "build", line, NOT_CHECKED,
                                    f"{Path(f).name}:{line} {what}; the record check assumes the build prints only what "
                                    "BibTeX and a standard style produce"))
    return out


STAMP = Path(__file__).parent / "data" / "candorstamp.sty"


def read_pdf_stamp(path):
    """The Candor stamp in a PDF's information dictionary ('candor-stamp bbl=... aux=...'), upper case, or None.
    Looked for in the file and in its compressed streams (dvipdfmx puts the dictionary in one)."""
    import zlib
    b = Path(path).read_bytes()
    rx = re.compile(rb"/CandorStamp\s*\(([^)]*)\)")
    m = rx.search(b)
    if not m:
        for st in re.finditer(rb"stream\r?\n(.*?)endstream", b, re.S):
            try:
                d = zlib.decompress(st.group(1))
            except zlib.error:
                continue
            m = rx.search(d)
            if m:
                break
    return m.group(1).decode("latin-1").upper() if m else None


def _md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest().upper() if Path(path).exists() else ""


def aux_tree(path, _seen=None):
    """The .aux file given and every .aux it \\@inputs (the files of \\include'd parts), in order."""
    p = Path(path)
    _seen = _seen if _seen is not None else []
    if p.resolve() in [q.resolve() for q in _seen]:
        return _seen
    _seen.append(p)
    for cmd, arg, n in _aux_items(p):
        if cmd == "@input":
            sub = Path(path).parent / arg
            if not sub.exists():
                raise LedgerError(f"{p.name}:{n} reads {arg}, which is not there: compile again")
            aux_tree(sub, _seen)
    return _seen


_BUILD_OUTPUTS = {".aux", ".toc", ".lof", ".lot", ".out", ".bbl", ".blg", ".log", ".nav", ".snm", ".vrb", ".fls",
                  ".fdb_latexmk", ".synctex", ".idx", ".ind", ".ilg", ".glo", ".gls", ".bcf", ".run.xml", ".pdf", ".dvi",
                  ".xdv"}


_REREAD = {".aux", ".toc", ".lof", ".lot", ".out", ".nav", ".snm", ".vrb", ".loa", ".lol", ".thm", ".brf", ".glo",
           ".idx", ".acn", ".ist"}
_FONT_FILES = {".tfm", ".pfb", ".pfa", ".enc", ".map", ".vf", ".otf", ".ttf", ".fmt", ".afm", ".pk", ".cfg", ".def",
               ".fd", ".clo", ".ldf", ".lua", ".luc"}


def _texmf_roots():
    """The TeX distribution's folders (kpsewhich), so files read from them are not taken for the paper's."""
    import shutil
    import subprocess
    roots = {Path("/usr/share/texlive"), Path("/usr/share/texmf"), Path("/usr/local/texlive"), Path("/etc/texmf"),
             Path("/var/lib/texmf"), Path("/usr/share/fonts")}
    exe = shutil.which("kpsewhich")
    if exe:
        for v in ("TEXMFROOT", "TEXMFDIST", "TEXMFMAIN", "TEXMFLOCAL", "TEXMFSYSVAR", "TEXMFSYSCONFIG", "TEXMFVAR",
                  "TEXMFCONFIG"):
            try:
                out = subprocess.run([exe, "-var-value=" + v], capture_output=True, text=True, timeout=30).stdout.strip()
            except (OSError, subprocess.TimeoutExpired):
                continue
            if out and Path(out).is_absolute():
                roots.add(Path(out))
    return {r.resolve() for r in roots if r.exists()}


def recompile_latex(source, record_aux):
    """One draft LaTeX run of the source as it is now, into a temporary folder (the paper's files are only
    read), with the engine the record's .log names. Returns (citations, inputs): the keys LaTeX writes to its
    .aux files, in order (\\citation and biblatex's \\abx@aux@cite), and the files of the paper's folder it
    read. LaTeX itself decides what is a citation (comments, conditionals, macros, \\input), so nothing is
    guessed. Raises LedgerError when no engine is installed or the source does not compile."""
    import shutil
    import subprocess
    import tempfile
    src = Path(source).resolve()
    rec = Path(record_aux).resolve()
    log = rec.with_suffix(".log")
    head = log.read_text(encoding="utf-8", errors="replace")[:400] if log.exists() else ""
    dvi = bool(re.search(r"Output written on \S+\.dvi", log.read_text(encoding="utf-8", errors="replace"))) \
        if log.exists() else False
    if "XeTeX" in head:
        cmd = ["xelatex", "-no-pdf"]
    elif "LuaHBTeX" in head or "LuaTeX" in head:
        cmd = ["lualatex", "--draftmode"]
    else:
        cmd = ["latex" if dvi else "pdflatex", "-draftmode"]
    exe = shutil.which(cmd[0])
    if not exe:
        raise LedgerError(f"{cmd[0]} is not installed where the check runs, so the source cannot be compiled to "
                          "compare its citations with the record's")
    folder = src.parent
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        for dp, dns, fns in os.walk(folder):            # \\include writes its .aux beside the part, so the
            dns[:] = [x for x in dns if not x.startswith(".")]   # folders are mirrored (no file is copied)
            rel = Path(dp).relative_to(folder)
            if len(rel.parts) > 6:
                continue
            (t / rel).mkdir(parents=True, exist_ok=True)
            for fn in fns:                               # TeX looks in the output folder first, then the
                if Path(fn).suffix.lower() in _REREAD:   # paper's: the files LaTeX writes and reads back are
                    (t / rel / fn).write_text("")        # hidden behind empty ones, so nothing of the last
        env = {**os.environ, "openout_any": "p", "shell_escape": "f",   # build is read back in
               "TEXINPUTS": str(STAMP.parent) + os.pathsep + os.environ.get("TEXINPUTS", "")}
        if not env["TEXINPUTS"].endswith(os.pathsep):
            env["TEXINPUTS"] += os.pathsep
        main_aux = t / (rec.stem + ".aux")
        for _ in range(2):                              # twice: the second run reads what the first wrote
            try:                                        # (contents lists, captions), as the last build did
                subprocess.run([exe, cmd[1], "-interaction=nonstopmode", "-no-shell-escape", "-recorder",
                                "-output-directory=" + str(t), "-jobname=" + rec.stem, src.name],
                               cwd=str(folder), env=env, capture_output=True, timeout=600, stdin=subprocess.DEVNULL)
            except (OSError, subprocess.TimeoutExpired) as e:
                raise LedgerError(f"{cmd[0]} could not be run on {src.name} ({e})")
            flog = (t / (rec.stem + ".log")).read_text(encoding="utf-8", errors="replace") \
                if (t / (rec.stem + ".log")).exists() else ""
            if not main_aux.exists() or main_aux.stat().st_size == 0 or "Emergency stop" in flog \
                    or "Fatal error" in flog or "job aborted" in flog:
                m = re.search(r"^! .*$", flog, re.M)
                raise LedgerError(f"{src.name} does not compile here with {cmd[0]} "
                                  f"({m.group(0) if m else 'no .aux written'}), so its citations cannot be "
                                  "compared with the record's")
        keys, seen = [], []

        def walk(a):                                    # a part left out by \\includeonly keeps the .aux of
            if a.resolve() in seen:                     # the last build, as LaTeX itself reads it
                return
            seen.append(a.resolve())
            for c, arg, _ in _aux_items(a):
                if c in ("citation", "abx@aux@cite"):
                    keys.append(arg)
                elif c == "@input":
                    sub = a.parent / arg
                    if not sub.exists() or sub.stat().st_size == 0:
                        sub = rec.parent / arg
                    if sub.exists():
                        walk(sub)
        walk(main_aux)
        roots = _texmf_roots()
        inputs = []
        fls = t / (rec.stem + ".fls")
        for line in (fls.read_text(encoding="utf-8", errors="replace").splitlines() if fls.exists() else []):
            if not line.startswith("INPUT "):
                continue
            f = Path(line[6:].strip())
            f = (folder / f) if not f.is_absolute() else f
            try:
                f = f.resolve()
            except OSError:
                continue
            if t.resolve() in f.parents or any(r in f.parents for r in roots) or f == STAMP.resolve():
                continue                                  # the temporary folder, or the TeX distribution
            if f.suffix.lower() not in _BUILD_OUTPUTS and f.suffix.lower() not in _FONT_FILES and f.is_file() \
                    and f not in inputs:
                inputs.append(f)
    return [k.strip() for k in ",".join(keys).split(",") if k.strip()], inputs


def _rerun_bibtex(led, root, tree):
    """BibTeX run again on the paper's own .aux files, with the ledger's own build as the only bibliography
    and the TeX distribution's styles only (no file of the paper's folder, no personal texmf tree). Returns
    (bbl text, problem); bbl text is None when BibTeX cannot be run here."""
    import shutil
    import subprocess
    import tempfile
    from . import citestyles as C
    exe = shutil.which("bibtex")
    if not exe:
        return None, "bibtex is not installed where the check runs, so the .bbl cannot be compared with the ledger's"
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        base = root.parent
        for a in tree:
            rel = Path(os.path.relpath(a, base))
            if rel.parts and rel.parts[0] == "..":
                return None, f"{a.name} lies outside the paper's folder; compile in one folder"
            dst = t / "job" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            text = a.read_text(encoding="utf-8", errors="replace")
            text = re.sub(r"\\bibdata\{[^{}]*\}", r"\\bibdata{ledger}", text)        # the ledger is the only database
            dst.write_text(text, encoding="utf-8")
        (t / "job" / "ledger.bib").write_text(C.build(led, sorted(led.entries), style="bibtex")[0] + "\n",
                                              encoding="utf-8") if led.entries else None
        (t / "home").mkdir()
        env = {"PATH": os.environ.get("PATH", ""), "HOME": str(t / "home"), "TEXMFHOME": str(t / "home" / "texmf"),
               "TEXMFVAR": str(t / "home" / "var"), "TEXMFCONFIG": str(t / "home" / "config"),
               "BIBINPUTS": str(t / "job") + "//:", "openout_any": "p", "openin_any": "p", "LC_ALL": "C"}
        try:
            subprocess.run([exe, root.stem], cwd=str(t / "job"), env=env, capture_output=True, timeout=120)
        except (OSError, subprocess.TimeoutExpired) as e:
            return None, f"bibtex could not be run here ({e})"
        out = t / "job" / (root.stem + ".bbl")
        blg = t / "job" / (root.stem + ".blg")
        miss = re.search(r"I couldn't open style file (\S+)", blg.read_text(errors="replace")) if blg.exists() else None
        if miss:
            return None, (f"the style {miss.group(1)} is not in the TeX distribution where the check runs, so the .bbl "
                          "cannot be compared; use a distribution style")
        if not out.exists():
            return None, "bibtex wrote no .bbl from the ledger (an unknown style?), so the .bbl cannot be compared"
        return out.read_text(encoding="utf-8", errors="replace"), ""


def _check_latex_job(led, root, log, findings, keys, notes, bibs, bibfiles, exclude=(), src_dir=None):
    """One BibTeX job: its .aux tree, its .bbl, and the .bbl compared with BibTeX's own run on the ledger.
    exclude: .aux files that are BibTeX jobs of their own (chapterbib), checked separately."""
    ex = {Path(x).resolve() for x in exclude}
    tree = [a for a in aux_tree(root) if a.resolve() not in ex]
    items = [(a, c, arg, n) for a in tree for c, arg, n in _aux_items(a)]
    for a in tree:
        keys += keys_from_aux(a, set(x.resolve() for x in tree if x != a))
    bibcites = [arg.strip() for _, c, arg, _ in items if c == "bibcite"]
    datas = [(a, arg) for a, c, arg, _ in items if c == "bibdata"]
    if any(c == "abx@aux@cite" for _, c, _, _ in items):
        findings.append(Citation(root.name, "bibliography data", 0, NOT_CHECKED,
                                 f"{root.name} was written by biblatex: its bibliography data (biber) is not checked; "
                                 "use BibTeX with a .bib built by Candor"))
    for k in sorted({k for k in bibcites if bibcites.count(k) > 1}):
        findings.append(Citation(k, "bibliography data", 0, CONTRADICTED,
                                 f"{root.name}: the bibliography entry {k} is typeset more than once (a second "
                                 "bibliography, written by hand or hidden in a box?)"))
    if bibcites and not datas:
        findings.append(Citation(root.name, "bibliography data", 0, NOT_CHECKED,
                                 f"{root.name}: the bibliography was written by hand (\\bibitem with no .bib), so its text "
                                 "is not in the record; build a .bib with 'sources build --style bibtex' and use BibTeX"))
        return
    if not datas:
        return
    for a, arg in datas:                    # the .bib files BibTeX was told to read, where they can be found
        for b in (x.strip() for x in arg.split(",") if x.strip()):
            bp = _find_bib(b, root.parent, bibs)
            if bp is None and src_dir is not None and Path(src_dir).resolve() != root.parent.resolve():
                bp = _find_bib(b, Path(src_dir), bibs)     # an -output-directory build: BibTeX found it beside the source
            if bp is not None:
                bibfiles.append(bp)
            else:
                notes.append(f"{a.name} names {b}, which is not in the paper's folder; the .bbl is compared with the "
                             "ledger instead")
    bbl, blg = root.with_suffix(".bbl"), root.with_suffix(".blg")
    if not bbl.exists():
        raise LedgerError(f"{root.name} uses BibTeX but {bbl.name} is missing: run bibtex and LaTeX again")
    if not blg.exists():
        raise LedgerError(f"{blg.name} is missing: run bibtex again")
    if root.stat().st_mtime < bbl.stat().st_mtime or log.stat().st_mtime < bbl.stat().st_mtime:
        raise LedgerError(f"{bbl.name} is newer than {root.name} or {log.name}: the paper was typeset from an older "
                          "bibliography (run LaTeX again), or another paper shares this folder (keep one per folder)")
    if bbl.stat().st_mtime > blg.stat().st_mtime + 2:
        findings.append(Citation(bbl.name, "bibliography data", 0, CONTRADICTED,
                                 f"{bbl.name} was changed after BibTeX wrote it (it is newer than {blg.name}); run bibtex "
                                 "and LaTeX again"))
    errs = re.search(r"\(There (?:were (\d+) error messages|was 1 error message)\)",
                     blg.read_text(encoding="utf-8", errors="replace"))
    if errs:
        findings.append(Citation(blg.name, "bibliography data", 0, CONTRADICTED,
                                 f"{blg.name}: BibTeX reported {errs.group(1) or 1} error(s), so what it printed may not be "
                                 "what the .bib holds; fix them and run bibtex again"))
    if not re.search(r"\(\S*" + re.escape(bbl.name), log.read_text(encoding="utf-8", errors="replace")):
        findings.append(Citation(bbl.name, "bibliography data", 0, CONTRADICTED,
                                 f"{log.name} shows that {bbl.name} was not read, so the typeset bibliography is not "
                                 "BibTeX's (written by hand?)"))
    btext = bbl.read_text(encoding="utf-8", errors="replace")
    bkeys = []
    for m in re.finditer(r"\\bibitem\s*(?:\[[^\]]*\])?\s*\{", btext):
        arg2, _ = _braced(btext, m.end() - 1)
        if arg2 is not None:
            bkeys.append(arg2.strip())
    for k in dict.fromkeys(k for k in bibcites if k not in bkeys):
        findings.append(Citation(k, "bibliography data", 0, CONTRADICTED,
                                 f"the entry {k} was typeset, but it is not in {bbl.name} (a bibliography written by hand "
                                 "beside BibTeX's?)"))
    mine, why = _rerun_bibtex(led, root, tree)
    if mine is None:
        findings.append(Citation(bbl.name, "bibliography data", 0, NOT_CHECKED, why))
    elif mine.replace("\r\n", "\n") != btext.replace("\r\n", "\n"):
        findings.append(Citation(bbl.name, "bibliography data", 0, CONTRADICTED,
                                 f"{bbl.name} is not what BibTeX writes from the ledger with the same style and citations "
                                 "(another .bib was read, an entry differs, the style is not the distribution's, or the "
                                 ".bbl was edited); build the .bib with 'sources build --style bibtex', then run bibtex "
                                 "and LaTeX again"))
    else:
        notes.append(f"{bbl.name} is exactly what BibTeX writes from the ledger")


def _rerun_citeproc(led, record, source):
    """The bibliography pandoc writes from the ledger's own CSL-JSON for the same document, as a JSON value, to
    compare with the record's (a record made with --citeproc). Pandoc runs on the record itself, with its
    bibliography replaced by the ledger's and nothing else changed, so metadata given on the command line
    (-M, --metadata-file) and every input file are as they were. (value, problem)."""
    import shutil
    import subprocess
    import tempfile
    from . import citestyles as C
    exe = shutil.which("pandoc")
    if not exe:
        return None, "pandoc is not installed where the check runs, so the bibliography cannot be compared"
    with tempfile.TemporaryDirectory() as t:
        lb = Path(t) / "ledger.json"
        lb.write_text(C.build(led, sorted(led.entries), style="csl-json")[0], encoding="utf-8")
        with open(record, encoding="utf-8-sig") as f:
            doc = json.load(f, object_pairs_hook=_no_dup_keys)

        def strip_refs(x):
            if isinstance(x, list):
                return [strip_refs(v) for v in x if not (isinstance(v, dict) and v.get("t") == "Div" and isinstance(v.get("c"), list)
                                                          and v["c"] and isinstance(v["c"][0], list) and v["c"][0]
                                                          and v["c"][0][0] == "refs")]
            if isinstance(x, dict):
                return {k: strip_refs(v) for k, v in x.items()}
            return x
        doc = strip_refs(doc)
        meta = doc.setdefault("meta", {})
        meta["bibliography"] = {"t": "MetaInlines", "c": [{"t": "Str", "c": str(lb)}]}
        meta.pop("references", None)
        src = Path(t) / "record.json"
        src.write_text(json.dumps(doc), encoding="utf-8")
        try:
            r = subprocess.run([exe, "-f", "json", str(src), "--citeproc", "-t", "json"],
                               cwd=str(Path(record).resolve().parent), capture_output=True, timeout=120,
                               env={"PATH": os.environ.get("PATH", ""), "HOME": t, "LC_ALL": "C.UTF-8"})
        except (OSError, subprocess.TimeoutExpired) as e:
            return None, f"pandoc could not be run here ({e})"
        if r.returncode != 0:
            return None, "pandoc could not render the source with the ledger: " + r.stderr.decode("utf-8", "replace")[:200]
        try:
            return _refs_div(json.loads(r.stdout.decode("utf-8"))), ""
        except ValueError as e:
            return None, f"pandoc wrote no readable JSON ({e})"


_RENDER_OK = {"-s": False, "--standalone": False, "--toc": False, "--table-of-contents": False, "--toc-depth": True,
              "-N": False, "--number-sections": False, "-t": True, "--to": True, "--template": True, "-V": True,
              "--variable": True, "-c": True, "--css": True, "--embed-resources": False, "--wrap": True,
              "--columns": True, "--highlight-style": True, "--no-highlight": False, "--mathjax": False,
              "--katex": False, "--mathml": False, "--section-divs": False, "--top-level-division": True,
              "--shift-heading-level-by": True, "--eol": True, "--dpi": True, "--pdf-engine": True, "--ascii": False}
_RENDER_DATA = {"json", "native", "bibtex", "biblatex", "csljson", "ipynb", "chunkedhtml", "opml"}
_RENDER_DATA_EXT = {".json", ".native", ".bib", ".ipynb", ".yaml", ".yml", ".opml"}   # OPML drops text outside headings


def check_render_args(args, output=None):
    """Only layout options may be given to pandoc with --render, spelled out in full (pandoc also accepts
    abbreviations and bundled short flags, so anything not on the list is refused). Data formats (JSON,
    BibTeX, CSL-JSON, OPML and the like) are refused; Markdown and other text formats are allowed, since
    render_record writes every citation as text. Returns the arguments to pass, as separate words."""
    out, args, fmt, fmt_full = [], list(args or ()), None, None
    i = 0
    while i < len(args):
        a = args[i]
        name, eq, val = a.partition("=")
        if name not in _RENDER_OK:
            raise LedgerError(f"--pandoc-arg {a} is not allowed with --render: only layout options, written out in "
                              f"full, may be given ({', '.join(sorted(_RENDER_OK))}); the output must be the checked "
                              "record as it is")
        if _RENDER_OK[name] and not eq:
            if i + 1 >= len(args):
                raise LedgerError(f"--pandoc-arg {a} needs a value (give it as {a}=value)")
            i += 1
            val, eq = args[i], "="
        if eq and not _RENDER_OK[name]:
            raise LedgerError(f"--pandoc-arg {a}: {name} takes no value")
        if name in ("-t", "--to"):
            fmt_full = val
            fmt = re.split(r"[+-]", val, maxsplit=1)[0]
        out += [name, val] if eq else [name]
        i += 1
    if fmt is not None and not re.fullmatch(r"[a-z0-9_]+(?:[+-][a-z0-9_]+)*", fmt_full or ""):
        raise LedgerError(f"-t {fmt_full}: give a pandoc output format by name (no files, such as a Lua writer)")
    if fmt in _RENDER_DATA or (fmt is None and output is not None and Path(output).suffix.lower() in _RENDER_DATA_EXT):
        raise LedgerError(f"{fmt or Path(output).suffix}: this output is data, not a document a reader sees; render a "
                          "document format (HTML, PDF, LaTeX, Word, plain text and the like)")
    return out


def check_seal(output, ledger=None):
    """Check an output written by 'cite --render' against its seal: the output and the record must have the
    hashes the seal holds; with a ledger, the ledger must hold the head the output was checked at, and no
    source the output cites may have been amended since (the output would print the old details)."""
    seal = Path(str(output) + ".candor.json")
    if not seal.exists():
        raise LedgerError(f"no seal {seal.name}: this output was not written by 'candor cite --render'")
    d = json.loads(seal.read_text(encoding="utf-8"))
    if sha256_file(output) != d.get("sha256"):
        raise LedgerError("the output was changed after Candor wrote it")
    rec = (Path(output).resolve().parent / d.get("record", "")).resolve()
    if not rec.is_file():
        raise LedgerError(f"the record {d.get('record')} is not where the seal says, so it cannot be compared")
    if sha256_file(rec) != d.get("record_sha256"):
        raise LedgerError(f"{rec.name} has changed since the output was written from it")
    if not ledger:
        return (f"matches its seal (record {rec.name}); give --ledger to check that its sources have not changed "
                "since")
    Ledger.load(ledger)                                                # verifies the chain
    lines = [x for x in Path(ledger).read_text(encoding="utf-8").splitlines() if x.strip()]
    hashes = [_line_hash(x) for x in lines]
    if d.get("ledger_head") not in hashes:
        raise LedgerError("the ledger does not hold the head this output was checked at")
    later = {json.loads(x).get("key") for x in lines[hashes.index(d["ledger_head"]) + 1:]}
    changed = sorted(later & set(d.get("keys") or []))
    if changed:
        raise LedgerError(f"{', '.join(changed)} changed in the ledger after this output was written; check and "
                          "render it again")
    if "keys" not in d:
        raise LedgerError("the seal does not list the keys the output cites; render it again")
    return (f"matches its seal (record {rec.name}); none of its {len(d['keys'])} source(s) changed in the ledger since"
            + ("" if hashes[-1] == d["ledger_head"] else " (other sources were added or amended)"))


def cite_sequence(doc):
    """The citations of a Pandoc document, in reading order, metadata (an abstract, say) included: each as its
    key, mode (in-text, author suppressed) and the text of its prefix and suffix (locator), with citations
    nested in a prefix or suffix listed in their place."""
    out = []

    def bare(x):                     # a nested citation counts by its keys (it is listed itself, in its place)
        if isinstance(x, list):
            return [bare(y) for y in x]
        if isinstance(x, dict):
            if x.get("t") == "Cite":
                return {"t": "Cite", "keys": [c.get("citationId") for c in x["c"][0]]}
            return {k: bare(v) for k, v in x.items()}
        return x

    def text(x):
        return json.dumps(bare(x), sort_keys=True, ensure_ascii=False)

    def walk(x):
        if isinstance(x, list):
            for y in x:
                walk(y)
        elif isinstance(x, dict):
            if x.get("t") == "Cite":
                for c in x["c"][0]:
                    mode = c.get("citationMode")
                    out.append((c.get("citationId"), mode.get("t") if isinstance(mode, dict) else mode,
                                text(c.get("citationPrefix")), text(c.get("citationSuffix"))))
                    walk(c.get("citationPrefix"))
                    walk(c.get("citationSuffix"))
            else:
                for k, v in x.items():
                    if k not in ("nocite",):
                        walk(v)
    walk({"meta": doc.get("meta", {}), "blocks": doc.get("blocks", doc)} if isinstance(doc, dict) else doc)
    return out


_READ_OK = {"-f": True, "--from": True, "-r": True, "--read": True, "--file-scope": False, "--metadata-file": True,
            "-M": True, "--metadata": True}


def check_read_args(args):
    """The reader options a Pandoc record was made with (--read-arg), from a short list written out in full:
    the input format, --file-scope, and metadata given on the command line. Returns them as separate words."""
    out, args, i = [], list(args or ()), 0
    while i < len(args):
        name, eq, val = args[i].partition("=")
        if name not in _READ_OK:
            raise LedgerError(f"--read-arg {args[i]} is not allowed: give the reader options the record was made with "
                              f"({', '.join(sorted(_READ_OK))}), written out in full")
        if _READ_OK[name] and not eq:
            if i + 1 >= len(args):
                raise LedgerError(f"--read-arg {args[i]} needs a value (give it as {args[i]}=value)")
            i += 1
            val, eq = args[i], "="
        if eq and not _READ_OK[name]:
            raise LedgerError(f"--read-arg {args[i]}: {name} takes no value")
        if name in ("-f", "--from", "-r", "--read") and not re.fullmatch(r"[a-z0-9_]+(?:[+-][a-z0-9_]+)*", val):
            raise LedgerError(f"--read-arg {name} {val}: give a pandoc input format by name (no files)")
        if name == "--metadata-file":
            if not Path(val).is_file():
                raise LedgerError(f"--read-arg {name}: {val}: no such file")
            val = str(Path(val).resolve())             # read from where the user is, as every other path
        out += [name, val] if eq else [name]
        i += 1
    return out


def source_doc(files, read_args=()):
    """The source files as pandoc reads them (without citeproc), as its JSON document, or None when pandoc is
    not installed or cannot read them."""
    import shutil
    import subprocess
    exe = shutil.which("pandoc")
    if not exe:
        return None
    try:
        r = subprocess.run([exe, "-t", "json"] + list(read_args) + [str(Path(f).resolve()) for f in files],
                           capture_output=True, timeout=300, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if r.returncode != 0:
        return None
    try:
        return json.loads(r.stdout.decode("utf-8"))
    except ValueError:
        return None


def _nocite_keys(meta):
    keys = []

    def walk(x):
        if isinstance(x, list):
            for y in x:
                walk(y)
        elif isinstance(x, dict):
            if x.get("t") == "Cite":
                keys.extend(c.get("citationId") for c in x["c"][0])
            for v in x.values():
                walk(v)
    walk((meta or {}).get("nocite"))
    return sorted(set(keys))


def compare_cites(record_doc, src_doc, all_metadata=True):
    """'' when the source's citations agree with the record's, else what differs. The body must agree
    citation for citation (key, order, mode, prefix, suffix), and so must every metadata field that cites
    (an abstract, nocite). A field that cites in the record but is not set in the source must come from a
    metadata file or -M, which then has to be given with --read-arg so it is compared too."""
    rb = cite_sequence({"blocks": record_doc.get("blocks", [])})
    sb = cite_sequence({"blocks": src_doc.get("blocks", [])})
    if rb != sb:
        return f"the body cites {len(sb)} time(s) in the source and {len(rb)} in the record, or in another order or form"
    rm, sm = record_doc.get("meta", {}), src_doc.get("meta", {})
    if _nocite_keys(rm) != _nocite_keys(sm):
        return "nocite lists other keys in the source than in the record"
    for k in sorted(set(sm) | set(rm)):
        if k in ("nocite", "bibliography", "references"):
            continue
        r, c = cite_sequence({"meta": {k: rm.get(k)}, "blocks": []}), cite_sequence({"meta": {k: sm.get(k)}, "blocks": []})
        if r == c:
            continue
        if k not in sm and not all_metadata:
            return (f"the record cites in the metadata field '{k}', which the source does not set: give the metadata "
                    "file or -M it came from with --read-arg, so it is compared too")
        return f"the metadata field '{k}' cites differently in the source and in the record"
    return ""


def source_keys(src_doc):
    """Every citation key in a source as pandoc reads it (body and metadata, nocite included)."""
    keys = [c[0] for c in cite_sequence(src_doc)]
    nc = (src_doc.get("meta") or {}).get("nocite")
    if nc is not None:
        def walk(x):
            if isinstance(x, list):
                for y in x:
                    walk(y)
            elif isinstance(x, dict):
                if x.get("t") == "Cite":
                    keys.extend(c.get("citationId") for c in x["c"][0])
                for v in x.values():
                    walk(v)
        walk(nc)
    return keys


def render_record(record, output, extra_args=()):
    """Write the reader's output from the checked record itself (pandoc -f json), so the output is the record
    that passed. Returns the output's SHA-256."""
    import shutil
    import subprocess
    exe = shutil.which("pandoc")
    if not exe:
        raise LedgerError("pandoc is not installed, so the output cannot be written from the record")
    import tempfile
    doc = json.loads(Path(record).read_text(encoding="utf-8"))
    if _refs_div(doc) is None:
        raise LedgerError("the record holds no bibliography (no refs Div), so there is nothing checked to print")

    def flat(x):                     # every citation becomes the text citeproc printed, so no writer can leave
        if isinstance(x, list):      # [@key] or org-cite markup for a later run with another bibliography
            return [flat(y) for y in x]
        if isinstance(x, dict):
            if x.get("t") == "Cite":
                return {"t": "Span", "c": [["", ["citation"], []], flat(x["c"][1])]}
            if x.get("t") == "Div" and x["c"][0][0] == "refs":       # writers that know citations drop #refs
                return {"t": "Div", "c": [["candor-refs", x["c"][0][1], x["c"][0][2]], flat(x["c"][1])]}
            return {k: flat(v) for k, v in x.items()}
        return x
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t) / "record.json"
        tmp.write_text(json.dumps(flat(doc)), encoding="utf-8")
        r = subprocess.run([exe, "-f", "json", str(tmp), "-o", str(Path(output).resolve())] + list(extra_args),
                           cwd=str(Path(record).resolve().parent), capture_output=True, timeout=300,
                           stdin=subprocess.DEVNULL)
    if r.returncode != 0:
        raise LedgerError("pandoc could not write the output: " + r.stderr.decode("utf-8", "replace")[:300])
    return sha256_file(output)


def _refs_div(doc):
    """The bibliography citeproc wrote (the Div with id 'refs'), or None."""
    found = []

    def walk(x):
        if isinstance(x, dict):
            if x.get("t") == "Div" and isinstance(x.get("c"), list) and x["c"] and isinstance(x["c"][0], list) \
                    and x["c"][0] and x["c"][0][0] == "refs":
                found.append(x)
                return
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(doc)
    return found[0] if found else None


def check_record(led, records, bibs=(), source=None, sources=(), outputs=()):
    """The whole guaranteed check for compiled records: (findings, notes). Every finding blocks.
    - Every key cited and every bibliography entry typeset (\\bibcite) must be a recorded key.
    - LaTeX: every typeset entry must come from BibTeX's .bbl (each \\bibcite key a \\bibitem of the .bbl, typeset
      once, the .log showing the .bbl read), and the .bbl must be exactly what BibTeX writes when run again on
      the paper's .aux files with the ledger's own build as the only .bib and the distribution's styles only.
      That one comparison covers which .bib BibTeX found, what it holds, the style, and a .bbl edited by hand.
      A bibliography written by hand, or made by biblatex/biber, is outside the check and blocks.
    - Pandoc: the record must be made with --citeproc; its bibliography must be exactly what pandoc writes from
      the source with the ledger's own CSL-JSON. Inline references: are refused.
    - Every bibliography file the paper names that can be found must also be Candor's own build.
    - Raw LaTeX or HTML in a Pandoc document that cites or lists sources is contradicted.
    Raises LedgerError on an input that cannot be read."""
    sdir = Path(source).parent if source else None
    keys, notes, findings, bibfiles = [], [], [], []
    for r in records:
        r = Path(r)
        suf = r.suffix.lower()
        if suf == ".aux":
            log = r.with_suffix(".log")
            if not log.exists():
                raise LedgerError(f"{log.name} is missing: compile again")
            lt = log.read_text(encoding="utf-8", errors="replace")
            if "Fatal error occurred" in lt or "Emergency stop" in lt or not re.search(r"Output written on|No pages of output", lt):
                raise LedgerError(f"{log.name} shows the last LaTeX run did not finish (or ran in draft mode), so {r.name} "
                                  "and the PDF may be from different runs; fix the error and compile again")
            if re.search(r"Rerun to get|Label\(s\) may have changed|Rerun LaTeX", lt):
                raise LedgerError(f"{log.name} says the citation labels changed in the last run, so the PDF may print "
                                  "labels from an earlier build; run LaTeX again until it stops asking")
            undef = re.findall(r"Citation [`']([^']*)' (?:on page \d+ )?undefined", lt)
            for k in dict.fromkeys(undef):
                findings.append(Citation(k, "cite-key", 0, CONTRADICTED,
                                         f"{log.name}: the citation {k} is undefined, so the PDF prints [?] for it; run "
                                         "bibtex and LaTeX again, or record the source"))
            if log.stat().st_mtime < r.stat().st_mtime:
                raise LedgerError(f"{log.name} is older than {r.name}: compile again")
            flat = lt.replace("\n", "")
            stamp = re.search(r"Candor stamp: (candor-stamp bbl=(?:[0-9A-Fa-f]{32})? aux=(?:[0-9A-Fa-f]{32})? "
                              r"run=\[D:\d{14}[^\]\s]*\])", flat)
            pdfs = [Path(o) for o in outputs] or [r.with_suffix(".pdf")]
            if not stamp:
                findings.append(Citation(r.name, "build", 0, NOT_CHECKED,
                                         "the paper does not load candorstamp, so the PDF cannot be tied to this build; add "
                                         "\\usepackage{candorstamp} (write it with 'candor sources stamp') and compile again"))
            else:
                st = stamp.group(1).upper()
                want = f"CANDOR-STAMP BBL={_md5(r.with_suffix('.bbl'))} AUX={_md5(r)}"
                if not r.with_suffix(".bbl").exists():
                    want = re.sub(r"BBL=[0-9A-F]*", "BBL=" + re.search(r"BBL=([0-9A-F]*)", st).group(1), want)
                if st.rsplit(" RUN=", 1)[0] != want:
                    raise LedgerError(f"{log.name}: the last run typeset from a .bbl or .aux other than the ones here (a "
                                      "rerun of bibtex or LaTeX since); run LaTeX again")
                for pdf in pdfs:
                    if not pdf.exists():
                        raise LedgerError(f"{pdf}: no such PDF (give the reader's copy with --output)")
                    got = read_pdf_stamp(pdf)
                    if got != st:
                        findings.append(Citation(pdf.name, "build", 0, CONTRADICTED,
                                                 f"{pdf.name} was not made by this build (its Candor stamp is "
                                                 f"{'missing' if got is None else 'another'}): it may print an older "
                                                 "bibliography; make it again"))
                locals_ = {r.parent / "candorstamp.sty"} | ({Path(source).parent / "candorstamp.sty"} if source else set())
                for local in sorted(locals_):
                    if local.exists() and local.read_bytes() != STAMP.read_bytes():
                        findings.append(Citation(local.name, "build", 0, CONTRADICTED,
                                                 "candorstamp.sty beside the paper is not Candor's; write it again with "
                                                 "'candor sources stamp'"))
            wrote = re.findall(r"Output written on (.+?) \((\d+) pages?, (\d+) bytes\)", lt.replace("\n", ""))
            if wrote:
                name, _, size = wrote[-1]
                made = log.parent / Path(name.strip()).name
                if made.exists() and made.stat().st_size != int(size):
                    raise LedgerError(f"{made.name} is not the file the last LaTeX run wrote ({size} bytes); compile again")
                pdf = log.parent / (Path(name.strip()).stem + ".pdf")
                if made.suffix.lower() != ".pdf" and pdf.exists() and pdf.stat().st_mtime < log.stat().st_mtime:
                    raise LedgerError(f"{pdf.name} is from an earlier run: the last run wrote {made.name}; make the PDF again")
                for o in outputs:
                    o = Path(o)
                    if o.resolve() == made.resolve():
                        continue
                    if not o.exists() or o.stat().st_mtime < (made.stat().st_mtime if made.exists() else log.stat().st_mtime):
                        raise LedgerError(f"{o} is older than the last LaTeX run ({made.name}): make it again")
            tree = aux_tree(r)
            for c, arg, _ in [(c, arg, n) for a in tree for c, arg, n in _aux_items(a)]:
                if c == "bibstyle" and Path(r.parent, arg.strip() + ".bst").exists() or \
                        c == "bibstyle" and source and Path(Path(source).parent, arg.strip() + ".bst").exists():
                    findings.append(Citation(arg.strip() + ".bst", "build", 0, NOT_CHECKED,
                                             f"the paper's folder holds its own {arg.strip()}.bst, which decides what "
                                             "BibTeX prints; use a style from the TeX distribution"))
            subjobs = [a for a in tree[1:] if a.with_suffix(".bbl").exists()
                       and any(c == "bibdata" for c, _, _ in _aux_items(a))]          # chapterbib: one .bbl per part
            sub_trees = [x for a in subjobs for x in aux_tree(a)]
            _check_latex_job(led, r, log, findings, keys, notes, bibs, bibfiles, exclude=sub_trees, src_dir=sdir)
            for a in subjobs:
                notes.append(f"{a.name} is a BibTeX job of its own ({a.with_suffix('.bbl').name})")
                _check_latex_job(led, a, log, findings, keys, notes, bibs, bibfiles, src_dir=sdir)
            for extra in aux_family(r):
                if extra.resolve() in [a.resolve() for a in tree]:
                    continue
                notes.append(f"also read {extra.name}: it holds citations of its own (multibib, bibunits and the like)")
                _check_latex_job(led, extra, log, findings, keys, notes, bibs, bibfiles, src_dir=sdir)
        elif suf == ".bcf":
            keys += keys_from_bcf(r)
            findings.append(Citation(r.name, "bibliography data", 0, NOT_CHECKED,
                                     f"{r.name} is biber's: its bibliography data is not checked; use BibTeX with a .bib "
                                     "built by Candor"))
        elif suf == ".json":
            ks, raw, meta = _read_pandoc(r)
            keys += ks
            for body, where in raw:
                findings.append(Citation(body, "raw markup", 0, CONTRADICTED,
                                         f"raw LaTeX or HTML in the {where} cites or lists sources, which the Pandoc "
                                         "record cannot see; write the citation as [@key]"))
            for k in ("csl", "citation-abbreviations", "filters", "lua-filter"):
                if meta.get(k):
                    findings.append(Citation(k, "build", 0, NOT_CHECKED,
                                             f"{r.name} sets {k}: in its metadata, which changes what the bibliography "
                                             "prints; the check covers pandoc's default style only"))
            if meta.get("references"):
                findings.append(Citation(r.name, "bibliography data", 0, CONTRADICTED,
                                         f"{r.name} defines references: in its metadata; give the bibliography as a "
                                         "CSL-JSON file built by Candor instead"))
            with open(r, encoding="utf-8-sig") as f:
                doc = json.load(f, object_pairs_hook=_no_dup_keys)
            theirs = _refs_div(doc)
            if ks and theirs is None and str(meta.get("suppress-bibliography", "")).lower() in ("true", "yes", "1"):
                findings.append(Citation(r.name, "bibliography data", 0, NOT_CHECKED,
                                         f"{r.name} sets suppress-bibliography, so there is no bibliography to compare; the "
                                         "keys are checked, the printed entries are not"))
            elif ks and theirs is None:
                findings.append(Citation(r.name, "bibliography data", 0, NOT_CHECKED,
                                         f"{r.name} has no bibliography in it: make the record with --citeproc "
                                         "(pandoc paper.md --citeproc -t json -o paper.json), so what it prints can be "
                                         "compared with the ledger"))
            elif ks:
                if not source:
                    raise LedgerError("--record with a Pandoc record needs its source, as --file")
                mine, why = _rerun_citeproc(led, r, source)
                if mine is None and why:
                    findings.append(Citation(r.name, "bibliography data", 0, NOT_CHECKED, why))
                elif json.dumps(mine, sort_keys=True) != json.dumps(theirs, sort_keys=True) and any(
                        str(b).lower().endswith(".bib") for b in ([meta.get("bibliography")] if isinstance(
                            meta.get("bibliography"), str) else meta.get("bibliography") or [])):
                    findings.append(Citation(r.name, "bibliography data", 0, CONTRADICTED,
                                             f"{r.name} uses a .bib with pandoc, which prints it differently from the ledger's "
                                             "CSL-JSON; build the bibliography with 'sources build --style csl-json'"))
                elif json.dumps(mine, sort_keys=True) != json.dumps(theirs, sort_keys=True):
                    findings.append(Citation(r.name, "bibliography data", 0, CONTRADICTED,
                                             f"the bibliography in {r.name} is not what pandoc writes from the ledger for "
                                             f"{Path(source).name} (another bibliography file, an edited entry, or another "
                                             "style); build it with 'sources build --style csl-json' and run pandoc again"))
                else:
                    notes.append(f"the bibliography in {r.name} is exactly what pandoc writes from the ledger")
            for b in (meta.get("bibliography") if isinstance(meta.get("bibliography"), list)
                      else [meta.get("bibliography")] if meta.get("bibliography") else []):
                b = str(b)
                given = [Path(x) for x in bibs if Path(x).name == Path(b).name]
                if Path(b).is_absolute():
                    cands = [Path(b)]
                else:                         # pandoc reads it from the folder it ran in, which the record does not say
                    cands = given + [d / b for d in dict.fromkeys([Path(source).parent if source else r.parent, r.parent])]
                found = [c for c in cands if c.exists()]
                if found:
                    bibfiles.append(found[0])
                else:
                    findings.append(Citation(b, "bibliography data", 0, NOT_CHECKED,
                                             f"{r.name} names {b}, which is not in the source's or the record's folder (pandoc "
                                             "ran from another one); give the file with --bib so its age can be checked"))
            if outputs:
                findings.append(Citation(r.name, "build", 0, NOT_CHECKED,
                                         "a pandoc output made outside the check cannot be tied to this record; let Candor "
                                         "write it from the checked record with --render"))
        else:
            raise LedgerError(f"{r}: a compiled record is a .aux, .bcf or Pandoc .json file")
    allbibs = list(dict.fromkeys([Path(b) for b in bibfiles] + [Path(b) for b in bibs]))
    for f in allbibs:
        for r in records:
            if Path(r).suffix.lower() == ".json" and Path(r).stat().st_mtime < f.stat().st_mtime:
                raise LedgerError(f"{f.name} is newer than {Path(r).name}: run pandoc again, for the record and the output")
        findings += check_bibliography_file(led, f)
    return check_keys(led, keys) + findings, notes


def check_text(led, text, latex=None, require_read=False, keys_only=False):
    """Every citation in the text, each with a label. A reference list, when the text has one, is
    checked entry by entry; a line of the body that is itself a full reference is checked as one;
    citations in the body are matched by identifier, citation key or author and year; quotes in a
    sentence that cites one recorded source are looked for in it; a bracket that looks like a citation
    but cannot be read is listed as 'not checked' rather than dropped."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    real_latex = latex is True or _is_latex_doc(text)
    if latex is None:
        latex = bool(_LATEX_HINT.search(text))
    if latex:
        if "\\begin{document}" in text:          # the preamble (running heads, PDF metadata) is not the work's text
            pre, _, rest = text.partition("\\begin{document}")
            text = "\n" * pre.count("\n") + rest
        # '%' starts a comment only in a real LaTeX file; in Markdown that mentions \\cite it is a percent sign
        text = _prepare_latex(text, comments=real_latex)
        text = detex(text)
    else:
        text = _prepare_latex(text, comments=False)
    if not real_latex:
        text = _prepare_markup(text)
    text = _lift_notes(text)
    body, refs = split_references(text)
    out = [check_reference(led, r, n, require_read) for n, r in refs]
    prefixes = set(report_series()) | led.report_prefixes()
    orgs = sorted({e["meta"]["authors"][0]["family"] for e in led.entries.values()
                   if e.get("meta", {}).get("authors") and not e["meta"]["authors"][0].get("given")
                   and "," in e["meta"]["authors"][0]["family"]}, key=len, reverse=True)
    blines = body.split("\n")
    i = 0
    strip_mark = lambda l: re.sub(r"^\s*(?:[-*\u2022]\s+|\[\d+\]\s*|\d{1,3}[.)]\s+|\[\^[^\]]+\]:\s*)", "", l)
    while i < len(blines):                   # a reference written in the body, with no heading over it
        st = strip_mark(blines[i])
        para_start = st.strip() and (i == 0 or not blines[i - 1].strip() or bool(_ITEM.match(blines[i])))
        para = []
        if para_start and not _body_ref(st):
            for t in blines[i:]:
                if not t.strip() or (para and _ITEM.match(t)):
                    break
                para.append(strip_mark(t).strip())
        maybe = bool(para) and not _loose_ref(" ".join(para)) and _id_ref(" ".join(para))
        if _body_ref(st) or (para and _loose_ref(" ".join(para))) or maybe:
            j, parts = i + 1, [st.strip()]
            while j < len(blines) and blines[j].strip() and not _ITEM.match(blines[j]) \
                    and not _starts_ref(blines, j, " ".join(parts)):
                parts.append(blines[j].strip())     # the wrapped lines of the same reference
                j += 1
            c = check_reference(led, " ".join(parts), i + 1, require_read)
            c.in_references = False
            if maybe and c.label == CONTRADICTED:      # it may be prose that ends with a link, not a reference
                c.label, c.reason = NOT_CHECKED, "a short paragraph ending in an identifier, read as a reference: " + c.reason
            out.append(c)
            for x in range(i, j):
                blines[x] = ""
            i = j
            continue
        if para_start and para:                # a reference written after a sentence in the same paragraph
            joined = " ".join(para)
            for bm in re.finditer(r"(?<=[.!?\]\)])\s+(?=[^\W\d_a-z])", joined):
                rest = joined[bm.end():]
                if _body_ref(rest) or _loose_ref(rest):
                    c = check_reference(led, rest, i + 1, require_read)
                    c.in_references = False
                    out.append(c)
                    break
        i += 1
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
        if True:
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
            found = [km for g in _PANDOC_GROUP.finditer(s) for km in _PANDOC_KEY.finditer(g.group(1))]
            rest = _PANDOC_GROUP.sub(lambda g: " " * len(g.group(0)), s)
            rest = re.sub(r"`[^`]*`|\S+@\S+\.\w+", lambda m: " " * len(m.group(0)), rest)   # code spans, e-mail addresses
            found += list(_PANDOC_INTEXT.finditer(rest))
            for km in found:
                if True:
                    key = km.group(1) or km.group(2)
                    c = Citation(key, "cite-key", n)
                    if key not in led.entries:
                        c.label, c.reason = UNSUPPORTED, f"citation key {key} is not in the ledger"
                    else:
                        c.key = key
                        c.label, c.reason = _read_label(led, key)
                    out.append(c)
                    cites_here.append(c)
            s = _PANDOC_GROUP.sub(lambda g: " " * len(g.group(0)), s)
        cites, unread = _author_years(s, prefixes, orgs)
        for raw, f in cites:
            c = _check_author_year(led, raw, f, n)
            out.append(c)
            cites_here.append(c)
        for m in _MLA_CITE.finditer(s):
            who = m.group(1)
            if fold(who.split()[0]) in _NOT_AUTHORS | _NOT_NAMES | _EVENT_HEADS or re.fullmatch(_YEAR, m.group(2)) or any(m.group(0) in c.text or c.text in m.group(0) for c in cites_here):
                continue
            fa = re.split(r"\s+(?:and|&|et\s+al\.)", who)[0]
            have = led.by_author(fa)
            c = Citation(m.group(0), "author-page", n, NOT_CHECKED,
                         f"an author and a page with no year (MLA): recorded works by {fa}: {', '.join(have)}" if have
                         else f"an author and a page with no year (MLA); no recorded work by {fa}")
            out.append(c)
            cites_here.append(c)
        for raw in unread:
            out.append(Citation(raw, "possible", n, NOT_CHECKED,
                                "looks like a citation (a name and a year in brackets), but the code could not read it"))
        quotes = [q for q in _QUOTE.findall(s)
                  if not re.fullmatch(r"\s*(?:https?://\S+|doi:\s*\S+|10\.\d{4,9}/\S+|arXiv:\S+)\s*", q, re.I)]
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
    if keys_only:
        for c in out:
            if c.kind != "cite-key" and c.label in (VERIFIED, NOT_READ):
                c.label, c.reason = NOT_CHECKED, ("not a citation key: --keys-only trusts only keyed citations "
                                                  f"(as a {c.kind} it reads: {c.reason})")
        seen = {(c.line, c.text) for c in out if c.kind not in ("quote", "cite-key")}
        out += _residue(text, seen)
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


_LAYOUTS = ("markdown", "plain", "numbered", "bullets", "bracketed", "latex", "html", "wrapped", "no heading", "bold")
_HEADINGS = ("References", "Bibliography", "Works Cited", "Reference list", "Literature cited", "Sources",
             "References:", "Notes", "Literaturverzeichnis", "R\u00e9f\u00e9rences")


def _doc(rows, layout, heading, rng):
    """A short document holding the references in one layout."""
    intro = "Results are compared with the published work below. The comparison is made line by line.\n\n"
    refs = [r for r, _, _ in rows]
    if layout == "markdown":
        return intro + f"## {heading}\n\n" + "\n\n".join(refs) + "\n"
    if layout == "plain":
        return intro + f"{heading}\n" + "\n".join(refs) + "\n"
    if layout == "numbered":
        return intro + f"{heading}\n\n" + "\n".join(f"{n}. {r}" for n, r in enumerate(refs, 1)) + "\n"
    if layout == "bullets":
        return intro + f"# {heading}\n\n" + "\n".join(f"- {r}" for r in refs) + "\n"
    if layout == "bracketed":
        return intro + f"{heading}\n\n" + "\n".join(f"[{n}] {r}" for n, r in enumerate(refs, 1)) + "\n"
    if layout == "bold":
        return intro + f"**{heading}**\n\n" + "\n\n".join(refs) + "\n"
    if layout == "html":
        return "<p>" + intro.strip() + "</p>\n" + f"<h2>{heading}</h2>\n" + "\n".join(refs) + "\n"
    if layout == "latex":
        esc = lambda t: t.replace("&", "\\&").replace("%", "\\%").replace("_", "\\_")
        return ("\\documentclass{article}\n\\begin{document}\n" + intro +
                "\\begin{thebibliography}{99}\n" + "\n".join(f"\\bibitem{{r{n}}} {esc(r)}" for n, r in enumerate(refs))
                + "\n\\end{thebibliography}\n\\end{document}\n")
    if layout == "wrapped":
        out = []
        for r in refs:
            words, line, lines = r.split(" "), "", []
            for w in words:
                if line and len(line) + len(w) > 70:
                    lines.append(line)
                    line = w
                else:
                    line = (line + " " + w).strip()
            lines.append(line)
            out.append("\n".join(lines))
        return intro + f"{heading}\n\n" + "\n\n".join(out) + "\n"
    return intro + "\n\n".join(refs) + "\n"          # no heading: the references sit in the body


def _ref_key(t):
    t = t[:-3] if t.endswith("...") else t
    return re.sub(r"[^a-z0-9]", "", fold(detex(t)))


def calibrate_documents(led, seed=0, docs=40, per_doc=6, styles=None):
    """Whole documents, not single references: the planted references (faithful and fake) are set in a
    reference list in one of several layouts and headings, or in the body with no heading, and the
    document is checked as 'candor cite' checks it. Each planted reference is then counted as caught
    (contradicted or unsupported), not checked (no verdict) or passed (verified or not read); a reference
    the check did not report at all is counted as dropped, which is the worst outcome."""
    from .harness import wilson
    rng = random.Random(seed)
    pool = plant(led, seed, per_entry=max(1, (docs * per_doc) // max(1, len(led.entries)) + 1), styles=styles)
    tally = {x: {"caught": 0, "not_checked": 0, "passed": 0, "dropped": 0} for x in ("fake", "faithful")}
    by_layout, examples = {}, []
    for d in range(docs):
        rows = list({r[0]: r for r in (pool[(d * per_doc + i) % len(pool)] for i in range(per_doc))}.values())
        layout, heading = _LAYOUTS[d % len(_LAYOUTS)], rng.choice(_HEADINGS)
        text = _doc(rows, layout, heading, rng)
        cites = [c for c in check_text(led, text) if c.kind == "reference"]
        for ref, fake, how in rows:
            k = _ref_key(ref)
            hit = next((c for c in cites if _ref_key(c.text) == k or c.text.endswith("...")
                        and len(_ref_key(c.text)) >= 20 and k.startswith(_ref_key(c.text))), None)
            if hit is not None:
                cites.remove(hit)                       # each reported entry answers for one planted reference
            if hit is None:
                out = "dropped"
            elif hit.label in (CONTRADICTED, UNSUPPORTED):
                out = "caught"
            elif hit.label == NOT_CHECKED:
                out = "not_checked"
            else:
                out = "passed"
            kind = "fake" if fake else "faithful"
            tally[kind][out] += 1
            by_layout.setdefault(layout, {"fake": {}, "faithful": {}})[kind][out] = \
                by_layout.setdefault(layout, {"fake": {}, "faithful": {}})[kind].get(out, 0) + 1
            if (fake and out in ("passed", "dropped")) or (not fake and out in ("caught", "dropped")):
                examples.append((layout, heading, how, out, ref, hit.label if hit else "", hit.reason if hit else ""))
    f, g = tally["fake"], tally["faithful"]
    nf, ng = sum(f.values()), sum(g.values())
    return {"documents": docs, "fake": f, "faithful": g,
            "fake_passed_or_dropped_95ci": wilson(f["passed"] + f["dropped"], nf) if nf else None,
            "faithful_flagged_or_dropped_95ci": wilson(g["caught"] + g["dropped"], ng) if ng else None,
            "by_layout": by_layout, "problems": examples, "seed": seed}

# Copyright (c) 2026 Guarino Industries LLC. MIT License (see LICENSE).
"""Offline tests for the source ledger and citation check (candor/sources.py). No network.
Run alone: python -m tests.test_sources (they also run inside python -m tests.test_offline)."""
from __future__ import annotations

import contextlib
import io
import json
import os
import re
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from candor import sources as S
from candor import cli as _CL
from candor.truth import CONTRADICTED, NOT_CHECKED, UNSUPPORTED, VERIFIED

PASSED, FAILED = [], []


def check(name, cond, info=""):
    (PASSED if cond else FAILED).append(name)
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else f"  [{info}]"))


def _cli(argv):
    from candor import cli
    out, err = io.StringIO(), io.StringIO()
    code = 0
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            cli.main(argv)
        except SystemExit as e:
            code = e.code if isinstance(e.code, int) else (0 if e.code is None else 2)
    return code, out.getvalue(), err.getvalue()


def _ledger(d):
    """A small ledger: two read sources (one with a text file), one metadata-only report."""
    L = os.path.join(d, "ledger.jsonl")
    Path(d, "hartwell.pdf").write_bytes(b"%PDF-1.4 hartwell")
    Path(d, "hartwell.txt").write_text("The record is not every experiment. Some CHF data were never published, "
                                      "and some were published only in reports.", encoding="utf-8")
    Path(d, "brandt.pdf").write_bytes(b"%PDF-1.4 lut")
    led = S.Ledger.load(L)
    led.add({"key": "hartwell2016", "ids": {"doi": "https://doi.org/10.5555/chf.2016.001"},
             "meta": {"title": "Critical heat flux measurements in vertical tubes with water",
                      "authors": ["Hartwell, B.", "Novak, D."], "year": 2016},
             "retrieval": S.retrieval_from_file(Path(d, "hartwell.pdf"), "ILL", Path(d, "hartwell.txt"), L)})
    led.add({"key": "brandt2007", "ids": {"doi": "10.5555/lut.2007.014"},
             "meta": {"title": "The 2006 boiling crisis look-up table", "authors": ["Brandt, D.C."], "year": "2007"},
             "retrieval": S.retrieval_from_file(Path(d, "brandt.pdf"), "publisher", "", L),
             "excerpts": [{"locator": "p. 1", "text": "The 2006 boiling crisis look-up table is based on a database of 30,000 points"}]})
    led.add({"key": "ferraro1966", "ids": {"report": "TSTR 3113"},
             "meta": {"title": "Burnout data for water flowing in tubes", "authors": ["Ferraro, G."], "year": "1966"}})
    return L


def _by(cites, kind=None, text=None):
    return [c for c in cites if (kind is None or c.kind == kind) and (text is None or text in c.text)]


def test_identifiers():
    check("doi: prefixes, case and trailing punctuation dropped",
          S.norm_doi("https://doi.org/10.5555/Lut.2007.014.") == "10.5555/lut.2007.014")
    check("doi: a closing bracket that is not part of it is dropped, one that is part of it kept",
          S.norm_doi("10.1016/S0376-0421(02)00005-2)") == "10.1016/s0376-0421(02)00005-2")
    check("isbn: ISBN-10 and ISBN-13 of one book match", S.norm_isbn("0-306-40615-2") == S.norm_isbn("978-0-306-40615-7"))
    check("isbn: a bad checksum is not an ISBN", S.norm_isbn("0-306-40615-3") == "")
    check("report: spacing and hyphens do not matter", S.norm_report("TSTR 3113") == S.norm_report("tstr-3113"))
    check("report: another number is another report", S.norm_report("TSTR 3113") != S.norm_report("TSTR 3114"))
    check("arxiv: version dropped", S.norm_arxiv("arXiv:2503.03750v2") == "2503.03750")
    check("fold: accents and case", S.fold("Würtz") == S.fold("wurtz"))


def test_ledger_chain():
    with tempfile.TemporaryDirectory() as d:
        L = _ledger(d)
        led = S.Ledger.load(L)
        check("ledger: reloads with three entries and no problems", len(led.entries) == 3 and not led.verify(), led.verify())
        check("ledger: the DOI is stored normalised", led.entries["hartwell2016"]["ids"]["doi"] == ["10.5555/chf.2016.001"])
        check("ledger: a file hash means read", S.is_read(led.entries["hartwell2016"]) and not S.is_read(led.entries["ferraro1966"]))
        for bad, why in (({"key": "hartwell2016", "meta": {"title": "x y z"}}, "duplicate key"),
                         ({"key": "dup", "ids": {"doi": "10.5555/chf.2016.001"}}, "duplicate DOI"),
                         ({"key": "bad key!", "meta": {"title": "x"}}, "bad key"),
                         ({"key": "empty"}, "no identifier or title"),
                         ({"key": "isbnbad", "ids": {"isbn": "0-306-40615-3"}}, "bad ISBN"),
                         ({"key": "yr", "meta": {"title": "t", "year": "c. 1966"}}, "bad year")):
            try:
                led.add(bad)
                ok = False
            except S.LedgerError:
                ok = True
            check(f"ledger: refuses {why}", ok)
        check("ledger: a refused add writes nothing", S.Ledger.load(L).lines == 3)
        try:
            led.amend("ferraro1966", "", meta={"year": "1967"})
            ok = False
        except S.LedgerError:
            ok = True
        check("ledger: an amendment needs a reason", ok)
        led.amend("ferraro1966", "report number checked against the title page", ids={"report": ["TSTR 3114"]})
        led2 = S.Ledger.load(L)
        check("ledger: an amendment is applied on reload", led2.entries["ferraro1966"]["ids"]["report"] == ["TSTR 3114"]
              and led2.entries["ferraro1966"]["amendments"][0]["reason"].startswith("report number"))
        check("ledger: the old report number no longer matches", led2.find_id("report", "TSTR 3113") is None
              and led2.find_id("report", "TSTR-3114") == "ferraro1966")
        lines = Path(L).read_text(encoding="utf-8").split("\n")
        edited = list(lines)
        rec = json.loads(edited[1]); rec["entry"]["meta"]["year"] = "2099"
        edited[1] = json.dumps(rec, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        Path(L).write_text("\n".join(edited), encoding="utf-8")
        led3 = S.Ledger.load(L, strict=False)
        check("ledger: an edited line breaks the chain at the next line", any("line 3: prev hash" in p for p in led3.problems), led3.problems)
        try:
            S.Ledger.load(L)
            ok = False
        except S.LedgerError:
            ok = True
        check("ledger: a broken chain refuses to load strictly", ok)
        try:
            led3.add({"key": "new", "meta": {"title": "a b c"}})
            ok = False
        except S.LedgerError:
            ok = True
        check("ledger: nothing is added to a ledger with problems", ok)
        Path(L).write_text("\n".join(lines[:1] + lines[2:]), encoding="utf-8")
        check("ledger: a removed line shows", any("seq is" in p for p in S.Ledger.load(L, strict=False).problems))
    with tempfile.TemporaryDirectory() as d:
        L = _ledger(d)
        Path(d, "hartwell.pdf").write_bytes(b"%PDF-1.4 hartwell, changed")
        probs = S.Ledger.load(L).verify()
        check("verify: a changed source file is reported", any("hartwell2016" in p and "SHA-256" in p for p in probs), probs)
        os.remove(Path(d, "brandt.pdf"))
        probs = S.Ledger.load(L).verify()
        check("verify: a missing source file is reported", any("brandt2007" in p and "not there" in p for p in probs), probs)
        Path(d, "hartwell.txt").write_text("changed text", encoding="utf-8")
        check("texts: a changed text file is not used for quote checks", S.Ledger.load(L).texts_for("hartwell2016") == [])


def test_references():
    with tempfile.TemporaryDirectory() as d:
        led = S.Ledger.load(_ledger(d))
        cases = [
            ("Hartwell, B., Novak, D. (2016). Critical heat flux measurements in vertical tubes with water. doi:10.5555/chf.2016.001",
             VERIFIED, "faithful, read"),
            ("Hartwell, B. (2017). Critical heat flux measurements in vertical tubes with water. doi:10.5555/chf.2016.001",
             CONTRADICTED, "year moved"),
            ("Hartley, B. (2016). Critical heat flux measurements in vertical tubes with water. doi:10.5555/chf.2016.001",
             CONTRADICTED, "first author swapped"),
            ("Hartwell, B. (2016). Flow regimes of boiling refrigerants in short channels. doi:10.5555/chf.2016.001",
             CONTRADICTED, "another title"),
            ("Hartwell, B. (2016). Critical heat flux measurements in vertical tubes with water. doi:10.5555/chf.2016.002",
             CONTRADICTED, "DOI changed but author, year and title found"),
            ("Mooney, S.K. (2005). Some paper on CHF in rod bundles at low flow. Journal of Example Studies. doi:10.5555/rod.2005.001",
             UNSUPPORTED, "invented DOI"),
            ("Mooney, S.K. (2005). Some paper on CHF in rod bundles at low flow. Journal of Example Studies.", UNSUPPORTED, "not recorded"),
            ("Ferraro, G., et al. (1966). Test series report TSTR 3113. Example Laboratory.", "not read", "no title given is not a wrong title"),
            ("Ferraro, G., et al. (1966). Test series report TSTR 3114. Example Laboratory.", UNSUPPORTED, "report number off by one"),
            ("Brandt, D.C., et al. (2007). The 2006 boiling crisis look-up table. Journal of Example Studies 37, 109-122. "
             "doi:10.5555/lut.2007.014", VERIFIED, "faithful with journal details"),
            ("Hartwell, B. (2016). Critical heat flux measurements in vertical tubes with water. "
             "doi:10.5555/lut.2007.014", CONTRADICTED, "DOI of another recorded source"),
            ("Some Book (2001). ISBN 0-306-40615-3.", CONTRADICTED, "ISBN checksum"),
        ]
        for ref, want, why in cases:
            c = S.check_reference(led, ref, 0)
            check(f"reference: {why} -> {want}", c.label == want, f"{c.label}: {c.reason}")


def test_body():
    with tempfile.TemporaryDirectory() as d:
        led = S.Ledger.load(_ledger(d))
        txt = ("Hartwell and Novak (2016) measured it. Others disagree (Ferraro 1966; Mooney 2005). "
               "As written, \"Some CHF data were never published\" (Hartwell 2016). "
               "But \"the record is complete in every way\" (Hartwell 2016). "
               "Hartwell and Smith (2016) is not right. See doi:10.5555/chf.2016.001 and TSTR 3114 and TSTR-3113.\n"
               "In (2016) nothing. Version 6 (2026) is ours. In November (2026) it ran. Table (2016).\n"
               "Visit https://example.org/page for more.")
        cites = S.check_text(led, txt)
        lab = lambda kind, text: [c.label for c in _by(cites, kind, text)]
        check("body: narrative two-author citation verified", lab("author-year", "Hartwell and Novak") == [VERIFIED], cites)
        check("body: metadata-only source is 'not read'", lab("author-year", "Ferraro 1966") == [S.NOT_READ])
        check("body: unrecorded author-year is unsupported", lab("author-year", "Mooney 2005") == [UNSUPPORTED])
        check("body: a second author not on record is contradicted", lab("author-year", "Hartwell and Smith") == [CONTRADICTED])
        q = _by(cites, "quote")
        check("body: a quote found in the recorded text gets no verdict",
              any(c.label == NOT_CHECKED and "never published" in c.text for c in q), q)
        check("body: a quote not in the recorded text is unsupported",
              any(c.label == UNSUPPORTED and "complete in every way" in c.text for c in q), q)
        check("body: DOI verified", lab("doi", "chf.2016.001") == [VERIFIED])
        check("body: report off by one unsupported, the recorded one read as metadata-only",
              lab("report", "3114") == [UNSUPPORTED] and lab("report", "3113") == [S.NOT_READ], [(c.text, c.label) for c in cites])
        check("body: words before a year in brackets are not citations",
              not any(w in c.text for c in _by(cites, "author-year") for w in ("In (", "Version", "November", "Table")),
              [c.text for c in _by(cites, "author-year")])
        check("body: an unrecorded link is not treated as a citation", not _by(cites, "url"))
        cites2 = S.check_text(led, "Two at once \"The 2006 boiling crisis look-up table is based\" (Brandt 2007; Hartwell 2016).")
        check("body: a quote in a sentence citing two sources gets no verdict",
              [c.label for c in _by(cites2, "quote")] == [NOT_CHECKED] and "several" in _by(cites2, "quote")[0].reason)
        cites3 = S.check_text(led, "\"The 2006 boiling crisis look-up table is based on a database\" (Brandt 2007).")
        check("body: a quote matched against a recorded excerpt gets no verdict",
              [c.label for c in _by(cites3, "quote")] == [NOT_CHECKED])


def test_latex_and_reflist():
    with tempfile.TemporaryDirectory() as d:
        led = S.Ledger.load(_ledger(d))
        tex = ("\\section{Intro}\nAs shown \\cite{hartwell2016,nosuch2020}.\n"
               "\\section*{References}\n\\begin{itemize}\n"
               "\\item Hartwell, B., Novak, D. (2016). Critical heat flux measurements in vertical tubes with water. "
               "\\mbox{doi:10.5555}/\\allowbreak \\mbox{chf.2016.001}\n"
               "\\item Ferraro, G., et al. (1966). Test series report TSTR 3113. Example Laboratory.\n"
               "\\end{itemize}\n\\end{document}\n")
        cites = S.check_text(led, tex)
        check("latex: \\cite key in ledger verified, unknown key unsupported",
              [c.label for c in _by(cites, "cite-key")] == [VERIFIED, UNSUPPORTED], [(c.text, c.label) for c in cites])
        refs = [c for c in cites if c.in_references]
        check("latex: two reference entries read, DOI split by \\mbox and \\allowbreak joined",
              len(refs) == 2 and refs[0].label == VERIFIED, [(c.text, c.label, c.reason) for c in refs])
        check("latex: reference-list entries are not counted again as body citations",
              not any(c.kind == "doi" for c in cites), [(c.kind, c.text) for c in cites])
        md = ("Text.\n\n## References\n\n1. Hartwell, B. (2016). Critical heat flux measurements in vertical tubes with water.\n"
              "2. Mooney, S.K. (2005). Some paper on CHF in rod bundles.\n   continued on a second line.\n\n## Appendix\n"
              "Mooney (2005) again.")
        cites = S.check_text(led, md)
        refs = [c for c in cites if c.in_references]
        check("markdown: numbered reference list read entry by entry, continuation joined",
              [c.label for c in refs] == [VERIFIED, UNSUPPORTED] and "continued" in refs[1].text, [(c.text, c.label) for c in refs])
        check("markdown: the list ends at the next heading", [c.label for c in _by(cites, "author-year")] == [UNSUPPORTED])


def test_resolve_and_cli():
    csl = {"title": ["Critical heat flux measurements in vertical tubes with water"], "issued": {"date-parts": [[2016, 5]]},
           "author": [{"family": "Hartwell", "given": "B."}, {"family": "Novak", "given": "D."}],
           "container-title": "Journal of Example Studies", "volume": "2", "type": "article-journal"}
    m = S.resolve_doi("10.5555/chf.2016.001", fetch=lambda doi: csl)
    csl_y = {"title": ["A registry record for a second, unread report"], "issued": {"date-parts": [[2016]]},
             "author": [{"family": "Okafor", "given": "N."}], "type": "report"}
    check("resolve: registry metadata read", m["year"] == "2016" and m["authors"][0]["family"] == "Hartwell"
          and m["title"].startswith("Critical"), m)
    with tempfile.TemporaryDirectory() as d:
        L = os.path.join(d, "l.jsonl")
        Path(d, "a.pdf").write_bytes(b"pdf")
        code, out, err = _cli(["sources", "add", "--ledger", L, "--key", "hartwell2016", "--doi", "10.5555/chf.2016.001",
                               "--title", "Critical heat flux measurements in vertical tubes with water",
                               "--author", "Hartwell, B.", "--author", "Novak, D.", "--year", "2016",
                               "--file", os.path.join(d, "a.pdf"), "--how", "ILL", "--excerpt", "p. 3::Some CHF data were never published"])
        check("cli: sources add exits 0 and says read", code == 0 and "read: file hash recorded" in out, out + err)
        code, out, err = _cli(["sources", "add", "--ledger", L, "--key", "x", "--doi", "10.5555/chf.2016.001", "--title", "a b c"])
        check("cli: a second entry with the same DOI is an input error (2)", code == 2 and "already recorded" in err, err)
        orig = S._fetch_csl
        try:
            S._fetch_csl = lambda doi, timeout=20: csl_y
            code, out, err = _cli(["sources", "add", "--ledger", L, "--key", "y", "--doi", "10.5555/xyz1", "--resolve", "--year", "2019"])
            check("cli: --resolve refuses when the registry disagrees, writing nothing", code == 2 and "disagrees" in err
                  and S.Ledger.load(L).lines == 1, err)
            code, out, err = _cli(["sources", "add", "--ledger", L, "--key", "y", "--doi", "10.5555/xyz1", "--resolve"])
            led = S.Ledger.load(L)
            check("cli: --resolve fills metadata from the registry, not read without a file",
                  code == 0 and led.entries["y"]["meta"]["year"] == "2016" and led.entries["y"]["meta_source"].startswith("registry")
                  and "not recorded as read" in out, out + err)

            def boom(doi, timeout=20):
                raise OSError("network unreachable")
            S._fetch_csl = boom
            code, out, err = _cli(["sources", "add", "--ledger", L, "--key", "z", "--doi", "10.5555/zz2", "--resolve"])
            check("cli: a failed lookup writes nothing (exit 2)", code == 2 and "z" not in S.Ledger.load(L).entries, err)
        finally:
            S._fetch_csl = orig
        code, out, err = _cli(["sources", "list", "--ledger", L])
        check("cli: list shows both entries", code == 0 and "hartwell2016" in out and "2 source(s)" in out, out)
        code, out, err = _cli(["sources", "verify", "--ledger", L])
        check("cli: verify passes on an intact ledger", code == 0 and "chain intact" in out, out + err)
        code, out, err = _cli(["cite", "--ledger", L, "--text", "As \"Some CHF data were never published\" (Hartwell 2016)."])
        check("cli: cite exits 0 when nothing blocks", code == 0 and "VERIFIED" in out, out + err)
        code, out, err = _cli(["cite", "--ledger", L, "--text", "As shown by Mooney (2005)."])
        check("cli: cite exits 1 on an unrecorded citation", code == 1 and "UNSUPPORTED" in out, out + err)
        code, out, err = _cli(["cite", "--ledger", L, "--text", "See doi:10.5555/xyz1."])
        check("cli: metadata-only passes by default", code == 0 and "NOT READ" in out, out)
        code, out, err = _cli(["cite", "--ledger", L, "--text", "See doi:10.5555/xyz1.", "--require-read"])
        check("cli: --require-read makes metadata-only block", code == 1, out)
        code, out, err = _cli(["cite", "--ledger", L])
        check("cli: no text is an input error (2)", code == 2, err)
        with open(L, "a", encoding="utf-8") as f:
            f.write("{broken\n")
        code, out, err = _cli(["cite", "--ledger", L, "--text", "x"])
        check("cli: a damaged ledger is an input error (2)", code == 2 and "not JSON" in err, err)
        code, out, err = _cli(["sources", "verify", "--ledger", L])
        check("cli: verify reports the damaged line and exits 1", code == 1 and "PROBLEM" in out, out + err)


def test_calibration():
    """Planted fakes against a ledger of 16 read sources: every fake caught, no faithful reference flagged."""
    with tempfile.TemporaryDirectory() as d:
        L = os.path.join(d, "l.jsonl")
        led = S.Ledger.load(L)
        Path(d, "f.pdf").write_bytes(b"x")
        r = S.retrieval_from_file(Path(d, "f.pdf"), "test", "", L)
        rows = [  # fictional sources: invented authors and titles, DOIs under Crossref's test prefix 10.5555
            ("aldine1984", "10.5555/flow.1984.145", None, "A generalized correlation for the boiling limit in forced flow", ["Aldine, Y.", "Orme, H."], "1984"),
            ("barrow1972", None, "TSTR-R 789", "A simple dryout correlation for round tubes over a wide pressure range", ["Barrow, R.W."], "1972"),
            ("castell1964", None, "TSTR-21031", "Burnout in long vertical tubes with uniform heating", ["Castell, J.E.", "Mazur, B."], "1964"),
            ("dunmore2019", None, "TSKM-0011", "Boiling limit data and correlations knowledge report", ["Dunmore, D.C."], "2019"),
            ("eastwick2018", "10.5555/annular.2018.134", None, "Experimental study of the boiling limit in narrow annular channels", ["Eastwick, H.", "Lowry, Q."], "2018"),
            ("fairbank2002", "10.5555/vv.2002.005", None, "Verification and validation practice for computational models of flow", ["Fairbank, W.L.", "Trent, T.G."], "2002"),
            ("gorham2025", None, None, "A benchmark that separates honesty from accuracy in language models", ["Gorham, R."], "2025"),
            ("hollis2001", "10.5555/compil.2001.347", None, "Boiling limit for water flow in tubes compiled from the open literature", ["Hollis, D.D.", "Marsh, I."], "2001"),
            ("ingram1959", None, "TSTH-4439", "Hydrodynamic aspects of boiling heat transfer in pools", ["Ingram, N."], "1959"),
            ("jessop2001", "10.5555/pool.2001.265", None, "A theoretical model of the pool boiling limit including contact angle effects", ["Jessop, S.G."], "2001"),
            ("kettle1994", "10.5555/subcool.1994.136", None, "Rationalising mechanistic models of the subcooled boiling limit", ["Kettle, G.P.", "Cumming, M."], "1994"),
            ("lomax1967", None, None, "Prediction of departure from nucleate boiling for non-uniform axial heating", ["Lomax, L.S."], "1967"),
            ("merrow1987", "10.5555/conv.1987.219", None, "The boiling limit of forced convection in uniformly heated vertical tubes", ["Merrow, Y.", "Yardley, S."], "1987"),
            ("nash2018", "10.5555/small.2018.366", None, "The boiling limit of water in small diameter tubes at high pressure", ["Nash, J."], "2018"),
            ("ogden2016", "10.5555/rect.2016.077", None, "The boiling limit in vertical narrow rectangular channels under rolling motion", ["Ogden, L."], "2016"),
            ("pryce1983", None, "TSNP-2609", "A phenomenological model for the boiling limit under high subcooling", ["Pryce, J.", "Pell, B.S."], "1983")]
        for key, doi, rep, title, au, yr in rows:
            ids = {k: v for k, v in (("doi", doi), ("report", rep)) if v}
            led.add({"key": key, "ids": ids, "meta": {"title": title, "authors": au, "year": yr}, "retrieval": r})
        led = S.Ledger.load(L)
        res = S.calibrate(led, seed=7, per_entry=4)
        check(f"calibration: {res['caught']} of {res['fakes']} planted fakes caught",
              res["caught"] == res["fakes"] and res["fakes"] >= 50, res["missed"][:3])
        check(f"calibration: {res['false_alarms']} of {res['faithful']} faithful references flagged",
              res["false_alarms"] == 0, res["alarms"][:3])
        res2 = S.calibrate(led, seed=7, per_entry=4)
        check("calibration: the same seed gives the same result",
              (res2["caught"], res2["fakes"], res2["false_alarms"]) == (res["caught"], res["fakes"], res["false_alarms"]))
        hows = {how.split(" (")[0] for _, fake, how in S.plant(led, 7, 4) if fake}
        check("calibration: every kind of fake is planted", hows >= {"invented DOI", "year moved", "first author swapped",
                                                                     "report number off by one", "invented work", "invented title",
                                                                     "co-author added", "unrecorded DOI added"}, hows)
        styles = {how.split(" (")[1].rstrip(")") for _, fake, how in S.plant(led, 7, 4)}
        check("calibration: faithful and fake references are written in all ten built-in styles", len(styles) == 10, styles)


def test_authors():
    for ref, want in (("Hartwell, B., and Novak, D.R. (2016). X.", "Hartwell"),
                      ("U.S. Nuclear Regulatory Commission (2007). Standard Review Plan.", "U.S. Nuclear Regulatory Commission"),
                      ("B. Hartwell, D. Novak, \"Title\", 2016.", "Hartwell"), ("ISO 5725-2:2025. Accuracy.", ""),
                      ("van der Berg, J. (2010). T.", "van der Berg"), ("W\u00fcrtz, J. (1978). An.", "W\u00fcrtz")):
        check(f"first author read from {ref[:30]!r}", S._first_author(ref) == want, S._first_author(ref))
    with tempfile.TemporaryDirectory() as d:
        L = os.path.join(d, "l.jsonl")
        Path(d, "f.pdf").write_bytes(b"x")
        led = S.Ledger.load(L)
        led.add({"key": "agency2007", "ids": {"report": "TSREG-0800"}, "meta": {"title": "Standard review plan for thermal design",
                 "authors": ["Example Regulatory Commission"], "year": "2007"},
                 "retrieval": S.retrieval_from_file(Path(d, "f.pdf"), "agency site", "", L)})
        c = S.check_reference(led, "Example Regulatory Commission (2007). Standard review plan for thermal design. TSREG-0800.", 0)
        check("organisation author: faithful reference verified", c.label == VERIFIED, c.reason)
        cites = S.check_text(led, "As the Commission (2007) requires. A citation in text: (Example Regulatory Commission 2007).")
        check("organisation author: cited by its last word in text, matched", [c.label for c in _by(cites, "author-year")]
              and all(c.label == VERIFIED for c in _by(cites, "author-year")), [(c.text, c.label, c.reason) for c in cites])
        cites = S.check_text(led, "See TSREG-0801 (2023), a report number, not an author.")
        check("a report number before a year is not read as an author", not _by(cites, "author-year"),
              [(c.kind, c.text) for c in cites])


def test_real_formats():
    """Formats met in a real paper's reference list (names here are fictional)."""
    with tempfile.TemporaryDirectory() as d:
        L = os.path.join(d, "l.jsonl")
        Path(d, "f.pdf").write_bytes(b"x")
        led = S.Ledger.load(L)
        r = S.retrieval_from_file(Path(d, "f.pdf"), "agency site", "", L)
        led.add({"key": "srp44", "ids": {"report": "TSREG-0800", "url": "https://example.gov/docs/ML01.pdf"},
                 "meta": {"title": "Standard review plan section 4.4 thermal and hydraulic design",
                          "authors": ["Example Regulatory Commission"], "year": "2007"}, "retrieval": r})
        led.add({"key": "srp153", "ids": {"report": "TSREG-0800", "url": "https://example.gov/docs/ML02.pdf"},
                 "meta": {"title": "Standard review plan section 15.3 loss of forced coolant flow",
                          "authors": ["Example Regulatory Commission"], "year": "2007"}, "retrieval": r})
        led.add({"key": "std603", "ids": {"report": "IEEE Std 603-1991"},
                 "meta": {"title": "Standard criteria for safety systems for nuclear power generating stations"}, "retrieval": r})
        led.add({"key": "guide1998", "meta": {"title": "Guide for the verification and validation of computational fluid dynamics simulations",
                 "authors": ["Example Institute of Aeronautics and Astronautics"], "year": "1998"}, "retrieval": r})
        led.add({"key": "katz1987", "ids": {"doi": "10.5555/katz.1987"}, "meta": {"title": "Boiling limit of forced convection",
                 "authors": ["Katz, Y."], "year": "1987"}, "retrieval": r})
        c = S.check_reference(led, "Example Regulatory Commission (2007). Standard review plan section 15.3 loss of forced coolant "
                              "flow. TSREG-0800. https://example.gov/docs/ML02.pdf", 0)
        check("shared report number: the section named by its link and title is matched", c.label == VERIFIED and c.key == "srp153", c.reason)
        c = S.check_reference(led, "Example Regulatory Commission (2007). Standard review plan section 4.4 thermal and hydraulic design. "
                              "TSREG-0800. https://example.gov/docs/ML02.pdf", 0)
        check("shared report number: a link of another section is a contradiction", c.label == CONTRADICTED, c.reason)
        cites = S.check_text(led, "The plan (TSREG-0800) covers it.")
        check("shared report number in text: no verdict", [x.label for x in _by(cites, "report")] == [NOT_CHECKED])
        c = S.check_reference(led, "IEEE Std 603-1991, IEEE Standard Criteria for Safety Systems for Nuclear Power Generating Stations.", 0)
        check("standard with no author-year form: matched by its number", c.label == VERIFIED, c.reason)
        cites = S.check_text(led, "Safety systems follow IEEE Std 603 and IEEE Std 603-2018.")
        check("standard cited without its edition matches the recorded edition; another edition does not",
              [x.label for x in _by(cites, "report")] == [VERIFIED, UNSUPPORTED], [(x.text, x.label) for x in cites])
        c = S.check_reference(led, "Example Institute of Aeronautics and Astronautics (1998, reaffirmed 2002). Guide for the "
                              "verification and validation of computational fluid dynamics simulations. G-077-1998.", 0)
        check("a year with a note in its brackets ('1998, reaffirmed 2002') is read", c.label == VERIFIED, c.reason)
        cites = S.check_text(led, "As Katz and Yardley (1987) found.")
        check("a second author the ledger does not list is a contradiction (author lists are taken as complete)",
              [x.label for x in _by(cites, "author-year")] == [CONTRADICTED], [(x.text, x.label, x.reason) for x in cites])
        led.amend("katz1987", "only the first author was copied from the title page", meta={"authors_partial": True})
        cites = S.check_text(S.Ledger.load(led.path), "As Katz and Yardley (1987) found.")
        check("with authors_partial set, a second author is not judged",
              [x.label for x in _by(cites, "author-year")] == [VERIFIED], [(x.text, x.label, x.reason) for x in cites])
        tex = ("\\documentclass{article}\n\\fancyhead[R]{doi:10.5555/self.2026}\n\\begin{document}\nText (Katz 1987).\n"
               "\\section*{11 References}\\raggedright\\small\\setlength{\\itemsep}{1pt}\n\nProgramme records:\n\n"
               "\\begin{itemize}\n\\item Katz, Y. (1987). Boiling limit of forced convection. doi:10.5555/katz.1987\n\\end{itemize}\n\n"
               "External:\n\n\\begin{itemize}\n\\item Example Regulatory Commission (2007). Standard review plan section 4.4 thermal "
               "and hydraulic design. TSREG-0800. https://example.gov/docs/ML01.pdf\n\\end{itemize}\n\\end{document}\n")
        cites = S.check_text(led, tex)
        refs = [x for x in cites if x.in_references]
        check("latex: heading with commands after it found; group labels are not references",
              [x.label for x in refs] == [VERIFIED, VERIFIED], [(x.text, x.label) for x in refs])
        check("latex: the preamble (a running head's DOI) is not read as a citation",
              not any("self.2026" in x.text for x in cites), [(x.kind, x.text) for x in cites])


def _style_ledger(d):
    L = os.path.join(d, "l.jsonl")
    Path(d, "f.pdf").write_bytes(b"x")
    led = S.Ledger.load(L)
    r = S.retrieval_from_file(Path(d, "f.pdf"), "test", "", L)
    led.add({"key": "hartwell2016", "ids": {"doi": "10.5555/chf.2016.001"}, "meta_source": "registry (doi.org)",
             "meta": {"title": "Critical heat flux measurements in vertical tubes with water", "year": "2016",
                      "authors": ["Hartwell, Brian R.", "Novak, Dan", "Lee, Chen"], "container": "Journal of Example Studies",
                      "volume": "12", "issue": "3", "pages": "101-118", "type": "article-journal"}, "retrieval": r})
    led.add({"key": "agency2007", "ids": {"report": "TSREG-0800", "url": "https://example.gov/docs/ML01.pdf"},
             "meta": {"title": "Standard review plan for thermal and hydraulic design", "year": "2007",
                      "authors": ["Example Regulatory Commission"], "publisher": "Example Regulatory Commission"}})
    led.add({"key": "quill1999", "ids": {"isbn": "978-0-306-40615-7"},
             "meta": {"title": "Boiling heat transfer and two-phase flow in practice", "year": "1999",
                      "authors": ["Quill, Avery J."], "publisher": "Example Press", "type": "book"}, "retrieval": r})
    led.add({"key": "many2020", "ids": {"doi": "10.5555/many.2020"}, "retrieval": r,
             "meta": {"title": "A large collaboration measures the boiling limit in rod bundles", "year": "2020",
                      "container": "Journal of Example Studies", "volume": "40", "pages": "1-9",
                      "authors": [f"Author{chr(65 + i // 26)}{chr(97 + i % 26)}, X." for i in range(25)]}})
    led.add({"key": "datum2025", "ids": {"doi": "10.5555/data.2025"}, "retrieval": r,
             "meta": {"title": "Boiling limit measurement dataset for small tubes", "year": "2025",
                      "authors": ["Oakes, Jo", "Pike, Lee"], "publisher": "Example Repository", "type": "dataset"}})
    led.add({"key": "untitled", "ids": {"doi": "10.5555/bare.1"}, "meta": {"title": "A record with only a title and a DOI"},
             "retrieval": r})
    return L


def test_build_styles():
    from candor import citestyles as C
    with tempfile.TemporaryDirectory() as d:
        led = S.Ledger.load(_style_ledger(d))
        keys = ["hartwell2016", "agency2007", "quill1999", "many2020", "datum2025"]
        for st in sorted(C.AUTHOR_DATE | C.NUMERIC):
            refs, forms = C.build(led, keys, style=st)
            lines = [l for l in refs.split("\n") if l.strip()]
            check(f"build {st}: one reference per source", len(lines) == len(keys), refs)
            bad = []
            for line in lines:
                line = re.sub(r"^(?:\[\d+\]|\d+\.)\s+", "", line)
                c = S.check_reference(led, line, 0)
                want = S.NOT_READ if "TSREG" in line else VERIFIED
                if c.label != want:
                    bad.append((line[:90], c.label, c.reason))
            check(f"build {st}: every built reference reads back as its recorded source", not bad, bad)
            check(f"build {st}: an in-text form for each source", set(forms) == set(keys) and all(forms.values()), forms)
        refs, _ = C.build(led, ["untitled"], style="apa")
        check("build: a missing author and year are left out (APA 'n.d.' is the style's own marker), not invented",
              "n.d." in refs and not re.search(r"\b(19|20)\d\d\b", refs) and "vol" not in refs, refs)
        for st in ("mla", "ieee", "vancouver", "nature", "harvard"):
            refs, _ = C.build(led, ["untitled"], style=st)
            check(f"build {st}: nothing invented for a bare record", not re.search(r"\b(19|20)\d\d\b", refs)
                  and "Anon" not in refs and "et al" not in refs, refs)
        apa, _ = C.build(led, ["many2020"], style="apa")
        check("APA: 21 or more authors give the first 19, an ellipsis and the last", ". . ." in apa and "AuthorAy" in apa
              and "AuthorAs, X." in apa and "AuthorAt" not in apa, apa)
        check("APA: a report gives its number and leaves out a publisher that is the author",
              "(Report No. TSREG-0800)" in C.build(led, ["agency2007"], style="apa")[0]
              and C.build(led, ["agency2007"], style="apa")[0].count("Example Regulatory Commission") == 1)
        check("MLA: an organisation that is author and publisher is named once, as publisher",
              C.build(led, ["agency2007"], style="mla")[0].startswith("Standard review plan"))
        check("APA: a dataset is labelled", "[Data set]" in C.build(led, ["datum2025"], style="apa")[0])
        ieee, forms = C.build(led, ["quill1999", "hartwell2016"], style="ieee")
        check("IEEE: numbered in the order given", ieee.startswith("[1] A. J. Quill") and forms["hartwell2016"] == "[2]", ieee)
        apa_order = C.build(led, ["quill1999", "hartwell2016", "agency2007"], style="apa")[0]
        check("APA: sorted by author", [l.split(",")[0].split(".")[0] for l in apa_order.split("\n")] ==
              ["Example Regulatory Commission", "Hartwell", "Quill"], apa_order)
        tex, _ = C.build(led, ["hartwell2016"], style="apa", fmt="latex")
        check("LaTeX output: italics as \\emph, an item list, characters escaped",
              "\\emph{Journal of Example Studies}" in tex and tex.startswith("\\begin{itemize}") and "\\item" in tex, tex)
        html, _ = C.build(led, ["hartwell2016"], style="nature", fmt="html")
        check("HTML output: italic journal and bold volume", "<i>Journal of Example Studies</i>" in html and "<b>12</b>" in html, html)
        md, _ = C.build(led, ["hartwell2016"], style="apa", fmt="markdown")
        check("Markdown output: italics with asterisks", "*Journal of Example Studies*" in md, md)
        bib, _ = C.build(led, keys, style="bibtex")
        check("BibTeX: one record per source, braces balanced, organisation kept whole",
              bib.count("@") == len(keys) and bib.count("{") == bib.count("}") and "{{Example Regulatory Commission}}" in bib
              and "@techreport{agency2007" in bib and "pages = {101--118}" in bib, bib)
        blx, _ = C.build(led, ["datum2025", "hartwell2016"], style="biblatex")
        check("BibLaTeX: dataset type and date field", "@dataset{datum2025" in blx and "date = {2025}" in blx, blx)
        risx, _ = C.build(led, ["hartwell2016", "agency2007"], style="ris")
        check("RIS: types, authors and pages", "TY  - JOUR" in risx and "TY  - RPRT" in risx and risx.count("AU  - ") == 4
              and "SP  - 101" in risx and "EP  - 118" in risx and risx.count("ER  - ") == 2, risx)
        cj, _ = C.build(led, keys, style="csl-json")
        data = json.loads(cj)
        check("CSL-JSON: valid, one item each, organisation as literal, year as date-parts",
              len(data) == len(keys) and {"literal": "Example Regulatory Commission"} in next(x for x in data if x["id"] == "agency2007")["author"]
              and next(x for x in data if x["id"] == "hartwell2016")["issued"] == {"date-parts": [[2016]]}, cj)
        w = C.warnings_for(led, ["agency2007", "hartwell2016"])
        check("warnings: metadata-only and hand-typed sources named; a registry-read source is not",
              any("agency2007" in x and "not recorded as read" in x for x in w) and
              any("agency2007" in x and "typed by hand" in x for x in w) and not any("hartwell2016" in x for x in w), w)
        try:
            C.build(led, ["nosuch"], style="apa")
            ok = False
        except KeyError:
            ok = True
        check("build: a key not in the ledger is refused, never made up", ok)
        try:
            import citeproc  # noqa: F401
            have = True
        except ImportError:
            have = False
        if have:
            refs, forms = C.build(led, ["hartwell2016", "agency2007"], csl="harvard-cite-them-right")
            check("CSL route: a CSL style renders the recorded fields", "Hartwell, B.R." in refs and "2016" in refs
                  and "10.5555/chf.2016.001" in refs and forms["agency2007"], refs)
        else:
            print("citeproc-py not installed: skipping the --csl test (pip install citeproc-py)")


def test_build_cli():
    with tempfile.TemporaryDirectory() as d:
        L = _style_ledger(d)
        code, out, err = _cli(["sources", "build", "--ledger", L, "--keys", "hartwell2016,nosuch"])
        check("cli build: an unknown key is an input error and nothing is printed", code == 2 and "not in the ledger" in err
              and not out.strip(), out + err)
        code, out, err = _cli(["sources", "build", "--ledger", L, "--keys", "hartwell2016,agency2007", "--require-read"])
        check("cli build: --require-read refuses a source not recorded as read", code == 2 and "agency2007" in err, err)
        Path(d, "draft.md").write_text("As Hartwell et al. (2016) and Mooney (2005) showed, and TSREG-0800 says.\n", encoding="utf-8")
        code, out, err = _cli(["sources", "build", "--ledger", L, "--from", os.path.join(d, "draft.md"), "--style", "ieee", "--in-text"])
        check("cli build --from: recorded sources built in the order cited; an unrecorded one reported and exit 1",
              code == 1 and out.startswith("[1] B. R. Hartwell") and "[2] Example Regulatory Commission" in out
              and "NOT BUILT (unsupported) Mooney (2005)" in err, out + err)
        out_file = os.path.join(d, "refs.bib")
        code, out, err = _cli(["sources", "build", "--ledger", L, "--keys", "hartwell2016", "--style", "bibtex", "--out", out_file])
        check("cli build --out: written to the file", code == 0 and Path(out_file).read_text().startswith("@article{hartwell2016"), out + err)
        code, out, err = _cli(["sources", "build", "--ledger", L, "--keys", "hartwell2016", "--style", "nosuchstyle"])
        check("cli build: an unknown style is an input error", code == 2 and "unknown style" in err, err)


def _round1_ledger(d):
    L = os.path.join(d, "r1.jsonl")
    Path(d, "r.pdf").write_bytes(b"x")
    led = S.Ledger.load(L)
    r = S.retrieval_from_file(Path(d, "r.pdf"), "test", "", L)
    add = lambda key, ids, meta: led.add({"key": key, "ids": ids, "meta": meta, "retrieval": r})
    add("hartwell2016", {"doi": "10.5555/chf.2016.001"}, {"title": "Critical heat flux measurements in vertical tubes with water",
        "authors": ["Hartwell, Brian R.", "Novak, Dan", "Lee, Chen"], "year": "2016", "container": "Journal of Example Studies"})
    add("quarry2016", {}, {"title": "Floods of 1998 in the Yangtze basin revisited", "authors": ["Quarry, Lin"],
        "year": "2016", "container": "J. Example Hydrol.", "volume": "3", "pages": "1-2"})
    add("vdb2010", {}, {"title": "Dryout of annular films in heated rod bundles", "authors": ["van der Berg, Anna", "Smit, Jan"],
        "year": "2010", "container": "J. Example Studies", "volume": "4", "pages": "1-9"})
    add("durand2012", {}, {"title": "\u00c9bullition en tubes chauff\u00e9s sous haute pression", "authors": ["Durand, \u00c9lise"],
        "year": "2012", "container": "Rev. Exemple", "volume": "7", "pages": "3-8"})
    add("nas2019", {"doi": "10.5555/nas.2019"}, {"title": "Reproducibility and replicability in science",
        "authors": ["{National Academies of Sciences, Engineering, and Medicine}"], "year": "2019"})
    add("okafor1990", {"report": "NUREG/CR-1234"}, {"title": "Thermal hydraulic assessment of reflood heat transfer",
        "authors": ["Okafor, N."], "year": "1990"})
    add("mooney2005a", {}, {"title": "Annular flow at low pressure", "authors": ["Mooney, S."], "year": "2005"})
    add("mooney2005b", {}, {"title": "Boiling in narrow vertical gaps", "authors": ["Mooney, S."], "year": "2005"})
    add("lin2016", {}, {"title": "Heat transfer in rectangular microchannels", "authors": ["Lin, P."], "year": "2016"})
    return L


def test_sanity_round1():
    """The inputs an independent check (Operation S.A.N.I.T.Y., round 1) found wrong verdicts on."""
    with tempfile.TemporaryDirectory() as d:
        L = _round1_ledger(d)
        led = S.Ledger.load(L)
        ref = lambda t: S.check_reference(led, t, 0)
        # C1: one reference per line, with and without a blank line after the heading
        for gap in ("\n\n", "\n"):
            md = ("Body (Hartwell 2016).\n\n## References" + gap +
                  "Hartwell, B. R., & Novak, D. (2016). Critical heat flux measurements in vertical tubes with water. "
                  "Journal of Example Studies, 12(3), 101-118.\n"
                  "Fakeman, Q. (2019). Invented work on everything at once. Nowhere Press.\n"
                  "Phantom, Z. (2021). A second invented work about nothing in particular. Void Press.\n")
            Path(d, "p.md").write_text(md, encoding="utf-8")
            code, out, err = _cli(["cite", "--ledger", L, "--file", os.path.join(d, "p.md")])
            check(f"R1 C1: one reference per line is read as three ({'blank' if gap == chr(10)*2 else 'no blank'} after heading)",
                  code == 1 and out.count("UNSUPPORTED (reference") == 2 and "VERIFIED (reference" in out, out)
        # C2: the last line of the ledger
        text = Path(L).read_text(encoding="utf-8")
        last = text.rstrip("\n").split("\n")[-1]
        rec = json.loads(last); rec["entry"]["meta"]["year"] = "1999"
        Path(L).write_text(text.replace(last, json.dumps(rec, sort_keys=True, separators=(",", ":"))), encoding="utf-8")
        check("R1 C2: an edited last line is caught by the head file", any("head file" in p for p in S.Ledger.load(L, strict=False).problems))
        Path(L).write_text("\n".join(text.rstrip("\n").split("\n")[:-1]) + "\n", encoding="utf-8")
        check("R1 C2: a deleted last line is caught by the head file", any("head file" in p for p in S.Ledger.load(L, strict=False).problems))
        Path(L).write_text(text, encoding="utf-8")
        os.rename(L + ".head", L + ".head.moved")
        check("R1 C2: a missing head file is reported", any("missing" in p for p in S.Ledger.load(L, strict=False).problems))
        os.rename(L + ".head.moved", L + ".head")
        check("R1 C2: the restored ledger loads clean", not S.Ledger.load(L, strict=False).problems)
        # M1: invented titles with the right author and year
        for t in ("Hartwell, B. R. & Novak, D. Neural networks predict protein folding with high accuracy. Nature 600, 1\u201310 (2016).",
                  'Hartwell, Brian R. "Neural networks predict protein folding with high accuracy." Nature 600 (2016): 1\u201310.',
                  "Hartwell, B. R. (2016). Quantum gravity. Physical Review Letters, 1, 1-2.",
                  'B. R. Hartwell, "Quantum gravity," Nature, vol. 1, 2016.'):
            c = ref(t)
            check(f"R1 M1: invented title contradicted: {t[:45]!r}", c.label == CONTRADICTED, (c.label, c.reason))
        c = ref("Hartwell, B. R., Novak, D., & Lee, C. (2016b). Critical heat flux measurements in vertical tubes with water.")
        check("R1 M1: a year suffix with one recorded work of that year gets no pass", c.label == NOT_CHECKED, (c.label, c.reason))
        cites = S.check_text(led, "As shown (Hartwell 2016b).")
        check("R1 M1: '(Hartwell 2016b)' in the body gets no pass", [x.label for x in _by(cites, "author-year")] == [NOT_CHECKED])
        # M2: words ending in a particle are not particles
        for w in ("after", "later", "under", "Wonder", "total", "general", "final", "model"):
            cites = S.check_text(led, f"This is {w} Hartwell (2016).")
            check(f"R1 M2: '{w} Hartwell (2016)' is read as Hartwell", [x.label for x in _by(cites, "author-year")] == [VERIFIED],
                  [(x.text, x.label) for x in cites])
        cites = S.check_text(led, "Hartwell (2016) and later Hartwell (2016) agree.")
        check("R1 M2: both citations verified", [x.label for x in _by(cites, "author-year")] == [VERIFIED, VERIFIED])
        cites = S.check_text(led, "Hartwell, Novak, and Lee (2016) measured it.")
        check("R1 M2: a three-author list is read from its first author", [x.label for x in _by(cites, "author-year")] == [VERIFIED],
              [(x.text, x.label, x.reason) for x in cites])
        # M3: a year inside a title
        for t in ('L. Quarry, "Floods of 1998 in the Yangtze basin revisited," J. Example Hydrol., vol. 3, pp. 1\u20132, 2016.',
                  'Quarry, Lin. \u201cFloods of 1998 in the Yangtze Basin Revisited.\u201d J. Example Hydrol., vol. 3, 2016, pp. 1\u20132.',
                  "Quarry L. Floods of 1998 in the Yangtze basin revisited. J Example Hydrol. 2016;3:1-2.",
                  "Quarry, L. Floods of 1998 in the Yangtze basin revisited. J. Example Hydrol. 2016, 3, 1\u20132."):
            c = ref(t)
            check(f"R1 M3: a year in the title is not the year: {t[:40]!r}", c.label == VERIFIED, (c.label, c.reason))
        # M4: particles in Vancouver, accented initials in IEEE
        for t in ("van der Berg A, Smit J. Dryout of annular films in heated rod bundles. J Example Studies. 2010;4:1-9.",
                  '\u00c9. Durand, "\u00c9bullition en tubes chauff\u00e9s sous haute pression," Rev. Exemple, vol. 7, pp. 3\u20138, 2012.'):
            c = ref(t)
            check(f"R1 M4: first author read: {t[:40]!r}", c.label == VERIFIED, (c.label, c.reason))
        from candor import citestyles as C
        bad = []
        for st in sorted(C.AUTHOR_DATE | C.NUMERIC):
            for k in ("quarry2016", "vdb2010", "durand2012", "nas2019"):
                line = re.sub(r"^(?:\[\d+\]|\d+\.)\s+", "", C.build(led, [k], style=st)[0])
                c = ref(line)
                if c.label != VERIFIED or c.key != k:
                    bad.append((st, k, line[:80], c.label, c.reason))
        check("R1 M3/M4/M5: built references of the hard cases read back as themselves in every style", not bad, bad)
        # M5: an organisation name with commas
        e = led.entries["nas2019"]["meta"]["authors"][0]
        check("R1 M5: '{...}' keeps an organisation whole", e == {"family": "National Academies of Sciences, Engineering, and Medicine",
                                                                  "given": ""}, e)
        apa_nas = C.build(led, ["nas2019"], style="apa")[0]
        check("R1 M5: no initials are invented for an organisation", apa_nas.startswith(
            "National Academies of Sciences, Engineering, and Medicine. (2019).") and "E. A. M." not in apa_nas, apa_nas)
        c = ref("National Academies of Sciences, Engineering, and Medicine. (2019). Reproducibility and replicability in science. "
                "https://doi.org/10.5555/nas.2019")
        check("R1 M5: the faithful APA reference of an organisation with commas is verified", c.label == VERIFIED, (c.label, c.reason))
        # M6: forms that must not be dropped silently
        for t in ("(World Health Organization, 2020)", "(Alder Quist 2019)", "(Fakeman, Smith, & Jones, 2019)",
                  "(Fakeman, n.d.)", "(Fakeman, in press)", "(Fakeman 2019/2020)"):
            cites = S.check_text(led, f"It was shown {t}.")
            check(f"R1 M6: {t} is listed, not dropped", len(cites) >= 1 and all(x.label in (UNSUPPORTED, NOT_CHECKED) for x in cites),
                  [(x.kind, x.text, x.label) for x in cites])
        for t in ("As \\footcite{fake9} shows.", "As \\citep{fake9} shows.", "See \\cites{fake9}{fake10}.", "\\Citet{fake9} said."):
            cites = S.check_text(led, t)
            check(f"R1 M6: LaTeX {t.split('{')[0].split()[-1]} keys are checked", any(x.kind == "cite-key" and x.label == UNSUPPORTED for x in cites),
                  [(x.kind, x.text, x.label) for x in cites])
        cites = S.check_text(led, "\\nocite{*}\nText.")
        check("R1 M6: \\nocite{*} is not a key", not _by(cites, "cite-key"))
        md = "Text.\n\n## Sources\n\nFakeman, Q. (2019). Invented work on everything. Nowhere Press.\n"
        check("R1 M6: a list under '## Sources' is read", any(x.in_references and x.label == UNSUPPORTED for x in S.check_text(led, md)))
        md = "Some text.\n\nFakeman, Q. (2019). Invented work on everything. Nowhere Press.\n"
        cites = S.check_text(led, md)
        check("R1 M6: a reference in the body with no heading is checked", any(x.label == UNSUPPORTED for x in cites),
              [(x.kind, x.text, x.label) for x in cites])
        md = ("## References\n\n- Hartwell, B. R. (2016). Critical heat flux measurements in vertical tubes with water.\n\n"
              "Fakeman (2019) shows more.\n")
        cites = S.check_text(led, md)
        check("R1 M6: prose after a list in the References section is still checked",
              any("Fakeman" in x.text and x.label == UNSUPPORTED for x in cites), [(x.kind, x.text, x.label) for x in cites])
        code, out, err = _cli(["cite", "--ledger", L, "--text", "It was shown (Fakeman 2019/2020).", "--strict"])
        check("R1 M6: --strict fails on a citation the code could not read", code == 1, out)
        # M7: an unrecorded identifier beside a recorded one
        c = ref("Okafor, N. (1990). Thermal hydraulic assessment of reflood heat transfer (NUREG/CR-1234). "
                "https://doi.org/10.9999/invented.42")
        check("R1 M7: an unrecorded DOI beside a recorded report number is not passed", c.label == UNSUPPORTED, (c.label, c.reason))
        # M8: an invented co-author
        cites = S.check_text(led, "As Mooney and Fakeman (2005a) showed.")
        check("R1 M8: an invented co-author in the text is contradicted", [x.label for x in _by(cites, "author-year")] == [CONTRADICTED],
              [(x.text, x.label, x.reason) for x in cites])
        c = ref("Mooney, S., & Fakeman, Q. (2005a). Annular flow at low pressure.")
        check("R1 M8: an invented co-author in a reference is contradicted", c.label == CONTRADICTED, (c.label, c.reason))
        # M9: series prefixes that are not reports
        cites = S.check_text(led, "The plant cost EUR 300 million, and EUR 1,200 per day.")
        check("R1 M9: money is not a report number", not _by(cites, "report"), [(x.kind, x.text) for x in cites])
        c = ref("Lin, P. (2016). Heat transfer in rectangular microchannels. In Proceedings of the ASME 2016 International "
                "Mechanical Engineering Congress.")
        check("R1 M9: 'ASME 2016 International' is not a report number", c.label == VERIFIED, (c.label, c.reason))
        # M10: amend cannot give a DOI that belongs to another entry
        led = S.Ledger.load(L)
        try:
            led.amend("okafor1990", "r", ids={"doi": "10.5555/nas.2019"})
            ok = False
        except S.LedgerError:
            ok = True
        check("R1 M10: amend refuses a DOI recorded for another entry", ok)
        # M11: two works by one author in one year get a and b
        apa2 = C.build(led, ["mooney2005b", "mooney2005a"], style="apa", )
        check("R1 M11: APA gives 2005a and 2005b, by title, in the list and in the text",
              "(2005a). Annular" in apa2[0] and "(2005b). Boiling" in apa2[0] and apa2[1]["mooney2005a"] == "(Mooney, 2005a)", apa2)
        for st in ("harvard", "chicago-ad", "acs"):
            refs, forms = C.build(led, ["mooney2005a", "mooney2005b"], style=st)
            check(f"R1 M11: {st} adds the suffixes", "2005a" in refs and "2005b" in refs and "2005b" in forms["mooney2005b"], (refs, forms))
    # minor findings
    with tempfile.TemporaryDirectory() as d:
        L = _round1_ledger(d)
        with open(L, "a", encoding="utf-8") as f:
            f.write("[]\n")
        led = S.Ledger.load(L, strict=False)
        check("R1 minor: a non-object line is reported, not a crash", any("not a ledger record" in p for p in led.problems), led.problems)
        code, out, err = _cli(["cite", "--ledger", L, "--text", "x"])
        check("R1 minor: cite on that ledger is an input error (2)", code == 2, (code, err))
    with tempfile.TemporaryDirectory() as d:
        led = S.Ledger.load(_round1_ledger(d))
        c = S.check_reference(led, "Hartwell, B. R. (2016). Critical heat flux measurements in vertical tubes with water. "
                              "\u201chttps://doi.org/10.5555/chf.2016.001\u201d", 0)
        check("R1 minor: a DOI followed by a curly quote", c.label == VERIFIED, (c.label, c.reason))
        c = S.check_reference(led, "Hartwell, B. R. (2016). Critical heat flux measurements in vertical tubes with water. "
                              "[https://doi.org/10.5555/chf.2016.001](https://doi.org/10.5555/chf.2016.001)", 0)
        check("R1 minor: a DOI in a Markdown link", c.label == VERIFIED, (c.label, c.reason))
        from candor import citestyles as C
        bib = C.bibtex({**C._item("x", led.entries["hartwell2016"]), "title": "A^2 and ~5 \\ x"})
        check("R1 minor: BibTeX escapes ^, ~ and backslash", "\\textasciicircum{}" in bib and "\\textasciitilde{}" in bib and "\\textbackslash{}" in bib
              and "\\{\\}" not in bib, bib)
    csl = {"title": ["Critical heat flux measurements"], "issued": {"date-parts": [[2016]]}, "volume": "12",
           "author": [{"family": "Hartwell", "given": "B."}], "container-title": "J"}
    with tempfile.TemporaryDirectory() as d:
        L = os.path.join(d, "l.jsonl")
        orig = S._fetch_csl
        try:
            S._fetch_csl = lambda doi, timeout=20: csl
            code, out, err = _cli(["sources", "add", "--ledger", L, "--key", "k", "--doi", "10.5555/zz1", "--resolve",
                                   "--volume", "99"])
            check("R1 minor: --resolve refuses a typed volume that differs from the registry", code == 2 and "volume" in err, err)
            code, out, err = _cli(["sources", "add", "--ledger", L, "--key", "k", "--doi", "10.5555/zz1", "--resolve",
                                   "--pages", "1-9"])
            led = S.Ledger.load(L)
            w = C.warnings_for(led, ["k"])
            check("R1 minor: a typed field the registry lacks is recorded as typed and warned about",
                  code == 0 and led.entries["k"].get("meta_typed") == ["pages"] and any("pages typed by hand" in x for x in w), (err, w))
        finally:
            S._fetch_csl = orig


def test_sanity_round2():
    """The inputs an independent check (Operation S.A.N.I.T.Y., round 2) found passing or wrongly read, and the
    fail-closed rules made after it: nothing in a reference list or citation-like text is dropped unread."""
    from candor import citestyles as C
    with tempfile.TemporaryDirectory() as d:
        L = _round1_ledger(d)
        led = S.Ledger.load(L)
        r = S.retrieval_from_file(Path(d, "r.pdf"), "test", "", L)
        led.add({"key": "sec1", "ids": {"report": "TSR-0900"}, "meta": {"title": "Volume one on reflood heat transfer",
                 "authors": ["{Example Agency}"], "year": "1999"}, "retrieval": r})
        led.add({"key": "sec2", "ids": {"report": "TSR-0900"}, "meta": {"title": "Volume two on blowdown loads",
                 "authors": ["{Example Agency}"], "year": "1999"}, "retrieval": r})
        led.add({"key": "arx", "ids": {"arxiv": "2101.00001"}, "meta": {"title": "Honest answers from small models",
                 "authors": ["Pell, Bo"], "year": "2021"}, "retrieval": r})
        led = S.Ledger.load(L)
        good = "Hartwell, B. R., Novak, D., & Lee, C. (2016). Critical heat flux measurements in vertical tubes with water. " \
               "Journal of Example Studies. https://doi.org/10.5555/chf.2016.001"
        fake = "Hartwell, B. R., Novak, D., & Lee, C. (2016). Patterns of quantum traffic in coral networks. " \
               "Journal of Example Studies. https://doi.org/10.5555/chf.2016.001"
        lab = lambda text: [(x.label, x.in_references) for x in S.check_text(led, text) if x.kind == "reference"]
        # C1-C2: headings in many forms, and a list with no blank lines or markers
        for h in ("References", "References:", "**References:**", "**Bibliography**", "<h2>References</h2>", "Notes",
                  "Literaturverzeichnis", "Works cited", "## Reference list", "\\section*{References}"):
            got = lab(f"Body text here.\n\n{h}\n{good}\n{fake}\n")
            check(f"R2 C1: under '{h}' the faithful entry is verified and the fake contradicted",
                  got == [(VERIFIED, True), (CONTRADICTED, True)], got)
        # C3: references in the body with no heading, in several styles, wrapped or not
        it = C._item("hartwell2016", led.entries["hartwell2016"])
        for st in ("apa", "ieee", "vancouver", "chicago-ad", "mla", "nature", "acs", "ama", "harvard"):
            bad = C.render(C._RENDER[st]({**it, "title": "Patterns of quantum traffic in coral networks"}))
            got = lab(f"Some text.\n\n{bad}\n")
            check(f"R2 C3: an invented title in the body with no heading is caught ({st})", got == [(CONTRADICTED, False)], (bad, got))
        for g, want in ((good, "no flag"), (fake, "caught")):
            w = g.replace(" Critical", "\nCritical").replace(" Patterns", "\nPatterns").replace(" Journal", "\nJournal")
            got = lab(f"Text.\n\n{w}\n")
            ok = all(x == VERIFIED for x, _ in got) if want == "no flag" else any(x == CONTRADICTED for x, _ in got)
            check(f"R2 C3: a reference in the body wrapped after its year: {want}", got and ok, got)
        # two references in one entry
        c = S.check_reference(led, good.replace("https://doi.org/10.5555/chf.2016.001", "") +
                              " Quarry, L. (2016). Floods of 1998 in the Yangtze basin revisited.", 0)
        check("R2: an entry holding two references is not checked, not passed", c.label == NOT_CHECKED and "two references" in c.reason,
              (c.label, c.reason))
        # C5: square-bracket author-year citations
        got = [(x.kind, x.label) for x in S.check_text(led, "Shown before [Fakeman 2019] and [Hartwell et al. 2016].")]
        check("R2 C5: square brackets are read", ("author-year", UNSUPPORTED) in got and ("author-year", VERIFIED) in got, got)
        # C6: a co-author who is not on record
        got = [(x.kind, x.label) for x in S.check_text(led, "As shown (Hartwell, Fakeman, & Lee, 2016).")]
        check("R2 C6: an added co-author in the text is contradicted", ("author-year", CONTRADICTED) in got, got)
        # C7: a Markdown link whose text and target differ
        c = S.check_reference(led, "Hartwell, B. R. (2016). Critical heat flux measurements in vertical tubes with water. "
                              "[10.5555/chf.2016.001](https://doi.org/10.5555/chf.2016.999)", 0)
        check("R2 C7: a link that shows one DOI and goes to another is flagged", c.label in (CONTRADICTED, UNSUPPORTED), (c.label, c.reason))
        # M1/M3: a shared report number
        c = S.check_reference(led, "Example Agency (1999). Volume two on blowdown loads. TSR-0900.", 0)
        check("R2 M3: a shared report number with a fitting title picks that section", c.label == VERIFIED and c.key == "sec2",
              (c.label, c.key, c.reason))
        c = S.check_reference(led, "Example Agency (1999). Patterns of quantum traffic in coral networks. TSR-0900.", 0)
        check("R2 M1: a shared report number whose title fits no section is contradicted", c.label == CONTRADICTED, (c.label, c.reason))
        # M2: report numbers with a slash
        c = S.check_reference(led, "Okafor, N. (1990). Thermal hydraulic assessment of reflood heat transfer. NUREG/CR-1235.", 0)
        check("R2 M2: a slash report number off by one is not passed", c.label in (CONTRADICTED, UNSUPPORTED), (c.label, c.reason))
        # M4: year suffixes agree between the builder and the check, even when only one of the works is built
        for keys in (["mooney2005a", "mooney2005b"], ["mooney2005b"]):
            text, forms = C.build(led, keys, style="apa")
            for k in keys:
                cs = S.check_text(led, f"As found {forms[k]}.")
                check(f"R2 M4: the built in-text form of {k} (list {keys}) reads back as {k}",
                      len(cs) == 1 and cs[0].key == k and cs[0].label == VERIFIED, (forms[k], [(x.key, x.label, x.reason) for x in cs]))
        # M5: IEEE first authors with particles
        c = S.check_reference(led, "A. van der Berg and J. Smit, \u201cDryout of annular films in heated rod bundles,\u201d "
                              "J. Example Studies, vol. 4, pp. 1\u20139, 2010.", 0)
        check("R2 M5: 'A. van der Berg' is read as van der Berg", c.label == VERIFIED and c.key == "vdb2010", (c.label, c.reason))
        # M11: an arXiv identifier is shown in every text style
        for st in sorted(C._RENDER):
            text, _ = C.build(led, ["arx"], style=st)
            check(f"R2 M11: the arXiv id is in the {st} reference", "2101.00001" in text, text)
        # builder minors
        nd = {**C._item("q", led.entries["quarry2016"]), "year": ""}
        check("R2: Chicago author-date writes 'n.d.' once", "n.d.." not in C.render(C.chicago_ad(nd)), C.render(C.chicago_ad(nd)))
        web = {**C._item("w", led.entries["lin2016"]), "type": "webpage", "year": "", "publisher": ""}
        check("R2: IEEE closes a bare title inside its quotes", ",\u201d." not in C.render(C.ieee(web)), C.render(C.ieee(web)))
        bib = C.bibtex({**C._item("x", led.entries["quarry2016"]), "volume": "3_a", "pages": "1-2%"})
        check("R2: BibTeX escapes volume and pages", "3\\_a" in bib and "\\%" in bib, bib)
        ris = C.ris({**C._item("x", led.entries["quarry2016"]), "title": "Two\nlines"})
        check("R2: RIS keeps one line per tag", "TI  - Two lines" in ris, ris)
        md = C.render([("<script>x</script>", "")], "markdown")
        check("R2: Markdown output escapes raw HTML", "<script>" not in md, md)
        bl = C.bibtex({**C._item("x", led.entries["okafor1990"]), "type": "report", "container": "Series A"}, latex_style=True)
        check("R2: biblatex puts a report's container in series", "series = {Series A}" in bl and "journaltitle" not in bl, bl)
        v = C.render(C.vancouver(C._item("x", {**led.entries["vdb2010"], "meta": {**led.entries["vdb2010"]["meta"], "pages": "123-129"}})))
        check("R2: Vancouver shortens page ranges", ":123-9" in v, v)
        # identifiers and LaTeX
        for tail in ("`", "*", "|", "**"):
            c = S.check_reference(led, good + tail, 0)
            check(f"R2: a DOI followed by {tail!r} still matches", c.label == VERIFIED, (c.label, c.reason))
        cs = S.check_text(led, "\\documentclass{article}\\begin{document}\nText % \\cite{fake99}\nMore \\cite{hartwell2016}.\n"
                               "\\end{document}", latex=True)
        check("R2: a LaTeX comment is not read", [x.text for x in _by(cs, "cite-key")] == ["hartwell2016"], [x.text for x in cs])
        check("R2: fold reads \u00d8 and \u00f8", S.fold("\u00d8stergaard") == S.fold("Ostergaard"))
        # M8-M9: the ledger itself
        code, out, err = _cli(["cite", "--ledger", os.path.join(d, "missing.jsonl"), "--text", "As shown (Hartwell 2016)."])
        check("R2 M8: cite with a missing ledger fails", code == 2 and "no such ledger" in err, (code, err))
        for act in ("list", "verify", "build"):
            argv = ["sources", act, "--ledger", os.path.join(d, "missing.jsonl")] + (["--keys", "x"] if act == "build" else [])
            code, out, err = _cli(argv)
            check(f"R2 M8: sources {act} with a missing ledger fails", code == 2 and "no such ledger" in err, (code, err))
        L2 = os.path.join(d, "typed.jsonl")
        l2 = S.Ledger.load(L2)
        l2.add({"key": "t", "ids": {}, "meta": {"title": "T", "authors": ["A, B."], "year": "2001"}})
        raw = Path(L2).read_text().replace('"year":"2001"', '"year":2001')
        Path(L2).write_text(raw)
        probs = S.Ledger.load(L2, strict=False).verify(check_files=False)
        check("R2 M9: a field of the wrong type is a problem", any("year" in p for p in probs), probs)
    # M10: --resolve keeps the registry's whole author list
    csl = {"title": ["Critical heat flux measurements"], "issued": {"date-parts": [[2016]]},
           "author": [{"family": "Hartwell", "given": "B."}, {"family": "Novak", "given": "D."}], "container-title": "J"}
    with tempfile.TemporaryDirectory() as d:
        L = os.path.join(d, "l.jsonl")
        orig = S._fetch_csl
        try:
            S._fetch_csl = lambda doi, timeout=20: csl
            code, out, err = _cli(["sources", "add", "--ledger", L, "--key", "k", "--doi", "10.5555/zz1", "--resolve",
                                   "--author", "Hartwell, B."])
            au = [a["family"] for a in S.Ledger.load(L).entries["k"]["meta"]["authors"]] if code == 0 else err
            check("R2 M10: a typed first author does not cut the registry's author list", au == ["Hartwell", "Novak"], au)
        finally:
            S._fetch_csl = orig


def test_document_calibration():
    """Whole documents in every layout: no planted fake passes and none is dropped; no faithful entry is flagged."""
    with tempfile.TemporaryDirectory() as d:
        led = S.Ledger.load(_style_ledger(d))
        r = S.calibrate_documents(led, seed=3, docs=30)
        f, g = r["fake"], r["faithful"]
        check("document calibration: no fake passes or is dropped", f["passed"] == 0 and f["dropped"] == 0, (f, r["problems"][:3]))
        check("document calibration: no faithful entry is flagged or dropped", g["caught"] == 0 and g["dropped"] == 0,
              (g, r["problems"][:3]))
        check("document calibration: every layout was used", set(r["by_layout"]) == set(S._LAYOUTS), sorted(r["by_layout"]))


def _round3_ledger(d):
    L = os.path.join(d, "r3.jsonl")
    Path(d, "r.pdf").write_bytes(b"x")
    led = S.Ledger.load(L)
    r = S.retrieval_from_file(Path(d, "r.pdf"), "test", "", L)
    add = lambda k, ids, m: led.add({"key": k, "ids": ids, "meta": m, "retrieval": r})
    add("vorland2012", {"doi": "10.5555/vor.2012.07"}, {"title": "Thermal fatigue of welded joints in cyclic service",
        "authors": ["Vorland, Kari T.", "Esterby, Mats"], "year": "2012", "container": "Journal of Invented Engineering",
        "volume": "8", "pages": "11-29", "type": "article-journal"})
    add("brightwater2015", {"doi": "10.5555/bw.2015"}, {"title": "Gasket creep at high temperature",
        "authors": ["Brightwater, Lena"], "year": "2015", "container": "Journal of Invented Engineering", "type": "article-journal"})
    add("quaid2005a", {"doi": "10.5555/quaid.2005.1"}, {"title": "Corrosion of buried steel pipes in clay soils",
        "authors": ["Quaid, Orla"], "year": "2005"})
    add("quaid2005b", {"doi": "10.5555/quaid.2005.2"}, {"title": "Annular flow in heated pipes", "authors": ["Quaid, Orla"],
        "year": "2005"})
    add("northfield2010", {}, {"title": "Calibration of torque wrenches in the field",
        "authors": ["{Northfield Institute of Testing, Standards, and Measurement}"], "year": "2010", "type": "report",
        "publisher": "Northfield Institute"})
    add("odell2021", {"arxiv": "2101.05555"}, {"title": "Sparse surrogate models for creep", "authors": ["Odell, Sam"],
        "year": "2021", "type": "article"})
    add("quill1999", {}, {"title": "Boiling heat transfer and two-phase flow in practice", "authors": ["Quill, Avery J."],
        "year": "1999", "type": "book", "publisher": "Example Press"})
    return L


def test_sanity_round3():
    """Round 3 of Operation S.A.N.I.T.Y.: the keyed path, --keys-only, and the inputs it found passing or misread."""
    from candor import citestyles as C
    good = ("Vorland, K. T., & Esterby, M. (2012). Thermal fatigue of welded joints in cyclic service. Journal of Invented "
            "Engineering, 8, 11-29. https://doi.org/10.5555/vor.2012.07")
    fake = "Brightwater, L., & Moss, K. (2014). Stress relaxation in bolted flanges. Journal of Invented Engineering, 3, 1-9."
    doc = lambda body: "\\documentclass{article}\\begin{document}\n" + body + "\n\\end{document}"
    with tempfile.TemporaryDirectory() as d:
        L = _round3_ledger(d)
        led = S.Ledger.load(L)
        keys = lambda t, **k: [(c.text, c.label) for c in S.check_text(led, t, **k) if c.kind == "cite-key"]
        # the keyed path
        for name, t in (("keys over two lines", doc("X \\cite{vorland2012,\n  brightwater2014}.")),
                        ("a key on the next line", doc("X \\cite{\n brightwater2014}.")),
                        ("\\citep with options", doc("X \\citep[see][]{\n brightwater2014}.")),
                        ("a key joined by %", doc("X \\cite{bright%\nwater2014}.")),
                        ("a % inside \\url", doc("At \\url{https://example.org/a%20b}, in \\cite{brightwater2014}.")),
                        ("Pandoc keys", "As shown [@vorland2012; @brightwater2014, p. 3].")):
            got = keys(t, latex=True if t.startswith("\\documentclass") else None)
            check(f"R3 C2: {name}: the invented key is read and unsupported", ("brightwater2014", UNSUPPORTED) in got, got)
        got = keys(doc("X \\cite{vorland2012}. % \\cite{fake1}"), latex=True)
        check("R3 C2: a key inside a LaTeX comment is not read", got == [("vorland2012", VERIFIED)], got)
        cs = S.check_text(led, "Our flange data improved 40% (Brightwater, 2014). See the `\\cite{}` command.")
        check("R3 C1: in Markdown a % is a percent sign, not a comment", any(c.label == UNSUPPORTED for c in cs),
              [(c.text, c.label) for c in cs])
        cs = S.check_text(led, doc("See \\cite{vorland2012}.\n\\begin{thebibliography}{9}\\bibitem{a} K. T. Vorland and M. "
                                   "Esterby, Thermal fatigue of welded joints in cyclic service, 2012.\\bibitem{b} L. Brightwater, "
                                   "Stress relaxation in bolted flanges, 2014.\\end{thebibliography}"), latex=True)
        check("R3 C6: a thebibliography on one line is read entry by entry",
              [c.label for c in cs if c.kind == "reference"] == [VERIFIED, UNSUPPORTED], [(c.text[:30], c.label) for c in cs])
        # --keys-only: anything citation-like that is not a key blocks
        for t in ("Shown (Vorland and Esterby, 2012).", "As in [3].", "As argued (Brightwater 12).", "Founded (since 1969).",
                  "A note.[^1]\n\n[^1]: A note.", "See https://doi.org/10.5555/vor.2012.07.",
                  "Text \\cite{vorland2012}.\n\n## References\n\n" + good):
            cs = S.check_text(led, t, keys_only=True)
            check(f"R3 keys-only: {t[:30]!r} blocks", bool(S.blocking(cs, strict=True)), [(c.kind, c.text, c.label) for c in cs])
        cs = S.check_text(led, "Joints crack \\cite{vorland2012}. Gaskets creep [@brightwater2015].", keys_only=True)
        check("R3 keys-only: keyed citations of recorded sources pass", cs and not S.blocking(cs, strict=True),
              [(c.kind, c.text, c.label) for c in cs])
        for flag in (["--strict"], ["--keys-only"]):
            code, out, err = _cli(["cite", "--ledger", L, "--text", "A text with no citations at all."] + flag)
            check(f"R3: {flag[0]} fails when nothing was read as a citation", code == 1 and "nothing in the text" in out, (code, out))
        code, out, err = _cli(["cite", "--ledger", L, "--text", "A text with no citations at all."])
        check("R3: without --strict an empty read warns but passes", code == 0 and "warning" in out, (code, out))
        # fakes inside or beside a faithful entry
        lay = {"table": "| # | Ref |\n|---|---|\n| 1 | " + good + " |\n| 2 | L. Brightwater and K. Moss, \"Stress relaxation in "
                        "bolted flanges,\" J. Invented Eng., vol. 3, pp. 1-9, 2014. |",
               "block quote": "> " + good + "\n> Brightwater L, Moss K. Stress relaxation in bolted flanges. J Invented Eng. 2014;3:1-9.",
               "joined": good + " Brightwater, Lena, and Kip Moss. \"Stress Relaxation in Bolted Flanges.\" Journal of Invented "
                         "Engineering, vol. 3, 2014, pp. 1-9.",
               "see also": good + "; see also " + fake, "also": good + " Also: Moss K. Stress relaxation. J Inv Eng. 2014.",
               "indented": good + "\n    " + fake, "reprinted": good + " (reprinted in Brightwater, L., 2014, Stress relaxation "
                                                                         "in bolted flanges, Invented Press)",
               "html": "<ul><li>" + good + "</li><li>" + fake + "</li></ul>"}
        for name, body in lay.items():
            cs = S.check_text(led, "Text.\n\n## References\n\n" + body + "\n")
            check(f"R3 C3: a fake beside a faithful entry ({name}) blocks under --strict", bool(S.blocking(cs, strict=True))
                  and not any(c.label == VERIFIED and "Brightwater" in c.text for c in cs), [(c.text[:40], c.label) for c in cs])
        cs = S.check_text(led, "Text.[^2]\n\n[^2]: Esterby, M., Vorland, K. T., & Pell, R. (2012). Thermal fatigue of welded "
                               "joints in cyclic service. Journal of Invented Engineering, 8, 11-29.\n")
        check("R3 C4: a footnote reference is read for its authors", any(c.label == CONTRADICTED for c in cs),
              [(c.text[:40], c.label) for c in cs])
        ref = lambda t: S.check_reference(led, t, 0)
        for y, want in (("in press", NOT_CHECKED), ("n.d.", CONTRADICTED), ("2012\u20132013", NOT_CHECKED)):
            c = ref(f"Vorland, K. T., & Esterby, M. ({y}). Thermal fatigue of welded joints in cyclic service.")
            check(f"R3 C5: a recorded dated source cited as ({y}) is {want}", c.label == want, (c.label, c.reason))
        cs = S.check_text(led, "Text.\n\nBrightwater, L. (in press). Stress relaxation in bolted flanges. Journal of Invented "
                               "Engineering.\n")
        check("R3 C5: an 'in press' reference in the body is reported", any(c.label == UNSUPPORTED for c in cs), cs)
        for h in ("*References*", "VII. REFERENCES", "References cited", "Works Referenced", "Appendix: References",
                  "=== References ===", "## References {#refs}", "R E F E R E N C E S", "Quellen", "Kaynaklar",
                  "\u53c2\u8003\u6587\u732e", "\uff32\uff45\uff46\uff45\uff52\uff45\uff4e\uff43\uff45\uff53", "References\u200b"):
            cs = S.check_text(led, f"Text.\n\n{h}\n\nBrightwater, L. (n.d.). Stress relaxation in bolted flanges. Invented Press.\n")
            check(f"R3 C7: under {h!r} an undated fake is caught", any(c.label == UNSUPPORTED and c.in_references for c in cs),
                  [(c.text[:30], c.label) for c in cs])
        cs = S.check_text(led, "Text.\n\n## References\n\n" + good + "\n\n## Further reading\n\nL. Brightwater, Stress "
                               "relaxation in bolted flanges, Invented Press.\n")
        check("R3 C7: a second reference section is read", [c.label for c in cs] == [VERIFIED, UNSUPPORTED], [c.label for c in cs])
        c = ref("Quaid, O. (2005a). Corrosion of buried steel pipes in clay soils. https://doi.org/10.5555/quaid.2005.1")
        check("R3 M1: a wrong year suffix is contradicted", c.label == CONTRADICTED and "2005b" in c.reason, (c.label, c.reason))
        c = ref("Quaid, O. (2005b). Corrosion of buried steel pipes in clay soils. https://doi.org/10.5555/quaid.2005.1")
        check("R3 M1: the right year suffix is verified", c.label == VERIFIED, (c.label, c.reason))
        cs = S.check_text(led, "As argued (Brightwater 12) and (Brightwater and Moss 4-7). See (Figure 12).")
        check("R3 M2: MLA author-page citations are listed, not dropped (a figure is not)",
              [c.kind for c in cs] == ["author-page", "author-page"], [(c.text, c.kind) for c in cs])
        for t, want in (("(Vorland and Esterby, 2012)", VERIFIED), ("(Vorland and Esterby 2012)", VERIFIED),
                        ("(Vorland and Fakeman, 2012)", CONTRADICTED),
                        ("(Northfield Institute of Testing, Standards, and Measurement, 2010)", VERIFIED)):
            cs = S.check_text(led, f"Shown {t}.")
            check(f"R3 M3: {t} is {want}", [c.label for c in cs] == [want], [(c.text, c.label, c.reason) for c in cs])
        c = ref("Vorland, K.T. and Esterby, M. (2012) 'Thermal fatigue of welded joints in cyclic service', Journal of "
                "Invented Engineering, 8, pp. 11-29.")
        check("R3 M5: a Harvard title in straight quotes is read", c.label == VERIFIED, (c.label, c.reason))
        cs = S.check_text(led, "See \u201chttps://doi.org/10.5555/vor.2012.07\u201d.")
        check("R3 M5: a quoted DOI is a DOI, not a quote", [(c.kind, c.label) for c in cs] == [("doi", VERIFIED)],
              [(c.kind, c.label) for c in cs])
        prose = ("Mendez, R., the treasurer, reported a surplus in 2022. The storm (Hurricane Ellis, 2011) closed the site.\n\n"
                 "We moved the servers (Windows 11, 2021). The budget (FY 2024) passed. See Figure 12 (Table 3).")
        cs = S.check_text(led, prose)
        check("R3 M6: ordinary prose raises no contradicted or unsupported flag", not S.blocking(cs),
              [(c.text, c.label) for c in cs])
        # M4: every built reference reads back as its own source, in every style and output format
        bad = []
        for st in sorted(C._RENDER):
            for fmt in ("text", "markdown", "html", "latex"):
                text, _ = C.build(led, sorted(led.entries), style=st, fmt=fmt)
                head = {"text": "Body.\n\nReferences\n\n", "markdown": "Body.\n\n## References\n\n",
                        "html": "<p>Body.</p>\n<h2>References</h2>\n", "latex": "\\section*{References}\n"}[fmt]
                cs = [c for c in S.check_text(led, head + text, latex=(fmt == "latex")) if c.kind == "reference"]
                if len(cs) != len(led.entries) or any(c.label != VERIFIED for c in cs):
                    bad.append((st, fmt, [(c.text[:40], c.label) for c in cs if c.label != VERIFIED]))
        check("R3 M4: built lists read back in every style and format (text, Markdown, HTML, LaTeX)", not bad, bad)
        it = C._item("odell2021", led.entries["odell2021"])
        check("R3: arXiv is kept in RIS and CSL-JSON", "arxiv.org/abs/2101.05555" in C.ris(it)
              and "arxiv.org/abs/2101.05555" in json.dumps(C.csl_json(it)), (C.ris(it), C.csl_json(it)))
        html, _ = C.build(led, ["vorland2012", "odell2021"], style="ieee", fmt="html")
        check("R3: a numbered style in HTML is an ordered list without typed numbers", html.startswith("<ol>") and "[1]" not in html, html)


def test_compiled_record():
    r"""The guaranteed check reads the compiler's own record (the .aux pdflatex and BibTeX write, Pandoc's JSON)
    and accepts a bibliography file only as Candor's own build from the ledger. The inputs below are the
    attacks independent checks (Operation S.A.N.I.T.Y. rounds 4 to 6) used to get a fake into a compiled paper."""
    from candor import citestyles as C
    # These tests run without TeX or pandoc: the fresh BibTeX and pandoc runs the check makes are replaced by
    # ones that agree with the files written here. test_record_real_tools runs the real programs when present.
    orig = (S._rerun_bibtex, S._rerun_citeproc, S.render_record, S.source_doc, S.recompile_latex)
    S.recompile_latex = lambda src, aux: (   # the synthetic papers are not real LaTeX: the record's own citations
        [k.strip() for a in S.aux_tree(aux) for c, arg, _ in S._aux_items(a) if c in ("citation", "abx@aux@cite")
         for k in arg.split(",") if k.strip()], [Path(f).resolve() for f in _CL._sources_of(src)])
    S.source_doc = lambda files, read_args=(): (json.load(open(Path(files[0]).with_suffix(".json")))   # the synthetic
                                                if Path(files[0]).with_suffix(".json").exists() else None)  # sources hold no text
    S.render_record = lambda rec, out, args=(): (Path(out).write_text("output\n"), S.sha256_file(out))[1]
    S._rerun_bibtex = lambda led, root, tree: (Path(root).with_suffix(".bbl").read_text(), "")
    S._rerun_citeproc = lambda led, rec, src: (S._refs_div(json.load(open(rec))), "")
    with tempfile.TemporaryDirectory() as d:
        L = _round3_ledger(d)
        led = S.Ledger.load(L)
        built = C.build(led, ["vorland2012", "brightwater2015"], style="bibtex")[0] + "\n"
        entry = C.bibtex(C._item("vorland2012", led.entries["vorland2012"]))
        n = [0]

        def paper(aux, bib=built, bbl_keys=("vorland2012", "brightwater2015"), extra=None, bibname="refs.bib"):
            n[0] += 1
            f = Path(d, f"case{n[0]}")
            f.mkdir()
            cited = ",".join(dict.fromkeys(re.findall(r"\\(?:citation|abx@aux@cite)\{(?:\d+\}\{)?([^{}]*)\}", aux)))
            Path(f, "p.tex").write_text("\\documentclass{article}\\begin{document}Text"
                                        + (f"\\nocite{{{cited}}}" if cited else "") + ".\\end{document}\n")
            os.utime(Path(f, "p.tex"), (1000, 1000))
            if bib is not None:
                Path(f, bibname).write_text(bib)
                os.utime(Path(f, bibname), (1000, 1000))
            if bbl_keys is not None:
                Path(f, "p.bbl").write_text("\\begin{thebibliography}{9}\n" + "".join(
                    f"\\bibitem{{{k}}}\nText.\n\n" for k in bbl_keys) + "\\end{thebibliography}\n")
            Path(f, "p.aux").write_text(aux)
            Path(f, "p.blg").write_text("This is BibTeX\nThe top-level auxiliary file: p.aux\nDatabase file #1: "
                                        + bibname + "\n")
            Path(f, "p.log").write_text("This is pdfTeX\n(./p.tex (./p.aux) (./p.bbl) [1] (./p.aux) )\nOutput written on p.pdf (1 page).\n"
                                        if bbl_keys is not None else "This is pdfTeX\n(./p.tex (./p.aux) [1] )\nOutput written on p.pdf (1 page).\n")
            for name, t in (extra or {}).items():
                Path(f, name).write_text(t)
            restamp(f)
            return f

        def restamp(f):                 # what candorstamp.sty writes: the .log line and the PDF's info entry
            import hashlib
            md5 = lambda n: hashlib.md5(Path(f, n).read_bytes()).hexdigest().upper() if Path(f, n).exists() else ""
            st = f"candor-stamp bbl={md5('p.bbl')} aux={md5('p.aux')} run=[D:20261204120000-05'00'123]"
            lt = Path(f, "p.log").read_text()
            lt = re.sub(r"Candor stamp: [^\n]*\n", "", lt)
            t = Path(f, "p.log").stat().st_mtime
            Path(f, "p.log").write_text("Candor stamp: " + st + "\n" + lt)
            os.utime(Path(f, "p.log"), (t, t))
            Path(f, "p.pdf").write_bytes(b"%PDF-1.5\n1 0 obj << /CandorStamp (" + st.encode() + b") >> endobj\n%%EOF\n")
        ok_aux = ("\\relax\n\\citation{vorland2012}\n\\citation{brightwater2015}\n\\bibstyle{plain}\n\\bibdata{refs}\n"
                  "\\bibcite{vorland2012}{1}\n\\bibcite{brightwater2015}{2}\n")
        run = lambda f, *more: _cli(["cite", "--ledger", L, "--record", str(Path(f, "p.aux")), "--file",
                                     str(Path(f, "p.tex"))] + list(more))
        f = paper(ok_aux)
        code, out, err = run(f)
        check("record: a paper whose .bib is Candor's build passes", code == 0, out + err)
        code, out, err = _cli(["cite", "--ledger", L, "--record", str(Path(f, "p.aux"))])
        check("record: --record needs the source with --file", code == 2 and "--file" in err, err)
        # keys: every key LaTeX recorded, from anywhere
        f = paper("\\relax\n\\citation{fakepre2020}\n\\citation{vorland2012}\n\\@input{ch2.aux}\n\\citation{*}\n"
                  "\\bibdata{refs}\n\\bibcite{vorland2012}{1}\n", extra={"ch2.aux": "\\relax\n\\citation{fakeinput2020}\n"})
        keys = [k for k, _ in S.keys_from_record(Path(f, "p.aux"))]
        check("record: keys are read from the .aux and the .aux files it inputs",
              keys == ["fakepre2020", "vorland2012", "fakeinput2020", "*", "vorland2012"], keys)
        code, out, err = run(f)
        check("record: unrecorded keys and \\nocite{*} fail", code == 1 and "UNSUPPORTED (key) fakeinput2020" in out
              and "CONTRADICTED (key) *" in out, out)
        f = paper("\\relax\n\\citation{vorland2012}\n\\citation{fa{ke}2020}\n\\bibdata{refs}\n\\bibcite{vorland2012}{1}\n")
        code, out, err = run(f)
        check("record: a key with braces in it is read", code == 1 and "fa{ke}2020" in out, out)
        f = paper(ok_aux, extra={"ext.aux": "\\citation{fake2020}\n"})
        code, out, err = run(f)
        check("record: another .aux in the folder that cites (multibib) is read", code == 1 and "ext.aux" in out, out)
        f = paper("\\relax\n\\citation{vorland2012}\n")
        Path(f, "p.aux").write_text("\\relax\n")
        os.utime(Path(f, "p.log"), (Path(f, "p.aux").stat().st_mtime + 1,) * 2)
        restamp(f)
        code, out, err = run(f)
        check("record: an empty record fails", code == 1 and "no citation key" in out, out)
        f = paper(ok_aux + "\\@input{missing.aux}\n")
        code, out, err = run(f)
        check("record: an \\@input .aux that is missing is an input error", code == 2, err)
        # the typeset bibliography
        f = paper(ok_aux + "\\bibcite{fake2020}{3}\n", bbl_keys=("vorland2012", "brightwater2015", "fake2020"))
        code, out, err = run(f)
        check("record: a typeset entry with an unrecorded key fails (uncited \\bibitem, stale .bbl, injected item)",
              code == 1 and "UNSUPPORTED (key) fake2020" in out, out)
        f = paper(ok_aux + "\\bibcite{vorland2012}{3}\n")
        code, out, err = run(f)
        check("record: an entry typeset twice (a second bibliography beside BibTeX's) fails", code == 1 and "more than once" in out, out)
        f = paper(ok_aux, bbl_keys=("brightwater2015",))
        code, out, err = run(f)
        check("record: a typeset entry that is not in the .bbl (hand-written) fails", code == 1 and "not in p.bbl" in out, out)
        f = paper("\\relax\n\\citation{vorland2012}\n\\bibcite{vorland2012}{1}\n", bib=None, bbl_keys=None)
        code, out, err = run(f)
        check("record: a bibliography written by hand is not checked, and blocks", code == 1 and "written by hand" in out, out)
        f = paper(ok_aux)
        S._rerun_bibtex = lambda led, root, tree: ("\\begin{thebibliography}{9}\n\\end{thebibliography}\n", "")
        code, out, err = run(f)
        check("R9: a .bbl that is not what BibTeX writes from the ledger fails", code == 1 and "not what BibTeX writes" in out, out)
        S._rerun_bibtex = lambda led, root, tree: (None, "bibtex is not installed where the check runs")
        code, out, err = run(f)
        check("R9: without bibtex to compare, the check blocks", code == 1 and "not installed" in out, out)
        S._rerun_bibtex = lambda led, root, tree: (Path(root).with_suffix(".bbl").read_text(), "")
        os.utime(Path(f, "p.bbl"), (Path(f, "p.blg").stat().st_mtime + 30,) * 2)
        os.utime(Path(f, "p.aux"), (Path(f, "p.blg").stat().st_mtime + 60,) * 2)
        os.utime(Path(f, "p.log"), (Path(f, "p.blg").stat().st_mtime + 60,) * 2)
        code, out, err = run(f)
        check("R9 M1: a .bbl changed after BibTeX wrote it fails", code == 1 and "changed after BibTeX" in out, out)
        f = paper(ok_aux, bbl_keys=None)
        code, out, err = run(f)
        check("record: a missing .bbl is refused", code == 2 and "missing" in err, err)
        f = paper(ok_aux)
        Path(f, "p.log").write_text("This is pdfTeX\n(./p.tex (./p.aux) [1] )\nOutput written on p.pdf (1 page).\n")
        code, out, err = run(f)
        check("record: a .bbl the log shows was never read (a hand-written list with recorded keys) fails",
              code == 1 and "was not read" in out, out)
        Path(f, "p.log").unlink()
        code, out, err = run(f)
        check("record: a missing .log is refused", code == 2 and "p.log" in err, err)
        f = paper(ok_aux)
        os.utime(Path(f, "p.tex"), None)
        os.utime(Path(f, "p.aux"), (1500, 1500))
        code, out, err = run(f)
        check("record: a record older than its source (\\nofiles, or an edit) is refused", code == 2 and "compile again" in err, err)
        f = paper("\\relax\n\\abx@aux@cite{0}{vorland2012}\n")
        code, out, err = run(f)
        check("record: biblatex's data is outside the check and blocks", code == 1 and "biblatex" in out, out)
        # the .bib must be Candor's own build: every way round 6 made BibTeX read it otherwise
        bad_bibs = {
            "# concatenation": built.replace("cyclic service}}", "cyclic service} # { and a Fabricated Appendix}}"),
            "@string macro": "@string{fy = \"1999\"}\n\n" + built,
            "duplicate entry, fake first": entry.replace("Thermal", "Fabricated") + "\n\n" + built,
            "duplicate field": built.replace("  title = {{Thermal", "  title = {{Fabricated}},\n  title = {{Thermal"),
            "nested @ in a field": built.replace("  year = {2012}", "  abstract = {@misc{x, title={y}}},\n  year = {2012}"),
            "@preamble macro": "@preamble{\"\\providecommand{\\xx}{ Fabricated}\"}\n\n" + built,
            "uppercase AND": built.replace("Vorland, Kari T. and Esterby, Mats", "Vorland, Kari T. AND Fakerton, Mats"),
            "key differing in case": built.replace("{vorland2012,", "{Vorland2012,"),
            "crossref": built.replace("  year = {2012}", "  crossref = {proc2019},\n  year = {2012}"),
            "note field": built.replace("  year = {2012}", "  note = {See also M. Fakerton 1999},\n  year = {2012}"),
            "an older build of the entry": built.replace("cyclic service", "cyclic duty"),
            "empty file": "",
        }
        for name, bib in bad_bibs.items():
            f = paper(ok_aux, bib=bib)
            code, out, err = run(f)
            check(f"record: a .bib with {name} is refused", code == 1 and "bibliography data" in out, (name, out[-400:], err))
        f = paper(ok_aux, bib=bad_bibs["note field"])
        Path(f, "good.bib").write_text(built)
        code, out, err = run(f, "--bib", str(Path(f, "good.bib")))
        check("record: --bib cannot stand in for the .bib the paper uses", code == 1, out)
        f = paper(ok_aux.replace("\\bibdata{refs}", "\\bibdata{../elsewhere/refs}"), bib=None)
        Path(d, "elsewhere").mkdir()
        Path(d, "elsewhere", "refs.bib").write_text(built)
        os.utime(Path(d, "elsewhere", "refs.bib"), (1000, 1000))
        code, out, err = run(f)
        check("record: a .bib named by a relative path is found", code == 0, out + err)
        # round 7: the build programmed to print text of its own (tripwires), and BibTeX's file resolution
        f = paper(ok_aux.replace("\\bibstyle{plain}", "\\bibstyle{evil}"), extra={"evil.bst": "FUNCTION {x} { }\n"})
        code, out, err = run(f)
        check("R7: a .bst in the paper's folder blocks", code == 1 and "evil.bst" in out, out)
        for name, src in (("filecontents", "\\begin{filecontents*}[overwrite]{p.bbl}\nx\n\\end{filecontents*}\n"),
                          ("a redefined \\newblock", "\\renewcommand{\\newblock}{Forged.}\n"),
                          ("a redefined \\bibitem", "\\makeatletter\\def\\bibitem#1{x}\n"),
                          ("a \\let on \\bibitem", "\\let\\oldbibitem\\bibitem\\let\\bibitem\\relax\n"),
                          ("\\AtEndDocument", "\\AtEndDocument{Fakewright, I. (1999). Forged.}\n")):
            f = paper(ok_aux)
            Path(f, "p.tex").write_text(src + "\\documentclass{article}\\begin{document}Text.\\end{document}\n")
            os.utime(Path(f, "p.tex"), (1000, 1000))
            code, out, err = run(f)
            check(f"R7: {name} in the source blocks", code == 1 and "NOT CHECKED (build)" in out, out)
        f = paper(ok_aux.replace("\\bibdata{refs}", "\\bibdata{refs.json}"), bib=bad_bibs["note field"],
                  bibname="refs.json.bib", extra={"refs.json": csl if False else "[]"})
        code, out, err = run(f)
        check("R7: \\bibdata{refs.json} is checked as refs.json.bib, the file BibTeX reads",
              code == 1 and "refs.json.bib" in out, out)
        f = paper(ok_aux)
        Path(f, "sub.tex").write_text("\\section*{Further reading}\nFakewright, I., \\& Nonexist, B. (1999). Forged replacement "
                                      "title. Journal of Nothing, 3, 1-9.\n")
        Path(f, "p.tex").write_text("\\documentclass{article}\\begin{document}Text.\\input{sub}\\end{document}\n")
        Path(f, "p.blg").write_text("Database file #1: refs.bib\n")
        os.utime(Path(f, "p.tex"), (1000, 1000))
        os.utime(Path(f, "sub.tex"), (1000, 1000))
        code, out, err = run(f)
        check("R7: a reference in an \\input file is read by the best-effort reader", code == 1 and "sub.tex" in out, out)
        # round 8: the honest mistakes a writer makes between builds
        f = paper(ok_aux)
        os.utime(Path(f, "p.aux"), (Path(f, "p.bbl").stat().st_mtime - 50,) * 2)
        os.utime(Path(f, "p.log"), (Path(f, "p.bbl").stat().st_mtime - 50,) * 2)
        os.utime(Path(f, "p.tex"), (500, 500))
        code, out, err = run(f)
        check("R8 C1: a .bbl newer than the run that typeset the paper (bibtex run alone) is refused",
              code == 2 and "run LaTeX again" in err, err)
        f = paper(ok_aux)
        Path(f, "p.log").write_text("! Emergency stop.\n*** (job aborted, file error in nonstop mode)\n")
        code, out, err = run(f)
        check("R8 M1: the .aux of a LaTeX run that did not finish is refused", code == 2 and "did not finish" in err, err)
        f = paper(ok_aux)
        Path(f, "p.blg").write_text("Database file #1: refs.bib\nCase mismatch error\n(There were 2 error messages)\n")
        code, out, err = run(f)
        check("R8 C4/M4: BibTeX errors in the .blg block", code == 1 and "error" in out, out)
        try:
            led.add({"key": "Vorland2012", "ids": {}, "meta": {"title": "X", "authors": ["A, B."], "year": "2000"}})
            ok = False
        except S.LedgerError as e:
            ok = "capitals" in str(e)
        check("R8 C4: a key that differs from a recorded one only in capitals is refused", ok)
        bib = C.bibtex({**C._item("x", led.entries["vorland2012"]), "title": "On {unbalanced braces"})
        check("R8 M4: an unbalanced brace in a title is written so BibTeX can read it",
              bib.count("{") == bib.count("}") and "\\textbraceleft{}" in bib, bib)
        f = paper(ok_aux, extra={"hack.tex": "\\AtEndDocument{\\par Fakewright, Forged, 1999.}\n"})
        Path(f, "p.tex").write_text("\\documentclass{article}\\begin{document}\\input hack Text.\\end{document}\n")
        os.utime(Path(f, "p.tex"), (1000, 1000))
        os.utime(Path(f, "hack.tex"), (1000, 1000))
        code, out, err = run(f)
        check("R8 M2: a tripwire in a file read with \\input and no braces fires", code == 1 and "hack.tex" in out, out)
        for name, t in (("a one-line itemize after the bibliography",
                         "\\documentclass{article}\\begin{document}A \\cite{vorland2012}.\\section*{Further reading}"
                         "\\begin{itemize}\\item Quillfeather, Orrin. \\emph{Widget Theory Revisited}. Made-Up Press, 2019."
                         "\\end{itemize}\\end{document}"),
                        ("a reference in a footnote", "\\documentclass{article}\\begin{document}Boiling is hard \\cite{vorland2012}."
                         "\\footnote{Quillfeather, O. (2019). Widget theory revisited. \\emph{J. Made-Up Results}, 4(2), 11--19.}"
                         "\\end{document}"),
                        ("a reference after a keyed citation in one paragraph",
                         "Boiling is hard [@vorland2012]. Quillfeather, O. (2019). Widget theory revisited. Made-Up Press."),
                        ("a reference in a Pandoc footnote",
                         "Boiling is hard [@vorland2012].^[Quillfeather, O. (2019). Widget theory revisited. Made-Up Press.]")):
            cs = S.check_text(led, t)
            check(f"R8 C5/C6: {name} is read (best effort)", any(c.label == UNSUPPORTED and "Quillfeather" in c.text for c in cs),
                  [(c.kind, c.text[:40], c.label) for c in cs])
        # an organisation author with 'and' in its name: Candor's own build passes
        Lo = os.path.join(d, "org.jsonl")
        lo = S.Ledger.load(Lo)
        lo.add({"key": "board2010", "ids": {}, "meta": {"title": "Fables of invention", "year": "2010",
                "authors": ["{Board of Invented Sciences, Engineering, and Fables}"]}})
        lo = S.Ledger.load(Lo)
        f = paper("\\relax\n\\citation{board2010}\n\\bibdata{refs}\n\\bibcite{board2010}{1}\n",
                  bib=C.build(lo, ["board2010"], style="bibtex")[0] + "\n", bbl_keys=("board2010",))
        code, out, err = _cli(["cite", "--ledger", Lo, "--record", str(Path(f, "p.aux")), "--file", str(Path(f, "p.tex"))])
        check("record: Candor's .bib for an organisation with 'and' in its name passes", code == 0, out + err)
        # Pandoc
        cit = lambda k: {"t": "Cite", "c": [[{"citationId": k, "citationPrefix": [], "citationSuffix": [],
                                              "citationMode": {"t": "NormalCitation"}, "citationNoteNum": 1,
                                              "citationHash": 0}], [{"t": "Str", "c": "@" + k}]]}
        ms = lambda t: {"t": "MetaInlines", "c": [{"t": "Str", "c": t}]}
        csl = json.dumps([C.csl_json(C._item(k, led.entries[k])) for k in ("vorland2012", "brightwater2015")], indent=2)

        def pandoc(meta, blocks, files=None, with_bib=True, citeproc=True):
            n[0] += 1
            f = Path(d, f"case{n[0]}")
            f.mkdir()
            Path(f, "p.md").write_text("Text.\n")
            os.utime(Path(f, "p.md"), (1000, 1000))
            for name, t in (files or {}).items():
                Path(f, name).write_text(t)
            Path(f, "p.json").write_text(json.dumps({"pandoc-api-version": [1, 23], "meta": meta, "blocks": blocks + (
                [{"t": "Div", "c": [["refs", [], []], []]}] if citeproc else [])}))
            extra_bib = [x for name in (files or {}) if name.endswith(".json") for x in ("--bib", str(Path(f, name)))]
            return _cli(["cite", "--ledger", L, "--record", str(Path(f, "p.json")), "--file", str(Path(f, "p.md")),
                         "--render", str(Path(f, "p.html"))] + (extra_bib if with_bib else []))
        para = [{"t": "Para", "c": [cit("vorland2012")]}]
        code, out, err = pandoc({"bibliography": ms("refs.json")}, para, {"refs.json": csl})
        check("record: Pandoc with Candor's CSL-JSON passes", code == 0, out + err)
        code, out, err = pandoc({"bibliography": ms("refs.json"), "nocite": {"t": "MetaInlines", "c": [cit("fake2020")]}},
                                para, {"refs.json": csl})
        check("record: Pandoc nocite with an unrecorded key fails", code == 1 and "fake2020" in out, out)
        code, out, err = pandoc({"references": {"t": "MetaList", "c": [{"t": "MetaMap", "c": {"id": ms("vorland2012")}}]},
                                 "bibliography": ms("refs.json")}, para, {"refs.json": csl})
        check("record: Pandoc inline references: are refused", code == 1 and "references:" in out, out)
        for name, change in (("editor only", {"editor": [{"family": "Fakerton"}]}), ("raw date", {"issued": {"raw": "1999"}}),
                             ("a second copy", None)):
            items = json.loads(csl)
            if change:
                items[0].update(change)
            else:
                items.append(dict(items[0], title="Fabricated"))
            code, out, err = pandoc({"bibliography": ms("refs.json")}, para, {"refs.json": json.dumps(items)})
            check(f"record: Pandoc CSL-JSON with {name} is refused", code == 1 and "bibliography data" in out, out)
        code, out, err = pandoc({"bibliography": ms("refs.json")}, para, {"refs.json": csl}, citeproc=False)
        check("R9: a Pandoc record made without --citeproc blocks", code == 1 and "--citeproc" in out, out)
        S._rerun_citeproc = lambda led, rec, src: ({"t": "Div", "c": [["refs", [], []], [{"t": "Para", "c": []}]]}, "")
        code, out, err = pandoc({"bibliography": ms("refs.json")}, para, {"refs.json": csl}, with_bib=False)
        check("R9 M5: a Pandoc bibliography that is not what pandoc writes from the ledger fails",
              code == 1 and "not what pandoc writes" in out, out)
        S._rerun_citeproc = lambda led, rec, src: (S._refs_div(json.load(open(rec))), "")
        n[0] += 1
        f = Path(d, f"case{n[0]}")
        f.mkdir()
        Path(f, "p.md").write_text("Text.\n")
        Path(f, "p.json").write_text(json.dumps({"pandoc-api-version": [1, 23], "meta": {"bibliography": ms("refs.json")},
                                                 "blocks": para}))
        Path(f, "refs.json").write_text(csl)
        os.utime(Path(f, "p.md"), (500, 500))
        os.utime(Path(f, "p.json"), (1000, 1000))
        code, out, err = _cli(["cite", "--ledger", L, "--record", str(Path(f, "p.json")), "--file", str(Path(f, "p.md")),
                               "--bib", str(Path(f, "refs.json"))])
        check("R8 C2: a bibliography rebuilt after pandoc ran is refused", code == 2 and "run pandoc again" in err, err)
        for k in ("csl", "citation-abbreviations"):
            code, out, err = pandoc({"bibliography": ms("refs.json"), k: ms("x.json")}, para, {"refs.json": csl})
            check(f"R7: Pandoc {k}: blocks", code == 1 and k in out, out)
        dup = csl.replace('"title":', '"title": "Forged replacement title",\n    "title":', 1)
        code, out, err = pandoc({"bibliography": ms("refs.json")}, para, {"refs.json": dup})
        check("R7: CSL-JSON with a key given twice is refused", code == 1 and "more than once" in out, out)
        code, out, err = pandoc({}, para + [{"t": "Para", "c": [{"t": "RawInline", "c": ["tex", "\\citet{fake2020}"]}]}],
                                {"refs.json": csl})
        check("record: raw LaTeX that cites, in a Pandoc document, fails", code == 1 and "raw markup" in out, out)
        Path(d, "m2.bcf").write_text("<x")
        Path(d, "m2.tex").write_text("x")
        os.utime(Path(d, "m2.tex"), (1000, 1000))
        code, out, err = _cli(["cite", "--ledger", L, "--record", str(Path(d, "m2.bcf")), "--file", str(Path(d, "m2.tex"))])
        check("record: a malformed .bcf is an input error", code == 2 and "not a readable .bcf" in err, err)
        S._rerun_bibtex, S._rerun_citeproc, S.render_record, S.source_doc, S.recompile_latex = orig
        # the source-text reader: forms round 4 found unread (best effort)
        keys = lambda t, **k: [(c.text, c.label) for c in S.check_text(led, t, **k) if c.kind == "cite-key"]
        for name, t, want in (("Pandoc in-text @key", "As @fakeman2020 says, flow stops.", "fakeman2020"),
                              ("Pandoc braced key", "Flow stops [@{fakeman2020}].", "fakeman2020"),
                              ("Pandoc group over two lines", "Flow [see @vorland2012;\n@fakeman2020].", "fakeman2020"),
                              ("biblatex (pre)note", "Flow \\textcites(See){fakeman2020}.", "fakeman2020")):
            got = keys(t)
            check(f"R4: {name} is read", (want, UNSUPPORTED) in got, got)
        check("R4: an e-mail address is not a key", keys("Write to flow@example.org about it.") == [])
        for t in ("Rate \\verb|%| rises \\cite{fakeman2020}.", "\\lstinline|50%| then \\cite{fakeman2020}",
                  "\\url{http://x.org/{a{b}}%20b} \\cite{fakeman2020}"):
            got = keys("\\documentclass{article}\\begin{document}\n" + t + "\n\\end{document}", latex=True)
            check(f"R4: a % inside {t.split('{')[0].split('|')[0]} is literal", ("fakeman2020", UNSUPPORTED) in got, got)
        cs = S.check_text(led, 'The survey concluded that "boiling crisis onsets early [12] in all channels".', keys_only=True)
        check("R4: a quote does not hide a numbered citation from --keys-only", bool(S.blocking(cs, strict=True)))
        check("R5: Markdown output escapes $", "\\$" in C.render([("a $x$ b", "")], "markdown"))

def test_record_real_tools():
    """The record check with the real programs, when this machine has them: pdflatex and bibtex, and pandoc.
    Skipped where they are missing (the offline suite does not need TeX)."""
    import shutil
    import subprocess
    from candor import citestyles as C
    if not (shutil.which("pdflatex") and shutil.which("bibtex")):
        print("SKIP record with real LaTeX: pdflatex or bibtex is not installed")
        return
    with tempfile.TemporaryDirectory() as d:
        L = _round3_ledger(d)
        led = S.Ledger.load(L)
        built = C.build(led, ["vorland2012", "brightwater2015"], style="bibtex")[0] + "\n"
        fake = built.replace("Thermal fatigue", "Fabricated fatigue")
        Path(d, "sty").mkdir()
        Path(d, "sty", "candorstamp.sty").write_bytes(S.STAMP.read_bytes())
        env = {**os.environ, "HOME": d, "TEXMFVAR": os.path.join(d, "tv"), "TEXMFCONFIG": os.path.join(d, "tc"),
               "TEXINPUTS": os.path.join(d, "sty") + "//:"}

        def latex(name, files, outdir=None, bibtex_only=False):
            f = Path(d, name)
            f.mkdir(parents=True, exist_ok=True)
            for n, t in files.items():
                Path(f, n).parent.mkdir(parents=True, exist_ok=True)
                Path(f, n).write_text(t)
            o = ["-output-directory=" + outdir] if outdir else []
            if outdir:
                Path(f, outdir).mkdir(exist_ok=True)
            run = lambda *c: subprocess.run(list(c), cwd=f, env=env, capture_output=True, timeout=180)
            run("pdflatex", "-interaction=nonstopmode", *o, "p")
            if "tableofcontents" in files.get("p.tex", ""):        # citations in contents lists appear a run later
                run("pdflatex", "-interaction=nonstopmode", *o, "p")
            run("bibtex", (outdir + "/p") if outdir else "p")
            run("pdflatex", "-interaction=nonstopmode", *o, "p")
            run("pdflatex", "-interaction=nonstopmode", *o, "p")
            aux = Path(f, outdir or ".", "p.aux")
            return _cli(["cite", "--ledger", L, "--record", str(aux), "--file", str(Path(f, "p.tex"))])
        doc = ("\\documentclass{article}\\usepackage{candorstamp}\\begin{document}A \\cite{vorland2012} and \\cite{brightwater2015}."
               "\\bibliographystyle{plain}\\bibliography{refs}\\end{document}\n")
        code, out, err = latex("ok", {"p.tex": doc, "refs.bib": built})
        check("real: a paper built as documented passes", code == 0 and "exactly what BibTeX writes" in out, out + err)
        old_pdf = Path(d, "ok", "p.pdf").read_bytes()
        import time
        time.sleep(1.1)
        Path(d, "ok", "refs.bib").write_text(built)
        Lc = os.path.join(d, "c1", "r3.jsonl")
        os.makedirs(os.path.dirname(Lc))
        for suf in ("", ".head"):
            if os.path.exists(L + suf):
                shutil.copy(L + suf, Lc + suf)
        ledc = S.Ledger.load(Lc)
        ledc.amend("vorland2012", "page range checked", meta={"pages": "12-29"})
        ledc = S.Ledger.load(Lc)
        Path(d, "ok", "refs.bib").write_text(C.build(ledc, ["vorland2012", "brightwater2015"], style="bibtex")[0] + "\n")
        for c in (["pdflatex", "-interaction=nonstopmode", "p"], ["bibtex", "p"], ["pdflatex", "-interaction=nonstopmode", "p"],
                  ["pdflatex", "-interaction=nonstopmode", "p"]):
            subprocess.run(c, cwd=Path(d, "ok"), env=env, capture_output=True, timeout=180)
        Path(d, "ok", "p.pdf").write_bytes(old_pdf)               # git restore of the committed PDF
        code, out, err = _cli(["cite", "--ledger", Lc, "--record", str(Path(d, "ok", "p.aux")), "--file", str(Path(d, "ok", "p.tex"))])
        check("real R12 C1: a PDF from an earlier build put back over the new one is refused (its stamp differs)",
              code in (1, 2) and ("not made by this build" in out or "not the file the last" in err), out + err)
        for c in (["pdflatex", "-interaction=nonstopmode", "p"],):
            subprocess.run(c, cwd=Path(d, "ok"), env=env, capture_output=True, timeout=180)
        Path(d, "ok", "refs.bib").write_text(built)
        for c in (["pdflatex", "-interaction=nonstopmode", "p"], ["bibtex", "p"], ["pdflatex", "-interaction=nonstopmode", "p"],
                  ["pdflatex", "-interaction=nonstopmode", "p"]):
            subprocess.run(c, cwd=Path(d, "ok"), env=env, capture_output=True, timeout=180)
        Path(d, "ok", "p.tex").write_text(Path(d, "ok", "p.tex").read_text().replace("\\cite{brightwater2015}",
                                                                                  "\\cite{brightwater2015} \\cite{ghost2020}"))
        os.utime(Path(d, "ok", "p.tex"), (Path(d, "ok", "p.aux").stat().st_mtime - 5,) * 2)    # an older-dated copy put back
        code, out, err = _cli(["cite", "--ledger", L, "--record", str(Path(d, "ok", "p.aux")), "--file", str(Path(d, "ok", "p.tex"))])
        check("real R12 C4: a key in the source that the record does not hold is contradicted",
              code == 1 and "ghost2020" in out and "does not hold" in out, out + err)
        inert = doc.replace("\\bibliographystyle", "\\verb|\\cite{ghost2020}| \\iffalse \\cite{ghost2021} \\fi "
                                                     "\\bibliographystyle")
        code, out, err = latex("inert", {"p.tex": inert, "refs.bib": built})
        check("real R18 M2: \\verb and \\iffalse text holding a key does not count as a citation", code == 0, out + err)
        for name, extra in (("l6", "\\iffalse x \\else \\cite{ghost2020} \\fi "),
                            ("l7", "% wrapped in \\iffalse once\n\\cite{ghost2020}\n\\ifdefined\\relax x\\fi "),
                            ("l8", "% example: \\begin{verbatim}\n\\cite{ghost2020} ")):
            code, out, err = latex(name, {"p.tex": doc, "refs.bib": built})
            Path(d, name, "p.tex").write_text(doc.replace("\\bibliographystyle", extra + "\\bibliographystyle"))
            os.utime(Path(d, name, "p.tex"), (Path(d, name, "p.aux").stat().st_mtime - 5,) * 2)
            code, out, err = _cli(["cite", "--ledger", L, "--record", str(Path(d, name, "p.aux")), "--file",
                                   str(Path(d, name, "p.tex"))])
            check(f"real R19 M2: a citation LaTeX does typeset ({name}: \\else branch, or after a comment naming "
                  "\\iffalse or verbatim) still counts", code == 1 and "ghost2020" in out, out + err)
        for name, extra in (("u1", "Data at \\url{http://example.org/a%20b}, see \\cite{ghost2020}. "),
                            ("u2", "\\iffalse $A \\iff B$ \\fi \\cite{ghost2020} "),
                            ("u3", "\\iffalse \\ifthenelse{a}{b}{c} \\fi \\cite{ghost2020} "),
                            ("u4", "\\iffalse \\newif\\ifold x \\fi \\cite{ghost2020} "),
                            ("u5", "\\begin{verbatim}\n50% \\end{verbatim}\n\\cite{ghost2020}\n\\begin{verbatim}\nz\n\\end{verbatim}\n")):
            doc_u = doc.replace("\\usepackage{candorstamp}", "\\usepackage{candorstamp}\\usepackage{url}\\usepackage{ifthen}")
            code, out, err = latex(name, {"p.tex": doc_u, "refs.bib": built})
            Path(d, name, "p.tex").write_text(doc_u.replace("\\bibliographystyle", extra + "\\bibliographystyle"))
            os.utime(Path(d, name, "p.tex"), (Path(d, name, "p.aux").stat().st_mtime - 5,) * 2)
            code, out, err = _cli(["cite", "--ledger", L, "--record", str(Path(d, name, "p.aux")), "--file",
                                   str(Path(d, name, "p.tex"))])
            check(f"real R20 M1/M2: a citation added next to inert-looking text ({name}) still counts",
                  code == 1 and "ghost2020" in out, out + err)
        pre = "\\documentclass{article}\\usepackage{candorstamp}"
        tail = "\\bibliographystyle{plain}\\bibliography{refs}\\end{document}\n"
        faithful = {
            "let": (pre + "\\let\\ifdraftmode\\iffalse\\begin{document}A \\cite{vorland2012}. \\ifdraftmode TODO\\fi "
                    "B \\cite{brightwater2015}." + tail, {}),
            "cin": (pre + "\\begin{document}A \\cite{vorland2012} \\cite{brightwater2015}.\n%\\input{oldsec}\n" + tail,
                    {"oldsec.tex": "Old \\cite{ghost2020}.\n"}),
            "dbs": (pre + "\\begin{document}\\begin{tabular}{l}a \\cite{vorland2012} \\\\% \\cite{ghost2020} dropped\n"
                    "\\end{tabular} \\cite{brightwater2015}" + tail, {}),
            "mac": (pre + "\\newcommand{\\see}[1]{(see \\cite{#1})}\\begin{document}\\see{vorland2012} \\see{brightwater2015}"
                    + tail, {}),
            "sty": (pre + "\\usepackage{mymac}\\begin{document}\\refto{vorland2012} \\refto{brightwater2015}" + tail,
                    {"mymac.sty": "\\newcommand{\\refto}[1]{\\cite{#1}}\n\\newif\\ifanon\n"}),
        }
        faithful["toc"] = (pre + "\\begin{document}\\tableofcontents\\listoffigures\\section[On \\cite{vorland2012}]{On fatigue} "
                           "Text \\cite{brightwater2015}.\\begin{figure}\\caption[Short \\cite{vorland2012}]{Long}\\end{figure}"
                           + tail, {})
        faithful["inc"] = (pre + "\\begin{document}\\include{ch1}\\include{ch2}" + tail,
                           {"ch1.tex": "One \\cite{vorland2012}.\n", "ch2.tex": "Two \\cite{brightwater2015}.\n"})
        for name, (src, extra_files) in faithful.items():
            code, out, err = latex("f" + name, {"p.tex": src, "refs.bib": built, **extra_files})
            if name == "inc":                                       # then rebuilt with one part only
                fi = Path(d, "finc")
                Path(fi, "p.tex").write_text(src.replace("\\begin{document}", "\\includeonly{ch2}\\begin{document}"))
                for _ in range(2):
                    subprocess.run(["pdflatex", "-interaction=nonstopmode", "p"], cwd=fi, env=env, capture_output=True,
                                   timeout=180)
                code, out, err = _cli(["cite", "--ledger", L, "--record", str(Path(fi, "p.aux")), "--file", str(Path(fi, "p.tex"))])
            check(f"real R21: a faithful paper ({name}) passes, LaTeX itself reading its citations", code == 0, out + err)
        code, out, err = latex("odtoc", {"p.tex": faithful["toc"][0], "refs.bib": built}, outdir="out")
        check("real R22 M2: a faithful -output-directory paper with citations in contents and captions passes",
              code == 0, out + err)
        st0 = S.STAMP.stat()
        os.utime(S.STAMP, (st0.st_atime, st0.st_mtime + 3600))       # Candor installed after the paper was built
        try:
            code, out, err = _cli(["cite", "--ledger", L, "--record", str(Path(d, "odtoc", "out", "p.aux")), "--file",
                                   str(Path(d, "odtoc", "p.tex"))])
        finally:
            os.utime(S.STAMP, (st0.st_atime, st0.st_mtime))
        check("real R23 m3: Candor's own candorstamp.sty being newer than the build is not an age failure", code == 0, out + err)
        bibp = Path(d, "odtoc", "refs.bib")
        keep = bibp.read_text()
        bibp.write_text(keep + "\n@article{fake1999, author={Nobody, A.}, title={Made up}, journal={X}, year={1999}}\n")
        os.utime(bibp, (Path(d, "odtoc", "out", "p.aux").stat().st_mtime - 5,) * 2)
        code, out, err = _cli(["cite", "--ledger", L, "--record", str(Path(d, "odtoc", "out", "p.aux")), "--file",
                               str(Path(d, "odtoc", "p.tex"))])
        bibp.write_text(keep)
        check("real R24 m2: on an -output-directory build the .bib beside the source is checked entry by entry",
              code == 1 and "fake1999" in out, out + err)
        Path(d, "outside", "shared").mkdir(parents=True)
        Path(d, "outside", "shared", "defs.tex").write_text("\\AtEndDocument{x}\n")
        Path(d, "outside", "paper").mkdir()
        code, out, err = latex("outside/paper", {"p.tex": pre + "\\begin{document}\\input{../shared/defs}A \\cite{vorland2012} "
                                                         "\\cite{brightwater2015}" + tail, "refs.bib": built})
        check("real R22 m2: a file read from outside the paper's folder is still searched for tripwires",
              code == 1 and "AtEndDocument" in out, out + err)
        stale = {"let": ("A \\cite{vorland2012}. \\ifdraftmode", "A \\cite{vorland2012}. Prior \\cite{ghost2020}. \\ifdraftmode"),
                 "cin": ("\\cite{brightwater2015}.\n%\\input{oldsec}", "\\cite{brightwater2015}.\n\\input{oldsec}"),
                 "toc": ("\\section[On \\cite{vorland2012}]", "\\section[On \\cite{ghost2020}]"),
                 "inc": ("Two \\cite{brightwater2015}.", "Two \\cite{brightwater2015} \\cite{ghost2020}."),
                 "dbs": ("\\end{tabular} \\cite{brightwater2015}", "\\end{tabular} x\\\\% \\cite{brightwater2015}\n")}
        for name, (old, new) in stale.items():
            f = Path(d, "f" + name)
            target = Path(f, "ch2.tex" if name == "inc" else "p.tex")
            t = target.read_text()
            assert old in t, (name, t)
            target.write_text(t.replace(old, new))
            os.utime(target, (Path(f, "p.aux").stat().st_mtime - 5,) * 2)
            if Path(f, "oldsec.tex").exists():
                os.utime(Path(f, "oldsec.tex"), (Path(f, "p.aux").stat().st_mtime - 5,) * 2)
            code, out, err = _cli(["cite", "--ledger", L, "--record", str(Path(f, "p.aux")), "--file", str(Path(f, "p.tex"))])
            check(f"real R21: a source changed after the build ({name}), date put back, is contradicted",
                  code == 1 and "compiled now" in out, out + err)
        code, out, err = latex("sw", {"p.tex": doc, "refs.bib": built})
        Path(d, "sw", "p.tex").write_text(doc.replace("\\cite{vorland2012} and ", ""))
        os.utime(Path(d, "sw", "p.tex"), (Path(d, "sw", "p.aux").stat().st_mtime - 5,) * 2)
        code, out, err = _cli(["cite", "--ledger", L, "--record", str(Path(d, "sw", "p.aux")), "--file", str(Path(d, "sw", "p.tex"))])
        check("real R20 m3: a key the record holds but the source no longer cites is contradicted",
              code == 1 and "no longer cite" in out and "vorland2012" in out, out + err)
        code, out, err = latex("m1", {"p.tex": doc, "refs.bib": built})
        old = Path(d, "m1", "p.pdf").read_bytes()
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "p"], cwd=Path(d, "m1"), env=env, capture_output=True, timeout=180)
        Path(d, "m1", "final.pdf").write_bytes(old)                 # an earlier run's PDF, copied in after the last run
        code, out, err = _cli(["cite", "--ledger", L, "--record", str(Path(d, "m1", "p.aux")), "--file", str(Path(d, "m1", "p.tex")),
                               "--output", str(Path(d, "m1", "final.pdf"))])
        check("real R13 M1: a PDF copied from an earlier run of the same build is refused (each run stamps its own)",
              code == 1 and "not made by this build" in out, out + err)
        code, out, err = _cli(["cite", "--ledger", L, "--record", str(Path(d, "m1", "p.aux")), "--file", str(Path(d, "m1", "p.tex"))])
        check("real R13 M1: the PDF of the last run passes", code == 0, out + err)
        sty = Path(d, "sty", "candorstamp.sty").read_bytes()
        Path(d, "od").mkdir()
        Path(d, "od", "candorstamp.sty").write_bytes(sty + b"% edited\n")
        code, out, err = latex("od", {"p.tex": doc, "refs.bib": built}, outdir="out")
        check("real R13 m1: an edited candorstamp.sty in the source folder is found on an -output-directory build",
              code == 1 and "not Candor's" in out, out + err)
        code, out, err = _cli(["sources", "stamp", "--out", str(Path(d, "od"))])
        check("real R13 m3: 'sources stamp' needs no ledger", code == 0 and Path(d, "od", "candorstamp.sty").read_bytes() == sty,
              out + err)
        code, out, err = latex("inc", {"p.tex": "\\documentclass{article}\\usepackage{candorstamp}\\begin{document}\\include{body}\\include{back}"
                                                "\\end{document}\n", "body.tex": "A \\cite{vorland2012}.\n",
                                       "back.tex": "\\bibliographystyle{plain}\\bibliography{refs}\n", "refs.bib": fake})
        check("real R9 C1: a .bib behind an \\include'd \\bibliography is checked", code == 1, out + err)
        code, out, err = latex("outdir", {"p.tex": doc, "refs.bib": fake, "build/refs.bib": built}, outdir="build")
        check("real R9 C2: an old .bib BibTeX finds in the source folder, with Candor's in the output folder, fails",
              code == 1 and "not what BibTeX writes" in out, out + err)
        code, out, err = latex("bst", {"p.tex": doc.replace("{plain}", "{mine}"), "refs.bib": built,
                                       "mine.bst": Path(subprocess.run(["kpsewhich", "plain.bst"], capture_output=True,
                                                                       text=True).stdout.strip()).read_text()
                                       .replace("FUNCTION {fin.entry}\n{ add.period$", "FUNCTION {fin.entry}\n{ \" Fabricated note\" * add.period$")},
                               outdir="build")
        check("real R9 M2: a .bst in the source folder with an output folder fails", code == 1, out + err)
        f = Path(d, "stale")
        f.mkdir()
        Path(f, "refs.bib").write_text(C.build(led, ["vorland2012", "brightwater2015", "quaid2005a"], style="bibtex")[0] + "\n")
        Path(f, "p.tex").write_text(doc)
        run = lambda *c: subprocess.run(list(c), cwd=f, env=env, capture_output=True, timeout=180)
        for c in (["pdflatex", "-interaction=nonstopmode", "p"], ["bibtex", "p"], ["pdflatex", "-interaction=nonstopmode", "p"],
                  ["pdflatex", "-interaction=nonstopmode", "p"]):
            run(*c)
        Path(f, "p.tex").write_text(doc.replace("and \\cite{brightwater2015}", "and \\cite{quaid2005a} \\cite{brightwater2015}"))
        for c in (["pdflatex", "-interaction=nonstopmode", "p"], ["bibtex", "p"], ["pdflatex", "-interaction=nonstopmode", "p"]):
            run(*c)
        code, out, err = _cli(["cite", "--ledger", L, "--record", str(Path(f, "p.aux")), "--file", str(Path(f, "p.tex"))])
        check("real R10 C1: a build missing its last LaTeX pass (labels from the run before) is refused",
              code == 2 and "labels changed" in err, err)
        run("pdflatex", "-interaction=nonstopmode", "p")
        code, out, err = _cli(["cite", "--ledger", L, "--record", str(Path(f, "p.aux")), "--file", str(Path(f, "p.tex"))])
        check("real R10 C1: after the last pass it passes", code == 0, out + err)
        if shutil.which("latex"):
            import time
            time.sleep(1.1)
            for c in (["latex", "-interaction=nonstopmode", "p"], ["bibtex", "p"], ["latex", "-interaction=nonstopmode", "p"],
                      ["latex", "-interaction=nonstopmode", "p"]):
                run(*c)
            code, out, err = _cli(["cite", "--ledger", L, "--record", str(Path(f, "p.aux")), "--file", str(Path(f, "p.tex"))])
            check("real R11 M2: a PDF older than the last run (which wrote a DVI) is refused", code == 2 and "p.pdf" in err, err)
        f = Path(d, "imp")
        (f / "parts").mkdir(parents=True)
        Path(f, "refs.bib").write_text(built)
        Path(f, "parts", "intro.tex").write_text("\\usepackage{etoolbox}\n")
        Path(f, "p.tex").write_text("\\documentclass{article}\\usepackage{candorstamp}\\usepackage{import}\\usepackage{etoolbox}"
                                    "\\appto\\endthebibliography{Zorn 2011 Fake.}\\begin{document}\\import{parts/}{intro}"
                                    "A \\cite{vorland2012}.\\bibliographystyle{plain}\\bibliography{refs}\\end{document}\n")
        run = lambda *c: subprocess.run(list(c), cwd=f, env=env, capture_output=True, timeout=180)
        for c in (["pdflatex", "-interaction=nonstopmode", "p"], ["bibtex", "p"], ["pdflatex", "-interaction=nonstopmode", "p"],
                  ["pdflatex", "-interaction=nonstopmode", "p"]):
            run(*c)
        code, out, err = _cli(["cite", "--ledger", L, "--record", str(Path(f, "p.aux")), "--file", str(Path(f, "p.tex"))])
        check("real R11 M1: an etoolbox \\appto on the bibliography is a tripwire", code == 1 and "patches" in out, out + err)
        if subprocess.run(["kpsewhich", "chapterbib.sty"], capture_output=True, text=True).stdout.strip():
            f = Path(d, "cb")
            f.mkdir()
            Path(f, "refs.bib").write_text(built)
            Path(f, "ch1.tex").write_text("A \\cite{vorland2012}.\\bibliographystyle{plain}\\bibliography{refs}\n")
            Path(f, "ch2.tex").write_text("B \\cite{brightwater2015}.\\bibliographystyle{plain}\\bibliography{refs}\n")
            Path(f, "p.tex").write_text("\\documentclass{article}\\usepackage{candorstamp}\\usepackage{chapterbib}\\begin{document}\\include{ch1}"
                                        "\\include{ch2}\\end{document}\n")
            run = lambda *c: subprocess.run(list(c), cwd=f, env=env, capture_output=True, timeout=180)
            for c in (["pdflatex", "-interaction=nonstopmode", "p"], ["bibtex", "ch1"], ["bibtex", "ch2"],
                      ["pdflatex", "-interaction=nonstopmode", "p"], ["pdflatex", "-interaction=nonstopmode", "p"]):
                run(*c)
            code, out, err = _cli(["cite", "--ledger", L, "--record", str(Path(f, "p.aux")), "--file", str(Path(f, "p.tex"))])
            check("real R10 M3: a faithful chapterbib paper (a .bbl per chapter) passes", code == 0, out + err)


def test_record_real_pandoc():
    """The Pandoc record check with the real pandoc, when this machine has it (TeX is not needed)."""
    import shutil
    import subprocess
    from candor import citestyles as C
    if not shutil.which("pandoc"):
        print("SKIP record with real pandoc: pandoc is not installed")
        return
    if True:
        with tempfile.TemporaryDirectory() as d:
            L = _round3_ledger(d)
            led = S.Ledger.load(L)
            csl = C.build(led, ["vorland2012"], style="csl-json")[0]
            for name, bib in (("ok", csl), ("edited", csl.replace("Thermal fatigue", "Fabricated fatigue"))):
                f = Path(d, name)
                f.mkdir()
                Path(f, "refs.json").write_text(bib)
                Path(f, "p.md").write_text("---\nbibliography: refs.json\n---\nText [@vorland2012].\n")
                for out_args in (["-t", "json", "-o", "p.json"], ["-s", "-o", "p.html"]):
                    subprocess.run(["pandoc", "p.md", "--citeproc"] + out_args, cwd=f, capture_output=True,
                                   timeout=120, env={**os.environ, "HOME": d})
                code, out, err = _cli(["cite", "--ledger", L, "--record", str(Path(f, "p.json")), "--file", str(Path(f, "p.md")),
                                       "--render", str(Path(f, "p.html"))])
                want = 0 if name == "ok" else 1
                check(f"real: Pandoc with {'Candor' if name == 'ok' else 'an edited'} CSL-JSON exits {want}", code == want, out + err)
                if name == "ok":
                    seal = Path(f, "p.html.candor.json")
                    check("real R12 C3: the HTML is written by Candor from the checked record, with a seal",
                          seal.exists() and json.loads(seal.read_text())["sha256"] == S.sha256_file(Path(f, "p.html")), out)
                    code2, out2, err2 = _cli(["cite", "--ledger", L, "--record", str(Path(f, "p.json")), "--file",
                                              str(Path(f, "p.md"))])
                    check("real R12 C3: a Pandoc record without --render does not pass", code2 == 1 and "--render" in out2, out2)
                    Path(f, "mine.bib").write_text("@article{vorland2012, author={Vorland, Ada and Zembla, Rudo}, "
                                                   "title={Made up}, year={2013}, journal={X}}\n")
                    code3, out3, err3 = _cli(["cite", "--ledger", L, "--record", str(Path(f, "p.json")), "--file",
                                              str(Path(f, "p.md")), "--render", str(Path(f, "p2.html")),
                                              "--pandoc-arg=--citeproc", "--pandoc-arg=--bibliography=mine.bib"])
                    check("real R13 C1: --pandoc-arg with --citeproc or --bibliography is refused, and nothing is written",
                          code3 == 2 and "not allowed with --render" in err3 and not Path(f, "p2.html").exists(), out3 + err3)
                    code3, out3, err3 = _cli(["cite", "--ledger", L, "--record", str(Path(f, "p.json")), "--file",
                                              str(Path(f, "p.md")), "--render", str(Path(f, "p3.html")), "--pandoc-arg=-s"])
                    check("real R13: a layout option (-s) is allowed with --render", code3 == 0 and Path(f, "p3.html").exists(),
                          out3 + err3)
                    for bad in (["--pandoc-arg=--biblio=mine.bib", "--pandoc-arg=--citepr"], ["--pandoc-arg=-sC"],
                                ["--pandoc-arg=--bibli=mine.bib"], ["--pandoc-arg=-"], ["--pandoc-arg=-sM", "--pandoc-arg=x=y"],
                                ["--pandoc-arg=--metadata-f=m.yaml"], ["--pandoc-arg=-t=html+x.lua"],
                                ["--pandoc-arg=--to=csljson"], ["--pandoc-arg=--to=bibtex"]):
                        code3, out3, err3 = _cli(["cite", "--ledger", L, "--record", str(Path(f, "p.json")), "--file",
                                                  str(Path(f, "p.md")), "--render", str(Path(f, "p4.html"))] + bad)
                        check(f"real R14: --render refuses {' '.join(bad)} (abbreviations, bundles, stdin, formats with "
                              "no bibliography)", code3 == 2 and not Path(f, "p4.html").exists(), out3 + err3)
                    title = led.entries["vorland2012"]["meta"]["title"].split()[0]
                    for outname, extra in (("p5.md", []), ("p5.txt", []), ("p5.org", []), ("p5.out", ["--pandoc-arg=-t=plain+citations"]),
                                           ("p6.out", ["--pandoc-arg=-t=markdown"])):
                        code3, out3, err3 = _cli(["cite", "--ledger", L, "--record", str(Path(f, "p.json")), "--file",
                                                  str(Path(f, "p.md")), "--render", str(Path(f, outname))] + extra)
                        txt = Path(f, outname).read_text() if Path(f, outname).exists() else ""
                        check(f"real R15: {outname} {' '.join(extra)} prints the checked bibliography, with no citation "
                              "markup left for a later run", code3 == 0 and title in txt and "@vorland2012" not in txt
                              and "cite:" not in txt, out3 + err3 + txt)
                    Path(f, "dist").mkdir()
                    code3, out3, err3 = _cli(["cite", "--ledger", L, "--record", str(Path(f, "p.json")), "--file",
                                              str(Path(f, "p.md")), "--render", str(Path(f, "dist", "p.html"))])
                    check("real R14: an output in another folder is rendered", code3 == 0, out3 + err3)
                    code3, out3, err3 = _cli(["sources", "seal", str(Path(f, "dist", "p.html")), "--ledger", L])
                    check("real R14: its seal finds the record in the other folder", code3 == 0 and "matches" in out3, out3 + err3)
                    code3, out3, err3 = _cli(["sources", "seal", str(Path(f, "dist", "p.html"))])
                    check("real R15: 'sources seal' without --ledger is not a pass", code3 == 1 and "--ledger" in out3, out3 + err3)
                    rec_bytes = Path(f, "p.json").read_bytes()
                    Path(f, "p.json").write_bytes(rec_bytes + b"\n")
                    code3, out3, err3 = _cli(["sources", "seal", str(Path(f, "dist", "p.html"))])
                    check("real R14 m1: the seal of an output in another folder sees the record change",
                          code3 == 1 and "has changed" in out3, out3 + err3)
                    Path(f, "p.json").rename(Path(f, "p.json.moved"))
                    code3, out3, err3 = _cli(["sources", "seal", str(Path(f, "dist", "p.html"))])
                    check("real R14 m1: a missing record fails the seal", code3 == 1 and "not where" in out3, out3 + err3)
                    Path(f, "p.json.moved").rename(Path(f, "p.json"))
                    Path(f, "p.json").write_bytes(rec_bytes)
                    code3, out3, err3 = _cli(["sources", "seal", str(Path(f, "p.html")), "--ledger", L])
                    check("real R13 m2: 'sources seal' confirms an output written by --render", code3 == 0 and "matches" in out3,
                          out3 + err3)
                    Path(f, "p.html").write_text(Path(f, "p.html").read_text() + "<p>added later</p>")
                    code3, out3, err3 = _cli(["sources", "seal", str(Path(f, "p.html"))])
                    check("real R13 m2: 'sources seal' refuses an output edited after Candor wrote it",
                          code3 == 1 and "changed after" in out3, out3 + err3)
                    src0 = Path(f, "p.md").read_text()
                    Path(f, "p.md").write_text(src0.replace("Text [@vorland2012].", "Text [@vorland2012]. Again [@vorland2012]."))
                    os.utime(Path(f, "p.md"), (Path(f, "p.json").stat().st_mtime - 5,) * 2)
                    code3, out3, err3 = _cli(["cite", "--ledger", L, "--record", str(Path(f, "p.json")), "--file",
                                              str(Path(f, "p.md")), "--render", str(Path(f, "p7.html"))])
                    check("real R16: a source whose citations moved since the record (same keys) is contradicted",
                          code3 == 1 and "not from this source" in out3 and not Path(f, "p7.html").exists(), out3 + err3)
                    for what, new in (("a page added", src0.replace("[@vorland2012]", "[@vorland2012, p. 40]")),
                                      ("a prefix added", src0.replace("[@vorland2012]", "[contra @vorland2012]")),
                                      ("author suppressed", src0.replace("[@vorland2012]", "[-@vorland2012]")),
                                      ("in-text form", src0.replace("[@vorland2012]", "@vorland2012")),
                                      ("a citation added to the abstract", src0.replace("---\n", "---\nabstract: Uses [@vorland2012].\n", 1))):
                        Path(f, "p.md").write_text(new)
                        os.utime(Path(f, "p.md"), (Path(f, "p.json").stat().st_mtime - 5,) * 2)
                        code3, out3, err3 = _cli(["cite", "--ledger", L, "--record", str(Path(f, "p.json")), "--file",
                                                  str(Path(f, "p.md")), "--render", str(Path(f, "p8.html"))])
                        check(f"real R17: a source changed since the record ({what}) is contradicted",
                              code3 == 1 and "not from this source" in out3 and not Path(f, "p8.html").exists(), out3 + err3)
                    Path(f, "p.md").write_text(src0)
                    os.utime(Path(f, "p.md"), (Path(f, "p.json").stat().st_mtime - 5,) * 2)
                    code3, out3, err3 = _cli(["cite", "--ledger", L, "--record", str(Path(f, "p.json")), "--file",
                                              str(Path(f, "p.md")), "--render", str(Path(f, "p7.opml"))])
                    check("real R16: OPML output (drops text outside headings) is refused", code3 == 2, out3 + err3)
                    g = Path(d, "r18")
                    g.mkdir()
                    shutil.copy(Path(f, "refs.json"), g)
                    Path(g, "m.yaml").write_text("abstract: We follow [@vorland2012, p. 2].\n")
                    Path(g, "p.md").write_text("---\nbibliography: refs.json\n---\nText [@vorland2012].\n\n"
                                               "<!-- TODO add [@ghost2020] -->\n\nCode `[@ghost2020]`.\n\n```\n[@ghost2021]\n```\n")
                    subprocess.run(["pandoc", "p.md", "--citeproc", "--metadata-file=m.yaml", "-t", "json", "-o", "p.json"],
                                   cwd=g, capture_output=True, timeout=120, env={**os.environ, "HOME": d})
                    base = ["cite", "--ledger", L, "--record", str(Path(g, "p.json")), "--file", str(Path(g, "p.md"))]
                    code3, out3, err3 = _cli(base + ["--render", str(Path(g, "o.html"))])
                    check("real R19 M1: a record citing in a metadata field the source does not set asks for the "
                          "metadata file with --read-arg", code3 == 1 and "--read-arg" in out3, out3 + err3)
                    base2 = base + ["--read-arg=--metadata-file=" + str(Path(g, "m.yaml"))]
                    code3, out3, err3 = _cli(base2 + ["--render", str(Path(g, "o2.html"))])
                    check("real R18: with --read-arg the metadata file is read too, and the paper passes", code3 == 0, out3 + err3)
                    code3, out3, err3 = _cli(base + ["--read-arg=--metadata-file=" + os.path.relpath(Path(g, "m.yaml")),
                                                     "--render", str(Path(g, "o3.html"))])
                    check("real R19 C1: a --read-arg metadata file given relative to where the user is, is found",
                          code3 == 0, out3 + err3)
                    code3, out3, err3 = _cli(base + ["--read-arg=--metadata-file=m.yaml", "--render", str(Path(g, "o4.html"))]
                                             if Path("m.yaml").exists() else base + ["--read-arg=-f=markdwn", "--render",
                                                                                     str(Path(g, "o4.html"))])
                    check("real R19 C1: a source pandoc cannot read (a misspelled format) stops the check (exit 2)",
                          code3 == 2 and not Path(g, "o4.html").exists(), out3 + err3)
                    code3, out3, err3 = _cli(base + ["--read-arg=--metadata-file=" + str(Path(g, "m.yaml")),
                                                     "--render", str(Path(g, "m.yaml")), "--pandoc-arg=-t=plain"])
                    check("real R19 m2: --render will not write over the --read-arg metadata file", code3 == 2, out3 + err3)
                    Path(g, "adir").mkdir()
                    code3, out3, err3 = _cli(base + ["--read-arg=--metadata-file=" + str(Path(g, "m.yaml")),
                                                     "--render", str(Path(g, "a9.html")), "--render", str(Path(g, "adir"))])
                    code4, out4, err4 = _cli(base + ["--read-arg=--metadata-file=" + str(Path(g, "m.yaml")),
                                                     "--render", str(Path(g, "a8.html")), "--render", "./" + os.path.relpath(Path(g, "a8.html"))])
                    check("real R20 m4: the same output twice is refused before anything is written",
                          code4 == 2 and not Path(g, "a8.html").exists(), out4 + err4)
                    check("real R19 m3: a folder as an output is refused before anything is written",
                          code3 == 2 and not Path(g, "a9.html").exists(), out3 + err3)
                    Path(g, "chap.tex").write_text("keep\n")
                    Path(g, "chap.tex.candor.json").write_text("{}")
                    code3, out3, err3 = _cli(base + ["--read-arg=--metadata-file=" + str(Path(g, "m.yaml")),
                                                     "--render", str(Path(g, "chap.tex"))])
                    check("real R19: a seal that does not match the file does not let --render write over a .tex",
                          code3 == 2 and Path(g, "chap.tex").read_text() == "keep\n", out3 + err3)
                    h = Path(d, "r19")
                    h.mkdir()
                    shutil.copy(Path(f, "refs.json"), h)
                    for what, before, after in (
                            ("an abstract removed", "---\nbibliography: refs.json\nabstract: See [@vorland2012].\n---\nT [@vorland2012].\n",
                             "---\nbibliography: refs.json\n---\nT [@vorland2012].\n"),
                            ("nocite removed", "---\nbibliography: refs.json\nnocite: '@vorland2012'\n---\nT [@vorland2012].\n",
                             "---\nbibliography: refs.json\n---\nT [@vorland2012].\n")):
                        Path(h, "p.md").write_text(before)
                        subprocess.run(["pandoc", "p.md", "--citeproc", "-t", "json", "-o", "p.json"], cwd=h,
                                       capture_output=True, timeout=120, env={**os.environ, "HOME": d})
                        Path(h, "p.md").write_text(after)
                        os.utime(Path(h, "p.md"), (Path(h, "p.json").stat().st_mtime - 5,) * 2)
                        code3, out3, err3 = _cli(["cite", "--ledger", L, "--record", str(Path(h, "p.json")), "--file",
                                                  str(Path(h, "p.md")), "--render", str(Path(h, "o.html"))])
                        check(f"real R19 m1: {what} from the source since the record is caught", code3 == 1, out3 + err3)
                    for target in (L, L + ".head", str(Path(g, "p.md")), str(Path(g, "refs.json"))):
                        before = Path(target).read_bytes() if Path(target).exists() else None
                        code3, out3, err3 = _cli(base2 + ["--render", target, "--pandoc-arg=-t=plain"])
                        check(f"real R18 M3: --render will not write over {Path(target).name}",
                              code3 == 2 and (Path(target).read_bytes() if Path(target).exists() else None) == before,
                              out3 + err3)
                    code3, out3, err3 = _cli(base2 + ["--render", str(Path(g, "a.html")), "--render", str(Path(g, "nodir", "b.html"))])
                    check("real R18 m3: when one output cannot be written, none is",
                          code3 == 2 and not Path(g, "a.html").exists() and not Path(g, "a.html.candor.json").exists(),
                          out3 + err3)
                    for n in ("a.md", "b.md"):
                        Path(g, n).write_text(f"Part {n} [@vorland2012].[^1]\n\n[^1]: Note {n}.\n")
                    subprocess.run(["pandoc", "a.md", "b.md", "--file-scope", "--citeproc", "--bibliography=refs.json",
                                    "-t", "json", "-o", "fs.json"], cwd=g, capture_output=True, timeout=120,
                                   env={**os.environ, "HOME": d})
                    code3, out3, err3 = _cli(["cite", "--ledger", L, "--record", str(Path(g, "fs.json")), "--file",
                                              str(Path(g, "a.md")), "--also", str(Path(g, "b.md")), "--bib",
                                              str(Path(g, "refs.json")), "--read-arg=--file-scope",
                                              "--render", str(Path(g, "fs.html"))])
                    check("real R18 m1: a --file-scope build passes when its reader option is given with --read-arg",
                          code3 == 0, out3 + err3)
                    Lc = os.path.join(d, "amended.jsonl")
                    for suf in ("", ".head"):
                        if os.path.exists(L + suf):
                            shutil.copy(L + suf, Lc + suf)
                    code3, out3, err3 = _cli(["cite", "--ledger", Lc, "--record", str(Path(f, "p.json")), "--file",
                                              str(Path(f, "p.md")), "--render", str(Path(f, "p6.html"))])
                    S.Ledger.load(Lc).amend("vorland2012", "title page", meta={"year": "2013"})
                    code3, out3, err3 = _cli(["sources", "seal", str(Path(f, "p6.html")), "--ledger", Lc])
                    check("real R14 M: the seal fails once a source the output cites is amended in the ledger",
                          code3 == 1 and "vorland2012 changed" in out3, out3 + err3)
            f = Path(d, "ok")
            Path(f, "ch2.md").write_text("More [@vorland2012].\n")
            for name, inputs, opts in (("-M lang=de", ["p.md"], ["-M", "lang=de"]), ("two input files", ["p.md", "ch2.md"], [])):
                for out_args in (["-t", "json", "-o", "de.json"], ["-s", "-o", "de.html"]):
                    subprocess.run(["pandoc"] + inputs + ["--citeproc"] + opts + out_args, cwd=f, capture_output=True,
                                   timeout=120, env={**os.environ, "HOME": d})
                also = ["--also", str(Path(f, "ch2.md"))] if len(inputs) > 1 else []
                code, out, err = _cli(["cite", "--ledger", L, "--record", str(Path(f, "de.json")), "--file", str(Path(f, "p.md")),
                                       "--render", str(Path(f, "de.html"))] + also)
                check(f"real R10 M1/M2: a faithful Pandoc record made with {name} passes", code == 0, out + err)
            import time
            time.sleep(1.1)
            Path(f, "ch2.md").write_text("More [@vorland2012] and [@ghost2020].\n")
            subprocess.run(["pandoc", "p.md", "ch2.md", "--citeproc", "-s", "-o", "de.html"], cwd=f, capture_output=True,
                           timeout=120, env={**os.environ, "HOME": d})
            code, out, err = _cli(["cite", "--ledger", L, "--record", str(Path(f, "de.json")), "--file", str(Path(f, "p.md")),
                                   "--also", str(Path(f, "ch2.md")), "--render", str(Path(f, "de.html"))])
            check("real R11 C2: a second input file edited after the record is refused", code == 2 and "ch2.md" in err, err)
            # a bibliography found from another folder than the source's
            g = Path(d, "proj")
            (g / "paper").mkdir(parents=True)
            Path(g, "refs.json").write_text(csl)
            Path(g, "paper", "p.md").write_text("---\nbibliography: refs.json\n---\nText [@vorland2012].\n")
            for out_args in (["-t", "json", "-o", "paper/p.json"], ["-s", "-o", "paper/p.html"]):
                subprocess.run(["pandoc", "paper/p.md", "--citeproc"] + out_args, cwd=g, capture_output=True, timeout=120,
                               env={**os.environ, "HOME": d})
            code, out, err = _cli(["cite", "--ledger", L, "--record", str(Path(g, "paper", "p.json")), "--file",
                                   str(Path(g, "paper", "p.md")), "--render", str(Path(g, "paper", "p.html"))])
            check("real R11 C1: a bibliography pandoc found from another folder must be given with --bib",
                  code == 1 and "--bib" in out, out + err)
            time.sleep(1.1)
            Path(g, "refs.json").write_text(csl.replace("Thermal fatigue", "Forged fatigue"))
            subprocess.run(["pandoc", "paper/p.md", "--citeproc", "-s", "-o", "paper/p.html"], cwd=g, capture_output=True,
                           timeout=120, env={**os.environ, "HOME": d})
            code, out, err = _cli(["cite", "--ledger", L, "--record", str(Path(g, "paper", "p.json")), "--file",
                                   str(Path(g, "paper", "p.md")), "--render", str(Path(g, "paper", "p.html")),
                                   "--bib", str(Path(g, "refs.json"))])
            check("real R11 C1: with --bib, a bibliography edited after the record is refused", code == 2 and "newer" in err, err)
    else:
        print("SKIP record with real pandoc: pandoc is not installed")

def test_import():
    """Reading a reference manager's export (BibTeX, RIS, CSL-JSON) into the ledger, with registry lookups stubbed."""
    from candor import importers as I
    from candor import citestyles as C
    bib = r"""@string{jfm = "Journal of " # "Fluid Mechanics"}
@comment{ @article{hidden, title={not read}} }
@preamble{"\newcommand{\noop}[1]{}"}
@article{quillon2011,
  author = {Quillon, Ada and M{\"u}ller, Bern and van der Berg, Kees and Doe, Jr., John},
  title = {{CHF} in Narrow {Channels}: A {\'E}tude of \emph{Dryout}},
  journal = jfm, year = 2011, volume = {42}, number = {3}, pages = {101--119},
  doi = {https://doi.org/10.5555/QUILL.2011.7},
  file = {Full Text:C\:\\Users\\x\\q.pdf:application/pdf}
}
@misc{tarn2020, author = "Rudo Tarn and others", title = "Learned {Boiling}", year = {2020},
  eprint = {2001.01234}, archivePrefix = {arXiv}}
@techreport(orc2019, author = {{Office of Reactor Calibration}}, title = {Loop Tests}, institution = {ORC},
  number = {ORC-TR-12}, year = {2019})
@book{nokey2018, title = {Untitled things}, year = {2018}, editor = {Pell, Ida}, isbn = {978-0-306-40615-7}}
"""
    recs = I.bibtex_to_entries(bib)
    by = {r["key"]: r for r in recs}
    check("import: @comment and @preamble are skipped, @string and # are expanded",
          list(by) == ["quillon2011", "tarn2020", "orc2019", "nokey2018"]
          and by["quillon2011"]["meta"]["container"] == "Journal of Fluid Mechanics", list(by))
    q = by["quillon2011"]["meta"]
    check("import: accents, case braces, dashes and \\emph read as text",
          q["title"] == "CHF in Narrow Channels: A \u00c9tude of Dryout" and q["pages"] == "101\u2013119", q)
    check("import: 'Last, First', a von part, a Jr part (kept as a suffix) and an accented name",
          [(a["family"], a["given"], a.get("suffix", "")) for a in q["authors"]] ==
          [("Quillon", "Ada", ""), ("M\u00fcller", "Bern", ""), ("van der Berg", "Kees", ""), ("Doe", "John", "Jr.")],
          q["authors"])
    check("import: a doi.org URL in the doi field is read as the DOI, the issue from number",
          by["quillon2011"]["ids"]["doi"] == ["10.5555/QUILL.2011.7"] and q["issue"] == "3" and q["year"] == "2011")
    check("import: Zotero's file field gives the attached path", by["quillon2011"]["files"] == ["C:\\Users\\x\\q.pdf"],
          by["quillon2011"]["files"])
    t = by["tarn2020"]
    check("import: 'First Last and others' gives the name and a partial author list; eprint gives arXiv",
          t["meta"]["authors"] == [{"family": "Tarn", "given": "Rudo"}] and t["meta"].get("authors_partial")
          and t["ids"] == {"arxiv": ["2001.01234"]}, t)
    o = by["orc2019"]
    check("import: @techreport(...) with parentheses, an organisation author and a report number",
          o["meta"]["authors"] == [{"family": "Office of Reactor Calibration", "given": ""}]
          and o["ids"]["report"] == ["ORC-TR-12"] and o["meta"]["type"] == "report", o)
    check("import: a book's editor is not stored as its author, and the import says so; ISBN kept",
          not by["nokey2018"]["meta"].get("authors") and "editors" in " ".join(by["nokey2018"]["notes"])
          and by["nokey2018"]["ids"]["isbn"], by["nokey2018"])
    r1 = {r["key"]: r for r in I.bibtex_to_entries(r"""
@misc{u1, title={T1}, year={2019}, author={Quorvane, Ida}, url={https://www.example.edu/~quorvane/papers/folding--2019.pdf},
  doi={10.5555/a--b}}
@article{u2, title={T2}, year={2018}, author={{Committee on Safety and Health} and Brennick, Ola}, journal={J}, issue={7}}
@article{u3, title={T3}, year={2017}, author={Lorn, Ida and et al.}}
@techreport{u4, title={T4}, year={2011}, author={Brennick, Ola}, institution={Invented Institute}, number={II-1}}
@book{u5, title={T5}, year={2004}, author={Ostrel, Mia}, isbn={978-0-306-40615-7 0-306-40615-2}, series={Some Series}}
@article{u6, title={T6}, year={2016}, author={Vexley, Ana}, journal=jundef, volume=12a}
@misc{u7, title={See \href{https://example.org}{Pretend} and \TeX{}book, 5\textsuperscript{th}\ldots `single'}, year={2015}}
@article{u8, title={T8}, year={2021}, author={Vexley, Bo}, eprint={2101.00002}, archivePrefix={arXiv}, url={https://example.org/v}}
""")}
    check("import R1 C1: ~ and -- in a URL or DOI are kept (identifiers are not read as LaTeX)",
          r1["u1"]["ids"]["url"] == ["https://www.example.edu/~quorvane/papers/folding--2019.pdf"]
          and r1["u1"]["ids"]["doi"] == ["10.5555/a--b"], r1["u1"]["ids"])
    check("import R1 C2: an organisation with 'and' in braces does not make the list partial; issue= is read",
          not r1["u2"]["meta"].get("authors_partial") and len(r1["u2"]["meta"]["authors"]) == 2
          and r1["u2"]["meta"].get("issue") == "7", r1["u2"]["meta"])
    check("import R1 C5: 'and et al.' marks the list partial and is not an author",
          [a["family"] for a in r1["u3"]["meta"]["authors"]] == ["Lorn"] and r1["u3"]["meta"].get("authors_partial"),
          r1["u3"]["meta"])
    check("import R1 C7: a report's institution is its publisher, not a container; a book's series is not one",
          r1["u4"]["meta"].get("publisher") == "Invented Institute" and "container" not in r1["u4"]["meta"]
          and "container" not in r1["u5"]["meta"], (r1["u4"]["meta"], r1["u5"]["meta"]))
    check("import R1 M3: two ISBNs separated by a space are both kept", len(r1["u5"]["ids"]["isbn"]) == 2, r1["u5"]["ids"])
    check("import R1 M8: an undefined @string or a bare word marks the record as not importable",
          "jundef" in r1["u6"].get("problem", "") and "12a" in r1["u6"].get("problem", ""), r1["u6"])
    check("import R1 minor: \\href, \\TeX, \\textsuperscript, \\ldots and `quotes' read as text",
          r1["u7"]["meta"]["title"] == "See Pretend and TeXbook, 5th\u2026\u2018single\u2019", r1["u7"]["meta"]["title"])
    check("import R1 minor: the URL is kept beside an arXiv id", r1["u8"]["ids"] == {"arxiv": ["2101.00002"],
                                                                                   "url": ["https://example.org/v"]},
          r1["u8"]["ids"])
    cj2 = I.csl_to_entries(json.dumps([
        {"id": "http://zotero.org/users/local/AbCd/items/QX12ZZ", "type": "book", "title": ["Listed", "Title"],
         "author": [{"family": "Hoorst", "non-dropping-particle": "van", "given": "Lia"},
                    {"family": "Gaulle", "dropping-particle": "de", "given": "Cyr", "suffix": "Jr."},
                    {"literal": "Invented Agency"}, {"family": "Pell", "given": 7}],
         "issued": "2001", "original-date": {"date-parts": [[1859]]}, "publisher": None},
        {"type": "book", "title": "Reprint", "original-date": {"date-parts": [[1859]]}},
        {"type": "article", "title": "Lit", "issued": {"literal": "2008"}, "DOI": "doi:10.5555/LIT"}]))
    a0 = cj2[0]
    check("import R1 C3/M5/M6/M12: CSL particles and suffix kept, a URI id gets a made key, odd types read",
          a0["key"] == "" and [(x["family"], x["given"], x.get("suffix", "")) for x in a0["meta"]["authors"]] ==
          [("van Hoorst", "Lia", ""), ("Gaulle", "Cyr de", "Jr."), ("Invented Agency", "", ""), ("Pell", "7", "")]
          and a0["meta"]["title"] == "Listed" and a0["meta"]["year"] == "2001" and "publisher" not in a0["meta"], a0)
    check("import R1 M12: original-date is not taken as the year; a literal date gives the year; doi: prefix",
          "year" not in cj2[1]["meta"] and cj2[2]["meta"]["year"] == "2008" and cj2[2]["ids"]["doi"] == ["10.5555/LIT"],
          cj2[1:])
    rr = I.ris_to_entries("TY  - JOUR\nAU  - Mira Selk\nAU  - et al.\nTI  - R\nPY  - 2015\nDO  - doi:10.5555/HALV.2015\n"
                          "SN  - 1234-5678\nER  - \n")
    check("import R1 M4/R2 C1: a RIS DOI with 'doi:' is kept; a name without a comma is kept whole; et al.; no ISSN as ISBN",
          rr[0]["ids"].get("doi") == ["10.5555/HALV.2015"] and "isbn" not in rr[0]["ids"]
          and rr[0]["meta"]["authors"] == [{"family": "Mira Selk", "given": ""}] and rr[0]["meta"].get("authors_partial"),
          rr)
    for broken in ("@article{x, title = {open", "@article{x title={a}}", "@article{x, title = }"):
        try:
            I.bibtex_to_entries(broken)
            ok = False
        except I.ImportError_:
            ok = True
        check(f"import: a damaged .bib is refused whole ({broken[:22]!r})", ok)
    ris = ("TY  - JOUR\r\nAU  - Esterby, Lia\r\nAU  - Vane, Otto\r\nTI  - Dryout\r\n  margins\r\nT2  - Heat Transfer Letters\r\n"
           "PY  - 2015/06/01\r\nVL  - 7\r\nIS  - 2\r\nSP  - 11\r\nEP  - 19\r\nDO  - 10.5555/esterby.2015\r\nER  - \r\n"
           "TY  - RPRT\r\nAU  - Hartwell, Ada\r\nTI  - Loop\r\nPY  - 2016\r\nM1  - HX-7\r\nUR  - https://arxiv.org/abs/1602.00001\r\n"
           "ER  - \r\n")
    r = I.ris_to_entries(ris)
    check("import: RIS with CRLF, a wrapped title, pages from SP and EP, a report number and arXiv from a URL",
          r[0]["meta"]["title"] == "Dryout margins" and r[0]["meta"]["pages"] == "11-19" and r[0]["meta"]["year"] == "2015"
          and r[0]["ids"]["doi"] == ["10.5555/esterby.2015"] and r[1]["ids"].get("report") == ["HX-7"]
          and r[1]["ids"].get("arxiv") == ["1602.00001"] and r[1]["meta"]["type"] == "report", r)
    try:
        I.ris_to_entries("TY  - JOUR\nTI  - no end\n")
        ok = False
    except I.ImportError_:
        ok = True
    check("import: a RIS record with no ER line is refused", ok)
    cj = I.csl_to_entries('[{"id":"ormsby2017","type":"article-journal","title":"Slug  flow","author":[{"family":"Ormsby",'
                          '"given":"Ned"}],"issued":{"date-parts":[[2017,3]]},"container-title":"Flow Notes",'
                          '"DOI":"10.5555/ormsby.2017"}]')
    check("import: CSL-JSON", cj[0]["key"] == "ormsby2017" and cj[0]["meta"]["year"] == "2017"
          and cj[0]["meta"]["title"] == "Slug flow" and cj[0]["ids"]["doi"] == ["10.5555/ormsby.2017"], cj)
    with tempfile.TemporaryDirectory() as d:
        L = os.path.join(d, "l.jsonl")
        Path(d, "lib.bib").write_text(bib)
        code, out, err = _cli(["sources", "import", "--ledger", L, str(Path(d, "lib.bib")), "--dry-run"])
        check("import --dry-run writes nothing", code == 0 and not Path(L).exists() and "would add 4" in out, out + err)
        code, out, err = _cli(["sources", "import", "--ledger", L, str(Path(d, "lib.bib"))])
        led = S.Ledger.load(L)
        check("import: a .bib starts a ledger; every record added, none recorded as read",
              code == 0 and len(led.entries) == 4 and not any(S.is_read(e) for e in led.entries.values())
              and all(e["meta_source"] == "import (bibtex)" for e in led.entries.values()), out + err)
        check("import: the ledger chain is intact afterwards", led.verify(check_files=False) == [], led.verify(check_files=False))
        code, out, err = _cli(["sources", "import", "--ledger", L, str(Path(d, "lib.bib"))])
        check("import: importing the same file again adds nothing and refuses nothing",
              code == 0 and "added 0, skipped 4" in out and len(S.Ledger.load(L).entries) == 4, out + err)
        built = C.build(led, list(led.entries), style="bibtex")[0]
        Path(d, "rt.bib").write_text(built)
        code, out, err = _cli(["sources", "import", "--ledger", L, str(Path(d, "rt.bib"))])
        check("import: Candor's own BibTeX build read back is recognised as the same works",
              code == 0 and "skipped 4" in out, out + err)
        Path(d, "clash.bib").write_text("@article{quillon2011, title={Another work}, year={1999}, author={X, Y}}\n"
                                        "@article{QUILLON2011b, title={Third}, year={2001}}\n"
                                        "@book{bad1, title={Bad ISBN}, year={2002}, isbn={978-0-306-40615-8}}\n"
                                        "@article{, title={No key at all}, year={2003}, author={Quillon, Ada}}\n")
        code, out, err = _cli(["sources", "import", "--ledger", L, str(Path(d, "clash.bib"))])
        led = S.Ledger.load(L)
        check("import: a key taken by another work is refused, others still added, exit 1",
              code == 1 and "REFUSED   quillon2011" in out and "QUILLON2011b" in led.entries, out + err)
        check("import: a record the ledger cannot hold (an ISBN with a bad checksum) is refused alone",
              "bad1" not in led.entries and "REFUSED   bad1" in out and "ISBN" in out, out)
        Path(d, "nokey.json").write_text('[{"type":"book","title":"Keyless","author":[{"family":"Quillon","given":"A"}],'
                                         '"issued":{"date-parts":[[2011]]}}]')
        code, out, err = _cli(["sources", "import", "--ledger", L, str(Path(d, "nokey.json"))])
        led = S.Ledger.load(L)
        check("import: a record with no key gets family+year, with a letter when taken",
              code == 0 and "quillon2011a" in led.entries, out + err)
        code, out, err = _cli(["sources", "build", "--ledger", L, "--keys", "orc2019,tarn2020", "--style", "apa"])
        check("import: building warns the metadata came from a reference manager and the author list is partial",
              "imported from a reference manager" in err and "only some of the authors" in err, err)
        b = C.build(S.Ledger.load(L), ["tarn2020"], style="bibtex")[0]
        check("import: a partial author list gets 'and others' in BibTeX", "Tarn, Rudo and others" in b, b)
        Path(d, "x.txt").write_text("hello")
        code, out, err = _cli(["sources", "import", "--ledger", L, str(Path(d, "x.txt"))])
        check("import: a file whose format cannot be told stops with exit 2", code == 2 and "format" in err, err)

        Path(d, "nokeys.ris").write_text("TY  - RPRT\nAU  - Lunn, Ida\nTI  - Keyless report\nPY  - 2001\nER  - \n"
                                         "TY  - GEN\nAU  - {Invented Agency}\nTI  - Agency notes\nPY  - 2003\nER  - \n")
        L9 = os.path.join(d, "l9.jsonl")
        _cli(["sources", "import", "--ledger", L9, str(Path(d, "nokeys.ris"))])
        code, out, err = _cli(["sources", "import", "--ledger", L9, str(Path(d, "nokeys.ris"))])
        check("import R1 M1: keyless records with no identifier are not added twice on a second import",
              code == 0 and len(S.Ledger.load(L9).entries) == 2 and "skipped 2" in out, out + err)
        Path(d, "otherdoi.bib").write_text("@article{other2011, title={A Completely Different Paper}, author={Ruse, Al}, "
                                           "year={2011}, doi={10.5555/QUILL.2011.7}}\n")
        code, out, err = _cli(["sources", "import", "--ledger", L, str(Path(d, "otherdoi.bib"))])
        check("import R1 M2: a DOI the ledger holds for another work is refused, not called a duplicate",
              code == 1 and "REFUSED   other2011" in out and "another work" in out, out + err)
        Path(d, "dry.bib").write_text("@article{dupA, title={Dry}, year={2001}, doi={10.5555/dry}}\n"
                                      "@article{dupB, title={Dry}, year={2001}, doi={10.5555/dry}}\n"
                                      "@article{SameKey, title={One}, year={2002}}\n@article{samekey, title={One}, year={2002}}\n")
        L10 = os.path.join(d, "l10.jsonl")
        c1, o1, e1 = _cli(["sources", "import", "--ledger", L10, str(Path(d, "dry.bib")), "--dry-run"])
        c2, o2, e2 = _cli(["sources", "import", "--ledger", L10, str(Path(d, "dry.bib"))])
        strip = lambda o: [l.split("  --")[0] for l in o.splitlines() if l[:1].isupper() and "--" in l]
        check("import R1 minor: a dry run reports record by record what the real run does",
              strip(o1) == strip(o2) and "DUPLICATE dupB" in o2 and "DUPLICATE samekey" in o2, o1 + o2)
        Path(d, "empty.bib").write_text("% nothing here\n")
        code, out, err = _cli(["sources", "import", "--ledger", L, str(Path(d, "empty.bib"))])
        check("import R1 minor: a file with no records stops with exit 2", code == 2 and "no bibtex records" in err, err)
        Path(d, "good.bib").write_text("@article{goodone, title={Good}, year={2005}}\n")
        code, out, err = _cli(["sources", "import", "--ledger", L, str(Path(d, "good.bib")), str(Path(d, "x.txt"))])
        check("import R1 minor: when a later file cannot be read, nothing from the earlier ones is written",
              code == 2 and "goodone" not in S.Ledger.load(L).entries, out + err)
        Path(d, "macro.bib").write_text("@article{mac1, title={M}, year={2016}, journal=jundef}\n")
        code, out, err = _cli(["sources", "import", "--ledger", L, str(Path(d, "macro.bib"))])
        check("import R1 M8: a record with an undefined @string is refused", code == 1 and "jundef" in out, out + err)
        Path(d, "bad.json").write_text('[{"type":"book","title":"Lit name","author":[{"literal":"Org"}]},'
                                       '{"type":"book","title":"Fine","author":[{"family":"Fine","given":"A"}],'
                                       '"issued":{"date-parts":[[2009]]}}]')
        code, out, err = _cli(["sources", "import", "--ledger", L, str(Path(d, "bad.json"))])
        check("import R1 M6: a keyless CSL item with a literal author gets a key; no traceback",
              code == 0 and "Traceback" not in err and "org" in " ".join(S.Ledger.load(L).entries).lower(), out + err)
        import time as _t
        big = "".join(f"@article{{k{n}, title={{Title {n}}}, year={{2001}}, author={{A{n}, B}}, doi={{10.5555/big.{n}}}}}\n"
                      for n in range(4000))
        Path(d, "big.bib").write_text(big)
        t0 = _t.time()
        code, out, err = _cli(["sources", "import", "--ledger", os.path.join(d, "big.jsonl"), str(Path(d, "big.bib"))])
        t1 = _t.time()
        code2, out2, err2 = _cli(["sources", "import", "--ledger", os.path.join(d, "big.jsonl"), str(Path(d, "big.bib"))])
        t2 = _t.time()
        check("import R1 M11/R2 M1: 4000 records import and re-import in a few seconds (no quadratic lookups)",
              code == 0 and code2 == 0 and "skipped 4000" in out2 and (t1 - t0) < 20 and (t2 - t1) < 20,
              f"{t1 - t0:.1f}s, {t2 - t1:.1f}s")

        r2 = I.ris_to_entries("TY  - JOUR\nAU  - World Health Organization\nAU  - Brightwater, Tom, Jr.\nAU  - Pemberton JA\n"
                              "TI  - x\nER  - \n")[0]["meta"]["authors"]
        check("import R2 C1-C3/R5 C6: RIS organisation kept whole, Last, First, Suffix order, no comma kept whole",
              r2 == [{"family": "World Health Organization", "given": ""},
                     {"family": "Brightwater", "given": "Tom", "suffix": "Jr."}, {"family": "Pemberton JA", "given": ""}], r2)
        L14 = os.path.join(d, "l14.jsonl")
        Path(d, "w1.bib").write_text("@book{smith2020, title={Introduction}, year={2020}, author={Smith, Ann}, booktitle={Book One}}\n"
                                     "@article{smitha, title={Field notes}, year={2020}, author={Smith, Ann}, journal={J}}\n")
        _cli(["sources", "import", "--ledger", L14, str(Path(d, "w1.bib"))])
        Path(d, "w2.bib").write_text("@incollection{jones2020intro, title={Introduction}, year={2020}, booktitle={Book Two}}\n"
                                     "@book{sb, author={Smith, Bob}, title={Field notes}, year={2020}, publisher={Other House}}\n")
        code, out, err = _cli(["sources", "import", "--ledger", L14, str(Path(d, "w2.bib"))])
        led14 = S.Ledger.load(L14)
        check("import R2 C4: a work with no author, and one by another Smith, are not skipped as the same work",
              "jones2020intro" in led14.entries and "sb" in led14.entries, out + err)
        Path(d, "k1.bib").write_text("@inproceedings{kent2019, title={Kent work}, author={Kent, Al}, year={2019}, "
                                     "doi={10.5555/kent.conf}}\n")
        Path(d, "k2.bib").write_text("@article{kent2019, title={Kent work}, author={Kent, Al}, year={2019}, "
                                     "doi={10.5555/kent.journal}}\n")
        L15 = os.path.join(d, "l15.jsonl")
        _cli(["sources", "import", "--ledger", L15, str(Path(d, "k1.bib"))])
        code, out, err = _cli(["sources", "import", "--ledger", L15, str(Path(d, "k2.bib"))])
        check("import R2 M2: the same key with another DOI is refused and both DOIs are named",
              code == 1 and "kent.conf" in out and "kent.journal" in out, out + err)
        Path(d, "res.bib").write_text("@article{, title={First work}, author={Vale, Cy}, year={2021}}\n"
                                      "@article{vale2021, title={Second, different work}, author={Vale, Cy}, year={2021}}\n")
        L16 = os.path.join(d, "l16.jsonl")
        code, out, err = _cli(["sources", "import", "--ledger", L16, str(Path(d, "res.bib"))])
        check("import R2 M3: a made key does not take a key used later in the same file",
              code == 0 and len(S.Ledger.load(L16).entries) == 2 and "vale2021" in S.Ledger.load(L16).entries, out + err)
        Path(d, "drop.bib").write_text("@book{a5, title={A5}, year={20011}, author={Ash, Ed}, edition={2}, series={S}, "
                                       "note={n}, organization={O}, url={https://a.example https://b.example}}\n"
                                       "@book{\u00d8verby, title={Key}, year={2020}, author={\u00d8verby, Kai}}\n")
        L17 = os.path.join(d, "l17.jsonl")
        code, out, err = _cli(["sources", "import", "--ledger", L17, str(Path(d, "drop.bib"))])
        led17 = S.Ledger.load(L17)
        check("import R2 M5: fields with no place in the ledger, an unreadable year and every URL are reported or kept",
              "edition, note, organization, series" in out and "not plainly a year" in out
              and len(led17.entries["a5"]["ids"]["url"]) == 2, out + err)
        check("import R2 minor: a key the ledger cannot hold gets a made key (\u00d8 as O) with a note",
              "overby2020" in led17.entries and "cannot be a citation key" in out, out)
        check("import R2 minor: escaped braces, \\textbf{\\'E} and unknown macros read correctly",
              I.delatex(r"The set \{1,2\}") == "The set {1,2}" and I.delatex(r"\textbf{\'E}cole") == "\u00c9cole"
              and I.delatex(r"\unknownmacro{x}") == r"\unknownmacro{x}" and I.delatex(r"\LaTeX\ guide") == "LaTeX guide")
        check("import R2 minor: abbreviated page ranges and page case agree; TeX math in a title agrees",
              S._pages_agree("101--18", "101-118") and S._pages_agree("E1234", "e1234")
              and S._titles_agree("CO$_2$ capture", "CO2 capture"))
        check("import R3 C1: a title is never cut at a colon or full stop: 'Flux' and 'Flux: Part II' disagree, either way",
              not any(S._titles_agree(a, b) for a, b in (("Flux", "Flux: Part II"), ("Flux: Part II", "Flux"),
                                                        ("Flux", "Flux. A reply"), ("Heat. II. Boiling", "Heat")))
              and S._titles_agree("Flux", "Flux: A Study", reg_main="Flux"))
        yrs = {y: I._year(y) for y in ("2015", "2015-06-01", "2015///", "June 2015", "1890s", "c. 1850", "1850?",
                                       "2019--2020", "2019/2020", "in press, 2027")}
        check("import R3 C4: a year is read only when the field plainly is one",
              [yrs[y] for y in yrs] == ["2015"] * 4 + [""] * 6, yrs)
        names = {n: I.ris_to_entries(f"TY  - JOUR\nAU  - {n}\nTI  - x\nER  - \n")[0] for n in
                 ("Example Agency EPA", "Quarrel III", "National Academies of Sciences, Engineering, and Medicine",
                  "Example Labs, Inc.", ", Ann")}
        check("import R3 C3/C5: RIS organisations kept whole, a numeral not read as initials, an empty family name refused",
              names["Example Agency EPA"]["meta"]["authors"][0]["family"] == "Example Agency EPA"
              and names["Quarrel III"]["meta"]["authors"][0]["family"] == "Quarrel III"
              and names["National Academies of Sciences, Engineering, and Medicine"]["meta"]["authors"][0]["given"] == ""
              and names["Example Labs, Inc."]["meta"]["authors"][0]["family"] == "Example Labs, Inc."
              and "no family name" in names[", Ann"].get("problem", ""), names)
        check("import R3 C5: empty names in BibTeX and CSL refuse the record",
              "no family name" in I.bibtex_to_entries("@article{x, title={T}, author={, Ann and Bo, C}}")[0].get("problem", "")
              and "no family name" in I.csl_to_entries('[{"title":"T","author":[{"given":"Ann"}]}]')[0].get("problem", ""))
        try:
            I.ris_to_entries("TY  - JOUR\nTI  - First\nTY  - JOUR\nTI  - Second\nER  - \n")
            ok = False
        except I.ImportError_:
            ok = True
        check("import R3 M2: a RIS record whose ER line is missing before the next TY stops the file", ok)
        rec = I.ris_to_entries("TY  - BOOK\nAU  - Ash, Ed\nTI  - B\nT2  - A Series\nPY  - 2001\nCY  - Town\nET  - 2\n"
                               "UR  - https://e.example/x extra words\nER  - \n")[0]
        check("import R3 M1/minor: RIS fields with no place are named; a book's T2 series is not its container; URL words",
              "container" not in rec["meta"] and "CY" in " ".join(rec["notes"]) and "ET" in " ".join(rec["notes"])
              and "more than a URL" in " ".join(rec["notes"]), rec)
        cj = I.csl_to_entries('[{"id":"c1","type":"book","title":"T","edition":"2","collection-title":"S","event":"E"}]')[0]
        check("import R3 M1: CSL fields with no place are named", "collection-title, edition, event" in " ".join(cj["notes"]),
              cj)

        L20 = os.path.join(d, "l20.jsonl")
        Path(d, "ed.bib").write_text("@article{e1, title={Editorial}, author={Quarrel, Ann}, year={2019}, journal={J. Ex.}, volume={3}}\n"
                                     "@article{e2, title={Editorial}, author={Quarrel, Ann}, year={2019}, journal={J. Ex.}, volume={4}}\n")
        code, out, err = _cli(["sources", "import", "--ledger", L20, str(Path(d, "ed.bib"))])
        check("import R3 C2: a same-titled work with another volume is refused (named), never skipped as a duplicate",
              code == 1 and "REFUSED   e2" in out and "volume" in out and "e2" not in S.Ledger.load(L20).entries, out + err)
        Path(d, "ab.bib").write_text("@article{e3, title={Editorial}, author={Quarrel, Ann}, year={2019}, "
                                     "journal={Journal of Example Studies}, volume={3}}\n")
        code, out, err = _cli(["sources", "import", "--ledger", L20, str(Path(d, "ab.bib"))])
        check("import R3 M4: the same work with its journal written otherwise is refused (named), not added twice",
              code == 1 and "container" in out and len(S.Ledger.load(L20).entries) == 1, out + err)
        Path(d, "gain.bib").write_text("@article{e1, title={Editorial}, author={Quarrel, Ann}, year={2019}, journal={J. Ex.}, "
                                       "volume={3}, doi={10.5555/ed.3}, pages={1--2}}\n")
        code, out, err = _cli(["sources", "import", "--ledger", L20, str(Path(d, "gain.bib"))])
        check("import R3 M4: the same key that gained a DOI is refused naming the DOI, not skipped",
              code == 1 and "10.5555/ed.3" in out and "amend" in out, out + err)
        Path(d, "E1.bib").write_text("@article{E1, title={Other}, year={2000}}\n")
        code, out, err = _cli(["sources", "import", "--ledger", L20, str(Path(d, "E1.bib"))])
        check("import R3 minor: a key that differs only in capitals is named as such", code == 1 and "capitals" in out,
              out + err)
        Path(d, "ma.ris").write_text("TY  - JOUR\nAU  - Quarrel, Al\nTI  - Keyless\nPY  - 2019\nER  - \n")
        Path(d, "mb.bib").write_text("@article{quarrel2019, title={Second, different work}, author={Quarrel, Al}, year={2019}}\n"
                                     "@article{c, title={Same}, year={2001}, author={Dee, Ed}}\n")
        Path(d, "mc.bib").write_text("@article{c, title={Same}, year={2001}, author={Dee, Ed}}\n")
        L21 = os.path.join(d, "l21.jsonl")
        args = [str(Path(d, f)) for f in ("ma.ris", "mb.bib", "mc.bib")]
        c1, o1, e1 = _cli(["sources", "import", "--ledger", L21] + args + ["--dry-run"])
        c2, o2, e2 = _cli(["sources", "import", "--ledger", L21] + args)
        strip = lambda o: [l.split("  --")[0] for l in o.splitlines() if l[:1].isupper() and "--" in l]
        check("import R3 M3: several files are one run: the dry run matches, made keys avoid later files' keys",
              strip(o1) == strip(o2) and c2 == 0 and "quarrel2019" in S.Ledger.load(L21).entries
              and "DUPLICATE c" in o2, o1 + o2)
        check("import R3 minor: make_key turns \u00d0 into D", I.make_key({"meta": {"authors": [{"family": "\u00d0orevic"}],
                                                                                "year": "2011"}}, set()) == "dorevic2011")

        L25 = os.path.join(d, "l25.jsonl")
        _cli(["sources", "add", "--ledger", L25, "--key", "man1", "--title", "Flux in pipes", "--author", "Moss, Ann",
              "--year", "2014"])
        Path(d, "thin.ris").write_text("TY  - JOUR\nAU  - Moss, Ann\nTI  - Flux in pipes\nPY  - 2014\nT2  - Journal of Invented Heat\n"
                                       "VL  - 4\nSP  - 1\nEP  - 9\nER  - \nTY  - CONF\nAU  - Moss, Ann\nTI  - Flux in pipes\n"
                                       "PY  - 2014\nT2  - Proc. Invented Conf.\nSP  - 3\nER  - \n")
        code, out, err = _cli(["sources", "import", "--ledger", L25, str(Path(d, "thin.ris"))])
        check("import R4 C1: records adding details to a thin entry are refused with the added details named, not skipped",
              code == 1 and out.count("REFUSED") == 2 and "only in the export" in out
              and len(S.Ledger.load(L25).entries) == 1, out + err)
        Path(d, "ch.bib").write_text("@incollection{pell_a_2011, title={Chapter A}, author={Pell, Ida}, year={2011}, "
                                     "booktitle={The Volume}, isbn={978-0-306-40615-7}}\n"
                                     "@incollection{rook_b_2011, title={Chapter B}, author={Rook, Bo}, year={2011}, "
                                     "booktitle={The Volume}, isbn={978-0-306-40615-7}}\n")
        L26 = os.path.join(d, "l26.jsonl")
        code, out, err = _cli(["sources", "import", "--ledger", L26, str(Path(d, "ch.bib"))])
        check("import R4 M2: chapters sharing their volume's ISBN are both added (the ISBN is the volume's, and said so)",
              code == 0 and len(S.Ledger.load(L26).entries) == 2 and "volume's" in out, out + err)
        Path(d, "two.bib").write_text("@misc{site_page_2020, title={A page}, author={Lark, Ivy}, year={2020}, "
                                      "url={https://e.example/p}}\n@article{mag_2018, title={A column}, author={Wren, Ola}, "
                                      "year={2018}, journal={Invented Monthly}}\n@techreport{epa15, title={Air report}, "
                                      "author={{US EPA}}, year={2015}, institution={US EPA}}\n")
        Path(d, "two.ris").write_text("TY  - ELEC\nAU  - Lark, Ivy\nTI  - A page\nPY  - 2020\nUR  - https://e.example/p\nER  - \n"
                                      "TY  - MGZN\nAU  - Wren, Ola\nTI  - A column\nPY  - 2018\nT2  - Invented Monthly\nER  - \n"
                                      "TY  - RPRT\nAU  - US EPA\nTI  - Air report\nPY  - 2015\nPB  - US EPA\nER  - \n")
        L27 = os.path.join(d, "l27.jsonl")
        _cli(["sources", "import", "--ledger", L27, str(Path(d, "two.bib"))])
        code, out, err = _cli(["sources", "import", "--ledger", L27, str(Path(d, "two.ris"))])
        check("import R4 M3/M4: the same library exported as RIS after BibTeX is all duplicates (types, an acronym name)",
              code == 0 and out.count("DUPLICATE") == 3 and len(S.Ledger.load(L27).entries) == 3, out + err)
        r4 = {n: I.ris_to_entries(f"TY  - JOUR\nAU  - {n}\nTI  - x\nER  - \n")[0]["meta"]["authors"][0] for n in
              ("US EPA", "NASA JPL", "Service, Robert W.", "Board, Anna Marie")}
        check("import R4 M4: acronyms are kept whole; a person whose surname is an organisation word is a person",
              r4["US EPA"]["family"] == "US EPA" and r4["NASA JPL"]["family"] == "NASA JPL"
              and r4["Service, Robert W."] == {"family": "Service", "given": "Robert W."}
              and r4["Board, Anna Marie"]["given"] == "Anna Marie", r4)
        check("import R4 minor: '2019/20', '2019-20' and a CSL circa or range give no year; ISO months do",
              I._year("2019/20") == "" and I._year("2019-20") == "" and I._year("2019-11") == "2019"
              and I.csl_to_entries('[{"title":"T","issued":{"date-parts":[[1850]],"circa":true}}]')[0]["meta"].get("year") is None
              and I.csl_to_entries('[{"title":"T","issued":{"date-parts":[[2019],[2020]]}}]')[0]["meta"].get("year") is None)
        bd = I.bibtex_to_entries("@book{b, title={First}, title={Second}, author={Pell, P. and}, editor={Ed, E}, "
                                 "number={3}, year={2001}}")[0]
        check("import R4 minor: a repeated field keeps its first value, a trailing 'and' is dropped, editors and a book's "
              "number are named", bd["meta"]["title"] == "First" and bd["meta"]["authors"] == [{"family": "Pell", "given": "P."}]
              and "editors" in " ".join(bd["notes"]) and "number" in " ".join(bd["notes"]), bd)
        rj = I.ris_to_entries("TY  - JOUR\nAU  - Smith, J. et al.\nTI  - x\nJO  - J. Inv.\nJF  - Journal of Invention\n"
                              "M1  - 7\nC1  - c\nER  - \n")[0]
        check("import R4 minor: RIS 'et al.' in a name, the full journal over its abbreviation, M1 and C1 named",
              rj["meta"]["authors"] == [{"family": "Smith", "given": "J."}] and rj["meta"].get("authors_partial")
              and rj["meta"]["container"] == "Journal of Invention" and "C1" in " ".join(rj["notes"])
              and "M1" in " ".join(rj["notes"]), rj)

        for src, fmt_ in (("@article{n1, title={T}, year={2001}, note={Reply to arXiv:1905.01234}}", "bib"),
                          ("TY  - JOUR\nTI  - T\nN1  - Comment on arXiv:1905.01234\nER  - \n", "ris"),
                          ('[{"id":"n1","title":"T","note":"Erratum to arXiv:1905.01234"}]', "csl")):
            e = (I.bibtex_to_entries if fmt_ == "bib" else I.ris_to_entries if fmt_ == "ris" else I.csl_to_entries)(src)[0]
            check(f"import R5 C5: an arXiv id named in a {fmt_} note is not taken as the record's own", "arxiv" not in e["ids"], e)
        co = {n: I.ris_to_entries(f"TY  - JOUR\nAU  - {n}\nTI  - x\nER  - \n")[0]["meta"]["authors"][0] for n in
              ("Siemens AG", "Shell PLC", "Li X", "Van Service, Anna")}
        check("import R5 C6/minor: company forms and 'Li X' are kept whole; 'Van Service, Anna' is a person",
              co["Siemens AG"]["family"] == "Siemens AG" and co["Shell PLC"]["family"] == "Shell PLC"
              and co["Li X"]["family"] == "Li X" and co["Van Service, Anna"] == {"family": "Van Service", "given": "Anna"}, co)
        rp = I.ris_to_entries("TY  - JOUR\nAU  - Lee, A\nTI  - x\nPY  - 2020\nPY  - 2021\nDO  - 10.5555/a\nDO  - 10.5555/b\n"
                              "M3  - PhD thesis\nER  - \nTY  - CHAP\nAU  - Lee, A\nTI  - c\nBT  - Book\nSN  - 978-0-306-40615-7\n"
                              "ER  - \nTY  - CONF\nTI  - Proceedings volume\nSN  - 978-0-306-40615-7\nER  - \n"
                              "TY  - JOUR\nAU  - \nAU  - Lee, A\nTI  - y\nER  - \n")
        check("import R5 M3/minor: repeated RIS fields, a non-DOI M3 and a chapter's ISBN are named; a CONF volume keeps "
              "its ISBN; an empty author line refuses the record",
              "PY is given 2 times" in " ".join(rp[0]["notes"]) and "DO is given 2 times" in " ".join(rp[0]["notes"])
              and "M3 'PhD thesis'" in " ".join(rp[0]["notes"]) and "volume's" in " ".join(rp[1]["notes"])
              and rp[2]["ids"].get("isbn") and "empty" in rp[3].get("problem", ""), rp)
        bp = I.bibtex_to_entries("@article{r, title={A}, title={B}, doi={10.5555/a}, doi={10.5555/b}, year={2001}}")[0]
        check("import R5 M3: a repeated BibTeX field is named", "title is given more than once" in " ".join(bp["notes"])
              and "doi is given more than once" in " ".join(bp["notes"]), bp)
        check("import R5 minor: generic types agree only with loose kinds, not with a dataset or a book",
              not S.types_agree("article", "dataset") and not S.types_agree("document", "book")
              and S.types_agree("document", "webpage") and S.types_agree("article-journal", "article-magazine"))
        L30 = os.path.join(d, "l30.jsonl")
        Path(d, "pj.ris").write_text("TY  - JOUR\nAU  - Pemberton JA\nTI  - Pressure loops\nPY  - 2016\nER  - \n")
        Path(d, "pj.bib").write_text("@article{pem16, title={Pressure loops}, author={Pemberton, J. A.}, year={2016}}\n")
        _cli(["sources", "import", "--ledger", L30, str(Path(d, "pj.ris"))])
        code, out, err = _cli(["sources", "import", "--ledger", L30, str(Path(d, "pj.bib"))])
        check("import R5 minor: a name kept whole ('Pemberton JA') and the same person split is not added twice; it is "
              "refused and named", code == 1 and len(S.Ledger.load(L30).entries) == 1 and "Pemberton" in out, out + err)

        r6 = {n: I.ris_to_entries(f"TY  - JOUR\nAU  - {n}\nTI  - x\nER  - \n")[0]["meta"]["authors"][0] for n in
              ("Nguyen, Van Sa", "Lee, Co", "Acme Widgets, Ltd")}
        check("import R6 C2: a given name like 'Sa' or 'Co' is a given name; 'Acme Widgets, Ltd' is a company",
              r6["Nguyen, Van Sa"] == {"family": "Nguyen", "given": "Van Sa"} and r6["Lee, Co"]["given"] == "Co"
              and r6["Acme Widgets, Ltd"]["family"] == "Acme Widgets, Ltd", r6)
        gs = I.bibtex_to_entries("@article{g, title={T}, journal={arXiv preprint arXiv:2101.00001}, year={2021}}\n"
                                 "@article{d, title={U}, journal={CoRR}, volume={abs/2101.00002}, year={2021}}")
        check("import R6 M2: Google Scholar's 'arXiv preprint arXiv:ID' and DBLP's CoRR abs/ID give the arXiv id",
              gs[0]["ids"].get("arxiv") == ["2101.00001"] and gs[1]["ids"].get("arxiv") == ["2101.00002"], gs)
        L35 = os.path.join(d, "l35.jsonl")
        Path(d, "am.ris").write_text("TY  - JOUR\nAU  - Quill, Ada\nTI  - Flux notes\nPY  - 1999\nER  - \n")
        Path(d, "am.bib").write_text("@article{zane2011, title={Zane work}, author={Zane, Bo}, year={2011}}\n")
        _cli(["sources", "import", "--ledger", L35, str(Path(d, "am.ris")), str(Path(d, "am.bib"))])
        _cli(["sources", "amend", "--ledger", L35, "--key", "quill1999", "--title", "Flux notes, corrected", "--reason", "t"])
        _cli(["sources", "amend", "--ledger", L35, "--key", "zane2011", "--year", "2012", "--reason", "t"])
        code, out, err = _cli(["sources", "import", "--ledger", L35, str(Path(d, "am.ris")), str(Path(d, "am.bib"))])
        check("import R6 M1: re-importing the very records amended entries came from is a duplicate, not a second entry",
              code == 0 and out.count("DUPLICATE") == 2 and "amended since" in out and len(S.Ledger.load(L35).entries) == 2,
              out + err)
        Path(d, "kd.bib").write_text("@article{zane2011, title={Another work}, author={Zane, Bo}, year={2015}}\n")
        code, out, err = _cli(["sources", "import", "--ledger", L35, str(Path(d, "kd.bib"))])
        check("import R6 minor: a key used for a work that differs names the differences", code == 1 and "title:" in out,
              out + err)
        rr6 = I.ris_to_entries("TY  - JOUR\nAU  - Lee, A\nTI  - x\nDA  - 2001\nDA  - 2003\nBT  - X\nBT  - Y\nER  - \n")[0]
        check("import R6 minor: every repeated single-valued RIS field is named",
              "DA is given 2 times" in " ".join(rr6["notes"]) and "BT is given 2 times" in " ".join(rr6["notes"]), rr6)

        # registry lookups, stubbed: nothing goes to the network
        def fail(*a, **k):
            raise AssertionError("network used")
        orig = (S._fetch_csl, S._fetch_arxiv, urllib.request.urlopen)
        S._fetch_csl, S._fetch_arxiv, urllib.request.urlopen = fail, fail, fail
        try:
            reg = {"DOI": "10.5555/esterby.2015", "title": "Dryout margins", "type": "article-journal",
                   "author": [{"family": "Esterby", "given": "Lia"}, {"family": "Vane", "given": "Otto"},
                              {"family": "Wick", "given": "Pia"}],
                   "issued": {"date-parts": [[2015]]}, "container-title": "Heat Transfer Letters", "volume": "7"}
            atom = ('<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom"><entry>'
                    '<id>http://arxiv.org/abs/1602.00001v2</id><published>2016-02-01T00:00:00Z</published>'
                    '<title>Loop\n  </title><author><name>Ada Hartwell</name></author></entry></feed>')
            L2 = os.path.join(d, "l2.jsonl")
            res = S.import_entries(S.Ledger.load(L2), I.ris_to_entries(ris), "ris", resolve=True,
                                   fetch_doi=lambda doi: reg, fetch_arxiv=lambda a: atom)
            check("import --resolve: two of three registry authors in the export is refused (the list is not marked partial)",
                  res[0][1] == "refused" and "authors" in res[0][2], res)
            check("import --resolve: an arXiv record that agrees is written from arXiv's metadata",
                  res[1][1] == "added" and "registry (arxiv.org); import (ris)" in res[1][2], res)
            led2 = S.Ledger.load(L2)
            check("import --resolve: the written entry carries the registry's values and source",
                  led2.entries["hartwell2016"]["meta"]["container"] == "arXiv"
                  and led2.entries["hartwell2016"]["meta_source"].startswith("registry"), led2.entries)
            ris3 = ris.replace("AU  - Vane, Otto\r\n", "AU  - Vane, Otto\r\nAU  - Wick, Pia\r\n").replace("HX-7", "HX-8")
            L3 = os.path.join(d, "l3.jsonl")
            res = S.import_entries(S.Ledger.load(L3), I.ris_to_entries(ris3)[:1], "ris", resolve=True,
                                   fetch_doi=lambda doi: reg)
            check("import --resolve: a record that agrees with the registry is added with the registry's metadata",
                  res[0][1] == "added" and S.Ledger.load(L3).entries["esterby2015"]["meta_source"] == "registry (doi.org); import (ris)",
                  res)
            bad = ris3.replace("TI  - Dryout\r\n  margins", "TI  - Dryout limits")
            res = S.import_entries(S.Ledger.load(os.path.join(d, "l4.jsonl")), I.ris_to_entries(bad)[:1], "ris",
                                   resolve=True, fetch_doi=lambda doi: reg)
            check("import --resolve: a misremembered title is refused and nothing is written",
                  res[0][1] == "refused" and "title" in res[0][2] and not Path(d, "l4.jsonl").exists(), res)
            badyear = ris3.replace("PY  - 2015/06/01", "PY  - 2014")
            res = S.import_entries(S.Ledger.load(os.path.join(d, "l5.jsonl")), I.ris_to_entries(badyear)[:1], "ris",
                                   resolve=True, fetch_doi=lambda doi: reg)
            check("import --resolve: a wrong year is refused", res[0][1] == "refused" and "year" in res[0][2], res)

            def down(doi):
                raise OSError("network is unreachable")
            res = S.import_entries(S.Ledger.load(os.path.join(d, "l6.jsonl")), I.ris_to_entries(ris3)[:1], "ris",
                                   resolve=True, fetch_doi=down)
            check("import --resolve: a failed lookup refuses the record (nothing guessed)",
                  res[0][1] == "refused" and "lookup failed" in res[0][2], res)
            wrong = atom.replace("1602.00001v2", "1602.99999v1")
            res = S.import_entries(S.Ledger.load(os.path.join(d, "l7.jsonl")), I.ris_to_entries(ris)[1:], "ris",
                                   resolve=True, fetch_arxiv=lambda a: wrong)
            check("import --resolve: arXiv answering for another identifier is refused", res[0][1] == "refused", res)
            reg2 = {"DOI": "10.5555/sub", "title": "Growth of <i>Imaginaria coli</i>", "subtitle": ["A Study"],
                    "author": [{"family": "Hoorst", "non-dropping-particle": "van", "given": "Lia"}],
                    "issued": {"date-parts": [[2012]]}, "page": "101-119", "container-title": "Real Journal",
                    "publisher": "Real Pub"}
            ok_bib = ("@article{sub1, title={Growth of Imaginaria coli}, author={van Hoorst, Lia}, year={2012}, "
                      "pages={101}, journal={Wrong Journal}, doi={10.5555/sub}}")
            res = S.import_entries(S.Ledger.load(os.path.join(d, "l11.jsonl")), I.bibtex_to_entries(ok_bib), "bibtex",
                                   resolve=True, fetch_doi=lambda doi: reg2)
            check("import --resolve R1 M7: a title without its subtitle, registry markup, a von name and a first page "
                  "only agree; a different journal is named", res[0][1] == "added" and "container" in res[0][2], res)
            led11 = S.Ledger.load(os.path.join(d, "l11.jsonl"))
            check("import --resolve R1 M7: the registry's full title, without markup, is written",
                  led11.entries["sub1"]["meta"]["title"] == "Growth of Imaginaria coli: A Study", led11.entries["sub1"])
            atom2 = atom.replace("<name>Ada Hartwell</name>", "<name>Juan de la Cruz</name></author><author>"
                                 "<name>Carl Smitt Jr.</name></author><author><name>Invented Collaboration</name>")
            ax_ris = ("TY  - RPRT\nAU  - de la Cruz, Juan\nAU  - Smitt, Carl, Jr.\nAU  - Invented Collaboration\n"
                      "TI  - Loop\nPY  - 2016\nUR  - https://arxiv.org/abs/1602.00001\nER  - \n")
            res = S.import_entries(S.Ledger.load(os.path.join(d, "l12.jsonl")), I.ris_to_entries(ax_ris), "ris",
                                   resolve=True, fetch_arxiv=lambda a: atom2)
            check("import --resolve R1 C4: arXiv names with particles, a suffix and a collaboration agree", res[0][1] == "added",
                  res)
            res = S.import_entries(S.Ledger.load(os.path.join(d, "l13.jsonl")), I.bibtex_to_entries(
                "@book{isb, title={Only ISBN}, year={2004}, isbn={978-0-306-40615-7}}"), "bibtex", resolve=True)
            check("import --resolve R1 M10: a record with nothing to look up says so", res[0][1] == "added"
                  and "nothing was looked up" in res[0][2], res)
            jr = ("@article{pj, title={Loop}, author={Hartwell, Ada}, year={2017}, journal={Physical Review Invented}, "
                  "volume={99}, pages={1--10}, eprint={1602.00001}, archivePrefix={arXiv}}")
            res = S.import_entries(S.Ledger.load(os.path.join(d, "l18.jsonl")), I.bibtex_to_entries(jr), "bibtex",
                                   resolve=True, fetch_arxiv=lambda a: atom)
            m18 = S.Ledger.load(os.path.join(d, "l18.jsonl")).entries["pj"]["meta"]
            check("import --resolve R2 M4/R3 M5: a journal article checked by its arXiv preprint keeps its journal and "
                  "year, and says the year was not checked (naming the preprint's)",
                  res[0][1] == "added" and m18["container"] == "Physical Review Invented" and m18["year"] == "2017"
                  and m18.get("type") == "article-journal" and "not checked" in res[0][2] and "2016" in res[0][2],
                  (res, m18))
            gn = ("@article{gq, title={Dryout margins}, author={Esterby, Anne and Vane, O. and Wick, Pia}, year={2015}, "
                  "doi={10.5555/esterby.2015}, journal={Heat Transfer Letters}}")
            res = S.import_entries(S.Ledger.load(os.path.join(d, "l19.jsonl")), I.bibtex_to_entries(gn), "bibtex",
                                   resolve=True, fetch_doi=lambda doi: reg)
            check("import --resolve R2 minor: a given name that differs ('Anne' and 'Lia') is named; initials are not",
                  res[0][1] == "added" and "given name of Esterby" in res[0][2] and "of Vane" not in res[0][2], res)
            regp = {**reg, "title": "Dryout margins: Part II"}
            pt = ("@article{pt, title={Dryout margins}, author={Esterby, Lia and Vane, Otto and Wick, Pia}, year={2015}, "
                  "volume={7}, doi={10.5555/esterby.2015}}")
            res = S.import_entries(S.Ledger.load(os.path.join(d, "l22.jsonl")), I.bibtex_to_entries(pt), "bibtex",
                                   resolve=True, fetch_doi=lambda doi: regp)
            check("import --resolve R3 C1: 'Dryout margins' against the registry's 'Dryout margins: Part II' is refused",
                  res[0][1] == "refused" and "title" in res[0][2], res)
            regs = {**reg, "title": "Dryout margins", "subtitle": ["A study"]}
            res = S.import_entries(S.Ledger.load(os.path.join(d, "l23.jsonl")), I.bibtex_to_entries(pt), "bibtex",
                                   resolve=True, fetch_doi=lambda doi: regs)
            check("import --resolve R3: a title the registry holds with a separate subtitle field agrees, and is named",
                  res[0][1] == "added" and "subtitle" in res[0][2], res)
            gb = ("@article{gb, title={Dryout margins}, author={Esterby, Lia B. and Vane, Otto and Wick, Pia}, year={2015}, "
                  "doi={10.5555/esterby.2015}}")
            res = S.import_entries(S.Ledger.load(os.path.join(d, "l24.jsonl")), I.bibtex_to_entries(gb), "bibtex",
                                   resolve=True, fetch_doi=lambda doi: reg)
            check("import --resolve R3 minor: 'Lia B.' and 'Lia' are not named as different given names",
                  res[0][1] == "added" and "given name" not in res[0][2], res)
            regc = {**regs, "type": "journal-article", "container-title": "Heat Transfer Letters", "publisher": "Real Pub"}
            L28 = os.path.join(d, "l28.jsonl")
            pt2 = pt.replace("@article{pt,", "@article{pt2,").replace("journal=", "journal=")
            res1 = S.import_entries(S.Ledger.load(L28), I.bibtex_to_entries(pt2), "bibtex", resolve=True,
                                    fetch_doi=lambda doi: regc)
            res2 = S.import_entries(S.Ledger.load(L28), I.bibtex_to_entries(pt2), "bibtex")
            check("import R4 M1: re-importing an export after a --resolve import is a duplicate (registry type, subtitle)",
                  res1[0][1] == "added" and res2[0][1] == "duplicate"
                  and S.Ledger.load(L28).entries["pt2"]["meta"]["type"] == "article-journal", (res1, res2))
            atom3 = atom.replace("<name>Ada Hartwell</name>", "<name>Maria Garcia Lopez</name>")
            gl = ("TY  - RPRT\nAU  - Garcia Lopez, Maria\nTI  - Loop\nPY  - 2016\nUR  - https://arxiv.org/abs/1602.00001\n"
                  "ER  - \n")
            L29 = os.path.join(d, "l29.jsonl")
            res = S.import_entries(S.Ledger.load(L29), I.ris_to_entries(gl), "ris", resolve=True,
                                   fetch_arxiv=lambda a: atom3)
            check("import --resolve R4 minor: an arXiv name agrees when the export's family name ends it; the export's "
                  "split is kept", res[0][1] == "added" and S.Ledger.load(L29).entries[res[0][0]]["meta"]["authors"][0]
                  == {"family": "Garcia Lopez", "given": "Maria"}, res)
            atom4 = atom.replace("<name>Ada Hartwell</name>", "<name>Maria Garcia Lopez</name>")
            for au, want in (("Lopez, Ana", "refused"), ("Lopez", "refused"), ("Garcia Lopez, M.", "added")):
                rec = I.ris_to_entries(f"TY  - RPRT\nAU  - {au}\nTI  - Loop\nPY  - 2016\nUR  - https://arxiv.org/abs/1602.00001\n"
                                       "ER  - \n")
                res = S.import_entries(S.Ledger.load(os.path.join(d, f"l31{len(au)}.jsonl")), rec, "ris", resolve=True,
                                       fetch_arxiv=lambda a: atom4)
                check(f"import --resolve R5 C1/C2: export author {au!r} against arXiv 'Maria Garcia Lopez' is {want}",
                      res[0][1] == want, res)
            part = ("@article{gp, title={Loop}, author={Garcia Lopez, Maria and others}, year={2016}, eprint={1602.00001}, "
                    "archivePrefix={arXiv}}")
            L32 = os.path.join(d, "l32.jsonl")
            res = S.import_entries(S.Ledger.load(L32), I.bibtex_to_entries(part), "bibtex", resolve=True,
                                   fetch_arxiv=lambda a: atom4)
            check("import --resolve R5 C3: a partial list checked against arXiv keeps the export's split, and says so",
                  res[0][1] == "added" and S.Ledger.load(L32).entries["gp"]["meta"]["authors"][0]
                  == {"family": "Garcia Lopez", "given": "Maria"} and "only some authors" in res[0][2], res)
            regx = {**reg, "title": "Flux Control: Part II", "type": "journal-article"}
            L33 = os.path.join(d, "l33.jsonl")
            fx = ("@article{fx, title={Flux Control: Part II}, author={Esterby, Lia and Vane, Otto and Wick, Pia}, "
                  "year={2015}, doi={10.5555/esterby.2015}}")
            S.import_entries(S.Ledger.load(L33), I.bibtex_to_entries(fx), "bibtex", resolve=True, fetch_doi=lambda doi: regx)
            res = S.import_entries(S.Ledger.load(L33), I.bibtex_to_entries(
                "@book{fluxbook, title={Flux}, publisher={Other House}, author={Esterby, Lia}, year={2015}, "
                "doi={10.5555/esterby.2015}}"), "bibtex")
            res2 = S.import_entries(S.Ledger.load(L33), I.bibtex_to_entries(fx.replace("year={2015},", "year={2015}, "
                                                                                       "journal={Added Journal},")), "bibtex")
            res3 = S.import_entries(S.Ledger.load(L33), I.bibtex_to_entries(fx), "bibtex")
            check("import R5 C4/M2: after --resolve a different record with the DOI is refused, a record gaining a journal "
                  "is refused, and only the same export record is a duplicate",
                  res[0][1] == "refused" and res2[0][1] == "refused" and res3[0][1] == "duplicate", (res, res2, res3))
            atom5 = atom.replace("<name>Ada Hartwell</name>", "<name>Ori Vale</name></author><author><name>M. Garcia Lopez</name>")
            S._fetch_arxiv = lambda a, timeout=20: atom5
            code, out, err = _cli(["sources", "add", "--ledger", os.path.join(d, "l36.jsonl"), "--key", "vale2018",
                                   "--arxiv", "1602.00001", "--resolve", "--author", "Vale, Ori"])
            check("add --arxiv --resolve R6 C1: a shorter typed author list is refused unless marked partial",
                  code == 2 and "authors" in err and not Path(d, "l36.jsonl").exists(), out + err)
            code, out, err = _cli(["sources", "add", "--ledger", os.path.join(d, "l36.jsonl"), "--key", "vale2018",
                                   "--arxiv", "1602.00001", "--resolve", "--author", "Vale, Ori", "--authors-partial"])
            e36 = S.Ledger.load(os.path.join(d, "l36.jsonl")).entries["vale2018"]["meta"]
            check("add --arxiv --resolve R6 C1: with --authors-partial the list is kept and marked partial",
                  code == 0 and e36.get("authors_partial") is True, (out + err, e36))
            check("import R6 minor: arXiv initials agree with the export's full given name",
                  S.arxiv_names_agree([{"family": "Garcia Lopez", "given": "Maria"}, {"family": "Vale", "given": "Ori"}],
                                      [S.arxiv_name("M. Garcia Lopez"), S.arxiv_name("Ori Vale")])
                  and not S.arxiv_names_agree([{"family": "Garcia Lopez", "given": "Ana"}], [S.arxiv_name("M. Garcia Lopez")]))
            for n_, jf in enumerate(("journal={arXiv preprint arXiv:1602.00001}", "journal={arXiv:1602.00001}",
                                     "journal={CoRR}, volume={abs/1602.00001}", "journal={arXiv e-prints}, eprint={1602.00001}")):
                rec = I.bibtex_to_entries("@article{p7, title={Loop}, author={Hartwell, Ada}, year={2019}, " + jf + "}")
                res = S.import_entries(S.Ledger.load(os.path.join(d, f"l37_{n_}.jsonl")), rec, "bibtex", resolve=True,
                                       fetch_arxiv=lambda a: atom)
                check(f"import --resolve R7 C1: a preprint written as {jf.split(',')[0]!r} has its year checked (2019 vs 2016)",
                      res[0][1] == "refused" and "year" in res[0][2], res)
            rec = I.bibtex_to_entries("@misc{na, title={Loop}, year={2016}, eprint={1602.00001}, archivePrefix={arXiv}}")
            L38 = os.path.join(d, "l38.jsonl")
            res = S.import_entries(S.Ledger.load(L38), rec, "bibtex", resolve=True, fetch_arxiv=lambda a: atom4)
            check("import --resolve R7 C2: a record with no authors does not get arXiv's names split by guess; it says so",
                  res[0][1] == "added" and not S.Ledger.load(L38).entries["na"]["meta"].get("authors")
                  and "Maria Garcia Lopez" in res[0][2], res)
            check("import R7 minor: an export may leave out arXiv's suffix",
                  S.arxiv_names_agree([{"family": "Smith", "given": "Ann"}], [S.arxiv_name("A. Smith Jr.")])
                  and not S.arxiv_names_agree([{"family": "Smith", "given": "Ann", "suffix": "Sr."}],
                                              [S.arxiv_name("A. Smith Jr.")]))
            S._fetch_arxiv = lambda a, timeout=20: atom4
            code, out, err = _cli(["sources", "add", "--ledger", os.path.join(d, "l34.jsonl"), "--key", "gl",
                                   "--arxiv", "1602.00001", "--resolve", "--author", "Garcia Lopez, Maria",
                                   "--container", "Journal of Invented Studies", "--year", "2017"])
            e34 = S.Ledger.load(os.path.join(d, "l34.jsonl")).entries.get("gl", {}).get("meta", {})
            check("add --arxiv --resolve R5 C7/M1: a typed journal article keeps its journal and year and the typed split name",
                  code == 0 and e34.get("year") == "2017" and e34.get("container") == "Journal of Invented Studies"
                  and "publisher" not in e34 and e34["authors"] == [{"family": "Garcia Lopez", "given": "Maria"}], out + err)
            S._fetch_arxiv = lambda a, timeout=20: atom
            for n_, cont in enumerate(("CoRR", "arXiv e-prints", "arXiv preprint arXiv:1602.00001", "CoRR abs/1602.00001")):
                code, out, err = _cli(["sources", "add", "--ledger", os.path.join(d, f"l39_{n_}.jsonl"), "--key", "h19",
                                       "--arxiv", "1602.00001", "--resolve", "--author", "Hartwell, Ada",
                                       "--container", cont, "--year", "2019"])
                check(f"add --arxiv --resolve R8 C1: a typed preprint container {cont!r} has its year checked (2019 vs 2016)",
                      code == 2 and "year" in err and not Path(d, f"l39_{n_}.jsonl").exists(), out + err)
            for n_, jf in enumerate(("journal={Computing Research Repository (CoRR)}", "journal={Preprint arXiv:1602.00001}",
                                     "journal={e-print arXiv:1602.00001}")):
                rec = I.bibtex_to_entries("@article{p8, title={Loop}, author={Hartwell, Ada}, year={2019}, eprint={1602.00001}, "
                                          "archivePrefix={arXiv}, " + jf + "}")
                res = S.import_entries(S.Ledger.load(os.path.join(d, f"l40_{n_}.jsonl")), rec, "bibtex", resolve=True,
                                       fetch_arxiv=lambda a: atom)
                check(f"import --resolve R8 minor: {jf!r} is read as the preprint and its year checked",
                      res[0][1] == "refused" and "year" in res[0][2], res)
            dblp = ("@article{DBLP:journals/corr/abs-1602-00001, author={Tobias Renn 0002 and Ada Hartwell}, title={Wet Walls}, "
                    "journal={CoRR}, volume={abs/1602.00001}, year={2016}}")
            rec = I.bibtex_to_entries(dblp)
            check("import R8 C2: DBLP's homonym number is not read as a family name, and a note says it was left out",
                  rec[0]["meta"]["authors"][0] == {"family": "Renn", "given": "Tobias"}
                  and any("0002" in n for n in rec[0]["notes"]), rec)
            rr = I.ris_to_entries("TY  - JOUR\nAU  - Renn 0002, Tobias\nTI  - Wet Walls\nPY  - 2016\nER  - \n")
            check("import R8 C2: the same in RIS ('Renn 0002, Tobias')",
                  rr[0]["meta"]["authors"][0] == {"family": "Renn", "given": "Tobias"}
                  and any("0002" in n for n in rr[0]["notes"]), rr)
            check("import R8 C2: braced organisation names keep their numbers",
                  I.bibtex_to_entries("@misc{g, author={{Group 2020}}, title={T}, year={2020}}")[0]["meta"]["authors"][0]
                  == {"family": "Group 2020", "given": ""})
            base = ("@article{sm, title={Damp Rooms}, author={%s}, journal={Invented Letters}, volume={3}, pages={1-9}, "
                    "year={2010}}")
            for first, again, want in (("Smith, John", "Smith, Jane", "refused"), ("Smith, John", "Smith, John Q.", "refused"),
                                       ("Smith", "Smith, John", "refused"), ("Smith, J.", "Smith, John", "refused"),
                                       ("Smith, John", "Smith, Jr., John", "refused"), ("Smith, John", "Smith, J.", "duplicate"),
                                       ("Smith, John Quincy", "Smith, J. Q.", "duplicate"), ("Smith, John", "Smith, John", "duplicate")):
                Lm = os.path.join(d, f"l41_{abs(hash((first, again))) % 10**8}.jsonl")
                S.import_entries(S.Ledger.load(Lm), I.bibtex_to_entries(base % first), "bibtex")
                res = S.import_entries(S.Ledger.load(Lm), I.bibtex_to_entries((base % again).replace("{sm,", "{sm2,")),
                                       "bibtex")
                check(f"import R8 M1: entry {first!r}, re-import {again!r} is {want}", res[0][1] == want
                      and (want == "duplicate" or "authors" in res[0][2]), res)
            Lm = os.path.join(d, "l42.jsonl")
            S.import_entries(S.Ledger.load(Lm), I.bibtex_to_entries(base % "Smith, John"), "bibtex")
            res = S.import_entries(S.Ledger.load(Lm), I.bibtex_to_entries(
                (base % "Smith, Jane").replace("{sm,", "{sm3,").replace("year={2010}", "year={2010}, doi={10.5555/sm.2010}")),
                "bibtex")
            res0 = S.import_entries(S.Ledger.load(os.path.join(d, "l43.jsonl")), I.bibtex_to_entries(
                (base % "Smith, John").replace("year={2010}", "year={2010}, doi={10.5555/sm.2010}")), "bibtex")
            res2 = S.import_entries(S.Ledger.load(os.path.join(d, "l43.jsonl")), I.bibtex_to_entries(
                (base % "Smith, Jane").replace("{sm,", "{sm4,").replace("year={2010}", "year={2010}, doi={10.5555/sm.2010}")),
                "bibtex")
            check("import R8 M1: with a shared DOI, John then Jane is refused", res2[0][1] == "refused"
                  and "authors" in res2[0][2], (res0, res2))
            regp = {**reg, "page": "101", "author": reg["author"]}
            pg = ("@article{pg, title={Dryout margins}, author={Esterby, Lia and Vane, Otto and Wick, Pia}, year={2015}, "
                  "journal={Heat Transfer Letters}, volume={7}, pages={101-119}, doi={10.5555/esterby.2015}}")
            res = S.import_entries(S.Ledger.load(os.path.join(d, "l44.jsonl")), I.bibtex_to_entries(pg), "bibtex",
                                   resolve=True, fetch_doi=lambda doi: regp)
            check("import --resolve R8 minor: a registry first page keeps the export's range, with a note",
                  res[0][1] == "added" and S.Ledger.load(os.path.join(d, "l44.jsonl")).entries["pg"]["meta"]["pages"]
                  == "101-119" and "last page was not checked" in res[0][2], res)
            e44 = S.Ledger.load(os.path.join(d, "l44.jsonl")).entries["pg"]
            check("import --resolve R9 minor: a kept page range is marked as from the export, so a build warns about it",
                  "pages" in e44["meta_typed"] and any("pages" in w for w in __import__("candor.citestyles", fromlist=["x"]).warnings_for(
                      S.Ledger.load(os.path.join(d, "l44.jsonl")), ["pg"])), e44)
            check("import R9 C1: journals whose names hold 'Corr.', 'print' or 'Arxiv' are not taken for the preprint",
                  not any(S._preprint_container(j) for j in ("J. Corr. Sci.", "CORR", "The Print Collector's Newsletter",
                                                               "Science Printing", "Journal of Life Prints",
                                                               "Arxiv Studies in History")))
            check("import R9 C1: the forms exports write for the preprint still are",
                  all(S._preprint_container(j) for j in ("CoRR", "CoRR abs/1602.00001", "arXiv:1602.00001v2",
                                                           "arXiv:hep-th/9901001", "arXiv.org e-Print Archive",
                                                           "eprint arXiv:1602.00001", "arXiv [physics.flu-dyn]")))
            rec = I.bibtex_to_entries("@article{jc, title={Loop}, author={Hartwell, Ada}, year={2016}, journal={J. Corr. Sci.}, "
                                      "volume={3}, pages={1--9}, eprint={1602.00001}, archivePrefix={arXiv}}")
            L45 = os.path.join(d, "l45.jsonl")
            res = S.import_entries(S.Ledger.load(L45), rec, "bibtex", resolve=True, fetch_arxiv=lambda a: atom)
            m45 = S.Ledger.load(L45).entries.get("jc", {}).get("meta", {})
            check("import --resolve R9 C1: a journal named 'J. Corr. Sci.' keeps its journal, checked for title and authors only",
                  res[0][1] == "added" and m45.get("container") == "J. Corr. Sci." and m45.get("publisher") != "arXiv"
                  and "title and authors only" in res[0][2], (res, m45))
            rr = I.ris_to_entries("TY  - RPRT\nAU  - Horizon 2020\nAU  - Vision 2030 Office\nTI  - Plan\nPY  - 2014\nER  - \n")
            check("import R9 C2: a year at the end of an organisation's name is kept (only DBLP's 0001-style numbers go)",
                  [a["family"] for a in rr[0]["meta"]["authors"]] == ["Horizon 2020", "Vision 2030 Office"]
                  and not rr[0]["notes"], rr)
            base9 = ("@article{z9, title={Wet Rooms}, author={%s}, journal={Invented Letters}, volume={3}, pages={1-9}, "
                     "year={2011}}")
            for first, again in (("Zhang, Xiao-Ming", "Zhang, Xiaoming"), ("Zhang, Xiaoming", "Zhang, Xiao-Ming"),
                                 ("LUND, ERIC and MOSS, LEE", "LUND, ERIC and MOSS, LEE")):
                Lz = os.path.join(d, f"l46_{abs(hash((first, again))) % 10**8}.jsonl")
                S.import_entries(S.Ledger.load(Lz), I.bibtex_to_entries(base9 % first), "bibtex")
                res = S.import_entries(S.Ledger.load(Lz), I.bibtex_to_entries((base9 % again).replace("{z9,", "{z9b,")), "bibtex")
                check(f"import R9 M1/minor: entry {first!r}, re-import {again!r} is a duplicate", res[0][1] == "duplicate", res)
            Lz = os.path.join(d, "l47.jsonl")
            S.import_entries(S.Ledger.load(Lz), I.bibtex_to_entries(base9 % "Lund, Jr., Eric"), "bibtex")
            res = S.import_entries(S.Ledger.load(Lz), I.ris_to_entries(
                "TY  - JOUR\nAU  - Lund, Eric Jr.\nTI  - Wet Rooms\nT2  - Invented Letters\nVL  - 3\nSP  - 1\nEP  - 9\n"
                "PY  - 2011\nER  - \n"), "ris")
            check("import R9 minor: RIS 'Lund, Eric Jr.' is the same person as 'Lund, Jr., Eric'", res[0][1] == "duplicate", res)
            for n_, jf in enumerate(("journal={arXiv:1602.00001 [cs]}", "journal={arXiv:1602.00001 [cs.LG]}",
                                     "journal={arXiv preprint arXiv:1602.00001 [cs.LG]}",
                                     "journal={corr}, volume={abs/1602.00001}")):
                rec = I.bibtex_to_entries("@article{p10, title={Loop}, author={Hartwell, Ada}, year={2019}, " + jf + "}")
                res = S.import_entries(S.Ledger.load(os.path.join(d, f"l48_{n_}.jsonl")), rec, "bibtex", resolve=True,
                                       fetch_arxiv=lambda a: atom)
                check(f"import --resolve R10 C1: {jf!r} is the preprint and its year is checked (2019 vs 2016)",
                      res[0][1] == "refused" and "year" in res[0][2], res)
            S._fetch_arxiv = lambda a, timeout=20: atom
            code, out, err = _cli(["sources", "add", "--ledger", os.path.join(d, "l49.jsonl"), "--key", "h10",
                                   "--arxiv", "1602.00001", "--resolve", "--author", "Hartwell, Ada",
                                   "--container", "arXiv:1602.00001 [cs]", "--year", "2019"])
            check("add --arxiv --resolve R10 C1: a typed 'arXiv:ID [cs]' container has its year checked",
                  code == 2 and "year" in err and not Path(d, "l49.jsonl").exists(), out + err)
            for first, again in (("Ng, Jo", "Ng, J. O."), ("Ng, J. O.", "Ng, Jo"), ("Ng, Ed", "Ng, E. D."),
                                 ("Ng, Li", "Ng, L. I.")):
                Lz = os.path.join(d, f"l50_{abs(hash((first, again))) % 10**8}.jsonl")
                S.import_entries(S.Ledger.load(Lz), I.bibtex_to_entries(base9 % first), "bibtex")
                res = S.import_entries(S.Ledger.load(Lz), I.bibtex_to_entries((base9 % again).replace("{z9,", "{z9b,")), "bibtex")
                check(f"import R10 minor: entry {first!r}, re-import {again!r} is refused (initials are not joined)",
                      res[0][1] == "refused" and "authors" in res[0][2], res)
            check("import R10 minor: 'Studio 0451' and 'Ann Vale 0000' keep their numbers; DBLP forms still lose theirs",
                  I.drop_homonym("Studio 0451")[1] == "" and I.drop_homonym("Ann Vale 0000")[1] == ""
                  and I.drop_homonym("Renn 0002, Tobias")[1] == "0002" and I.drop_homonym("Tobias Renn 0012")[1] == "0012")
            code, out, err = _cli(["sources", "add", "--ledger", os.path.join(d, "l8.jsonl"), "--key", "hart16",
                                   "--arxiv", "1602.00001", "--resolve"])
            e = S.Ledger.load(os.path.join(d, "l8.jsonl")).entries.get("hart16", {})
            check("add --arxiv --resolve reads arXiv's metadata", code == 0 and e.get("meta", {}).get("title") == "Loop"
                  and e.get("meta_source") == "registry (arxiv.org)", out + err)
        finally:
            S._fetch_csl, S._fetch_arxiv, urllib.request.urlopen = orig


def test_keys():
    """Signing keys made, rotated and used by Candor itself (candor/keys.py), and the ledger's
    signatures by more than one signer (candor/signing.py). Names and titles are invented."""
    try:
        import cryptography  # noqa: F401
    except ImportError:
        print("cryptography not installed: skipping the signing-key tests")
        return
    import datetime as _dt
    from candor import keys as K, signing as G
    with tempfile.TemporaryDirectory() as d:
        bb, cd = os.path.join(d, "bb"), os.path.join(d, "cd")
        os.mkdir(bb, 0o700); os.mkdir(cd, 0o700)
        K.init(bb, "blindbroker"); K.init(cd, "candor")
        check("keys: init makes a keyring and one private key, both private to the owner",
              sorted(os.listdir(bb)) == ["current.key", "keyring.json", "lock"]
              and (os.stat(os.path.join(bb, "current.key")).st_mode & 0o777) == 0o600)
        open_dir = os.path.join(d, "open")
        os.mkdir(open_dir, 0o755)
        try:
            K.init(open_dir, "x"); ok = False
        except K.KeyError_ as e:
            ok = "chmod 700" in str(e)
        check("keys: a key folder other accounts can reach is refused", ok)
        try:
            K.init(bb, "blindbroker"); ok = False
        except K.KeyError_:
            ok = True
        check("keys: init will not overwrite an existing key", ok)
        L = os.path.join(d, "l.jsonl")
        led = S.Ledger.load(L)
        led.add(S.clean_entry({"key": "vale01", "meta": {"title": "Invented Paper", "authors": [{"family": "Vale"}],
                                                          "year": "2001"}}))
        run = lambda dd: [sys.executable, "-c", "import sys,json; from candor import keys as K; "
                          f"print(json.dumps(K.sign({dd!r}, sys.stdin.read().split())))"]
        G.sign_ledger(S.Ledger.load(L), [run(bb), run(cd)])
        rings = {"blindbroker": K.load_keyring(os.path.join(bb, "keyring.json")),
                 "candor": K.load_keyring(os.path.join(cd, "keyring.json"))}
        signed, probs = G.check_signatures(S.Ledger.load(L), rings)
        check("signing: a ledger signed by both signers verifies through its last line", signed == 1 and not probs,
              (signed, probs))
        led = S.Ledger.load(L)
        led.add(S.clean_entry({"key": "vale02", "meta": {"title": "Second Invented", "authors": [{"family": "Vale"}],
                                                          "year": "2002"}}))
        signed, probs = G.check_signatures(S.Ledger.load(L), rings)
        check("signing: a line added after signing is not signed", signed == 1 and S.Ledger.load(L).lines == 2)
        G.sign_ledger(S.Ledger.load(L), [run(bb)])
        signed, probs = G.check_signatures(S.Ledger.load(L), rings)
        check("signing: one signer alone does not sign a line when both are required", signed == 1, signed)
        signed1, _ = G.check_signatures(S.Ledger.load(L), {"blindbroker": rings["blindbroker"]})
        check("signing: with one signer required, that signer's signature is enough", signed1 == 2, signed1)
        # rotation
        rec = K.rotate(bb)
        others = [x for x in os.listdir(bb) if x.endswith(".key") and x != "current.key"]
        ring2 = K.load_keyring(os.path.join(bb, "keyring.json"))
        check("keys: rotation adds key 2, made after key 1, and leaves one private key", rec["kid"] == 2 and not others
              and ring2["keys"][1]["created"] > ring2["keys"][0]["created"] and len(ring2["keys"]) == 2)
        rings["blindbroker"] = ring2
        signed, probs = G.check_signatures(S.Ledger.load(L), rings)
        check("keys: signatures by a retired key still verify with the keyring", not probs, probs)
        G.sign_ledger(S.Ledger.load(L), [run(bb), run(cd)])
        signed, probs = G.check_signatures(S.Ledger.load(L), rings)
        check("keys: after rotation both signers sign the whole ledger", signed == 2 and not probs, (signed, probs))
        check("keys: rotate --if-older-than skips a young key", K.rotate(bb, if_older_than_days=30) is None)
        # a keyring whose key is swapped, or whose hand-over is forged, is refused
        import json as _j
        rp = os.path.join(d, "ring_bad.json")
        bad = _j.loads(open(os.path.join(bb, "keyring.json")).read())
        bad["keys"][1]["pub"] = bad["keys"][0]["pub"]
        open(rp, "w").write(_j.dumps(bad))
        try:
            K.load_keyring(rp); ok = False
        except K.KeyError_ as e:
            ok = "hand-over" in str(e)
        check("keys: a keyring with a swapped public key is refused", ok)
        # a signature by a key that is not the signer's
        stranger = os.path.join(d, "st"); os.mkdir(stranger, 0o700); K.init(stranger, "blindbroker")
        G.sign_ledger(S.Ledger.load(L), [run(stranger)])
        signed, probs = G.check_signatures(S.Ledger.load(L), rings)
        check("signing: a signature by another key in the signer's name is reported", any(
              "does not verify" in p or "after it was retired" in p for p in probs), probs)
        # a signed line changed afterwards
        L2 = os.path.join(d, "l2.jsonl")
        led = S.Ledger.load(L2)
        led.add(S.clean_entry({"key": "a1", "meta": {"title": "Invented A", "authors": [{"family": "Ark"}], "year": "1999"}}))
        led.add(S.clean_entry({"key": "a2", "meta": {"title": "Invented B", "authors": [{"family": "Ark"}], "year": "1998"}}))
        G.sign_ledger(S.Ledger.load(L2), [run(cd)])
        txt = open(L2).read().replace("Invented A", "Invented Z")
        open(L2, "w").write(txt)
        led2 = S.Ledger.load(L2, strict=False)
        signed, probs = G.check_signatures(led2, {"candor": rings["candor"]})
        check("signing: a signed ledger changed afterwards is reported", probs and signed < 2, (signed, probs))
        try:
            G.sign_ledger(led2, [run(cd)]); ok = False
        except K.KeyError_:
            ok = True
        check("signing: a ledger with problems is not signed", ok)
        try:
            G.sign_ledger(S.Ledger.load(L), [run(cd), run(cd)]); ok = False
        except K.KeyError_ as e:
            ok = "once" in str(e)
        check("signing: the same signer given twice is refused", ok)
        fake = lambda out: (lambda cmd, **kw: type("R", (), {"returncode": 0, "stdout": out, "stderr": ""})())
        dg = G.ledger_digest(S.Ledger.load(L).lines, S.Ledger.load(L).head)
        for out in (_j.dumps([{"signer": "candor", "kid": 1, "digest": dg, "sig": "zz", "signed_utc": "2026-01-01T00:00:00Z"}]),
                    _j.dumps([{"signer": "candor", "kid": True, "digest": dg, "sig": "ab" * 64,
                               "signed_utc": "2026-01-01T00:00:00Z"}]),
                    _j.dumps([{"signer": "candor", "kid": 1, "digest": dg, "sig": "ab" * 64}]),
                    _j.dumps([{"signer": "Candor!", "kid": 1, "digest": dg, "sig": "ab" * 64,
                               "signed_utc": "2026-01-01T00:00:00Z"}])):
            n0 = len(open(G.sigs_path(L)).read().splitlines())
            try:
                G.sign_ledger(S.Ledger.load(L), [["x"]], run=fake(out)); ok = False
            except K.KeyError_:
                ok = len(open(G.sigs_path(L)).read().splitlines()) == n0
            check("signing: a malformed record from a signer command is refused and nothing written", ok, out[:60])
        # sign accepts digests only
        for junk in (["not hex"], ["A" * 64], [], ["ab" * 31]):
            try:
                K.sign(cd, junk); ok = False
            except K.KeyError_:
                ok = True
            check(f"keys: sign refuses {junk!r}", ok)
        # rotation when due, by sign itself
        real_now = K._now
        try:
            K._now = lambda: real_now() + _dt.timedelta(days=31)
            out = K.sign(cd, ["ab" * 32])
        finally:
            K._now = real_now
        check("keys: sign rotates first when the key is older than max_age_days", out[0]["kid"] == 2
              and K.status(cd)["current_kid"] == 2)
        # a rotation cut off before the keyring named the new key: the stray new key is destroyed
        from cryptography.hazmat.primitives.asymmetric import ed25519
        stray = os.path.join(cd, "next.key")
        with open(stray, "wb") as fh:
            fh.write(K._priv_bytes(ed25519.Ed25519PrivateKey.generate()))
        out = K.sign(cd, ["cd" * 32])
        check("keys: a stray next.key from a cut-off rotation is destroyed and the current key kept",
              not os.path.exists(stray) and out[0]["kid"] == 2)
        # a damaged next.key, and a link in its place
        with open(stray, "wb") as fh:
            fh.write(b"short")
        out = K.sign(cd, ["cd" * 32])
        check("keys: a damaged next.key is destroyed and the current key kept", not os.path.exists(stray)
              and out[0]["kid"] == 2)
        os.symlink(os.path.join(d, "elsewhere"), stray)
        try:
            K.sign(cd, ["cd" * 32]); ok = False
        except K.KeyError_ as e:
            ok = "not a plain file" in str(e) and not os.path.exists(os.path.join(d, "elsewhere"))
        os.unlink(stray)
        check("keys: a link in place of next.key is refused, not followed", ok)
        # a stolen key cannot sign after its retirement, and a backdated signature is the stated limit
        th = os.path.join(d, "th"); os.mkdir(th, 0o700); K.init(th, "thief")
        stolen = ed25519.Ed25519PrivateKey.from_private_bytes(open(os.path.join(th, "current.key"), "rb").read())
        K.rotate(th)
        tring = K.load_keyring(os.path.join(th, "keyring.json"))
        def forged(t):
            body = K._sig_body("thief", 1, "ef" * 32, t)
            return {"signer": "thief", "kid": 1, "digest": "ef" * 32, "signed_utc": t, "sig": stolen.sign(body).hex()}
        later = K._iso(K._parse(tring["keys"][1]["created"]) + _dt.timedelta(days=2))
        check("keys: a retired key's signature dated after its retirement is refused",
              "after it was retired" in (K.verify(tring, forged(later)) or ""), K.verify(tring, forged(later)))
        check("keys: a retired key's signature dated before its retirement verifies (the documented limit)",
              K.verify(tring, forged(tring["keys"][0]["created"])) is None)
        too_early = K._iso(K._parse(tring["keys"][0]["created"]) - _dt.timedelta(days=1))
        check("keys: a signature dated before its key was made is refused", K.verify(tring, forged(too_early)) is not None)
        # concurrent rotations take turns and lose no key
        import threading
        cc = os.path.join(d, "cc"); os.mkdir(cc, 0o700); K.init(cc, "conc")
        errs = []
        def rot():
            try:
                K.rotate(cc)
            except Exception as ex:      # noqa: BLE001
                errs.append(ex)
        ts = [threading.Thread(target=rot) for _ in range(8)]
        [t.start() for t in ts]; [t.join() for t in ts]
        cring = K.load_keyring(os.path.join(cc, "keyring.json"))
        cur = ed25519.Ed25519PrivateKey.from_private_bytes(open(os.path.join(cc, "current.key"), "rb").read())
        check("keys: eight rotations at once give nine keys and a current key that matches the keyring",
              not errs and len(cring["keys"]) == 9 and K._pub_hex(cur) == cring["keys"][-1]["pub"]
              and not os.path.exists(os.path.join(cc, "next.key")), (errs, len(cring["keys"])))
        # a keyring whose max_age_days is changed outside the signed hand-over is refused
        mp = os.path.join(d, "ring_mad.json")
        bad = _j.loads(open(os.path.join(cd, "keyring.json")).read())
        bad["max_age_days"] = 3650
        open(mp, "w").write(_j.dumps(bad))
        try:
            K.load_keyring(mp); ok = False
        except K.KeyError_ as e:
            ok = "max_age_days" in str(e)
        check("keys: a keyring's max_age_days changed outside the hand-over is refused", ok)
        # CLI
        code, o, e = _cli(["keys", "status", "--dir", bb])
        check("keys CLI: status prints the current key", code == 0 and '"current_kid": 2' in o, o + e)
        code, o, e = _cli(["sources", "verify", "--ledger", L, "--keyring", os.path.join(bb, "keyring.json"),
                           "--keyring", os.path.join(cd, "keyring.json"), "--require-signed"])
        check("sources verify --keyring: reports the stranger's signature and fails", code != 0
              and ("does not verify" in o or "after it was retired" in o), o + e)
        bk, ck = os.path.join(bb, "keyring.json"), os.path.join(cd, "keyring.json")
        code, o, e = _cli(["sources", "verify", "--ledger", L, "--require-signed"])
        check("sources verify: --require-signed without --keyring is an error", code != 0 and "--keyring" in o + e, o + e)
        code, o, e = _cli(["sources", "verify", "--ledger", L, "--keyring", bk, "--keyring", bk])
        check("sources verify: the same signer's keyring twice is an error", code != 0 and "give each signer once" in o + e,
              o + e)
        fb, fc = K.status(bb)["first_pub"], K.status(cd)["first_pub"]
        L3 = os.path.join(d, "l3.jsonl")
        led = S.Ledger.load(L3)
        led.add(S.clean_entry({"key": "b1", "meta": {"title": "Invented C", "authors": [{"family": "Bay"}], "year": "1997"}}))
        G.sign_ledger(S.Ledger.load(L3), [run(bb), run(cd)])
        code, o, e = _cli(["sources", "verify", "--ledger", L3, "--keyring", bk, "--keyring", ck, "--require-signed",
                           "--pin", K.status(bb)["pin"], "--pin", K.status(cd)["pin"]])
        check("sources verify: both signers, pinned, verify a signed ledger", code == 0 and "lines 1 to 1" in o, o + e)
        code, o, e = _cli(["sources", "verify", "--ledger", L3, "--keyring", bk, "--keyring", ck,
                           "--pin", K.status(bb)["pin"]])
        check("sources verify: a signer left unpinned is named in a note", code == 0 and "no --pin for candor" in o, o + e)
        code, o, e = _cli(["sources", "verify", "--ledger", L3, "--keyring", bk, "--keyring", ck, "--require-signed",
                           "--pin", f"blindbroker={fc}", "--pin", f"candor={fc}"])
        check("sources verify: a keyring that does not start with the pinned key counts for nothing", code != 0
              and "not the pinned one" in o, o + e)
        h1 = S.Ledger.load(L3).head
        led = S.Ledger.load(L3)
        led.add(S.clean_entry({"key": "b2", "meta": {"title": "Invented D", "authors": [{"family": "Bay"}], "year": "1996"}}))
        code, o, e = _cli(["sources", "verify", "--ledger", L3, "--keyring", bk, "--keyring", ck, "--anchor", f"1:{h1}"])
        check("sources verify: an anchor the ledger still holds passes", code == 0, o + e)
        code, o, e = _cli(["sources", "verify", "--ledger", L3, "--keyring", bk, "--keyring", ck, "--anchor", f"3:{h1}"])
        check("sources verify: an anchor beyond the ledger (cut back) is reported", code != 0 and "anchor" in o, o + e)
        code, o, e = _cli(["sources", "verify", "--ledger", L3, "--keyring", bk, "--anchor", "\u00b2:" + h1])
        check("sources verify: a non-ASCII digit in --anchor is an error, not a crash", code == 2, o + e)
        code, o, e = _cli(["sources", "sign", "--ledger", L3, "--signer-cmd", ""])
        check("sources sign: an empty --signer-cmd is an error, not a crash", code == 2, o + e)
        code, o, e = _cli(["sources", "sign", "--ledger", L3, "--signer-cmd",
                           sys.executable + " -c 'import sys;sys.stdout.buffer.write(bytes([255,254]))'"])
        check("sources sign: a signer printing non-UTF-8 is an error, not a crash", code == 2, o + e)
        with open(G.sigs_path(L3), "a") as fh:
            fh.write(_j.dumps({"lines": 1, "head": h1, "signer": ["blindbroker"]}) + "\n")
        code, o, e = _cli(["sources", "verify", "--ledger", L3, "--keyring", bk, "--keyring", ck])
        check("sources verify: a .sigs record whose signer is not a name is reported, not a crash",
              code == 1 and "not a signature record" in o, o + e)
        deep = os.path.join(d, "deep.json")
        open(deep, "w").write("[" * 100000 + "]" * 100000)
        code, o, e = _cli(["sources", "verify", "--ledger", L3, "--keyring", deep])
        check("sources verify: a deeply nested keyring is an error, not a crash", code == 2, (o + e)[-200:])
        # a keyring cut back to an old key passes a first-key pin but not a pin of a later key
        cutp = os.path.join(d, "cut.json")
        full = _j.loads(open(bk).read())
        cut = dict(full, keys=full["keys"][:1], max_age_days=full["keys"][0]["max_age_days"])
        open(cutp, "w").write(_j.dumps(cut))
        cring = K.load_keyring(cutp)
        _, pr = G.check_signatures(S.Ledger.load(L3), {"blindbroker": cring}, pins={"blindbroker": [fb]})
        st = K.status(bb)
        _, pr2 = G.check_signatures(S.Ledger.load(L3), {"blindbroker": cring},
                                    pins={"blindbroker": [fb, (st["current_kid"], st["prefix_hash"])]})
        check("signing: a cut-back keyring is caught by a prefix pin", any("pinned history" in p
              for p in pr2) and not any("pinned" in p for p in pr), (pr, pr2))
        # a keyring forked from a stolen older key: the later key's record re-dated and re-signed by the thief
        fk = os.path.join(d, "fk"); os.mkdir(fk, 0o700); K.init(fk, "forky")
        K.rotate(fk)
        k2 = ed25519.Ed25519PrivateKey.from_private_bytes(open(os.path.join(fk, "current.key"), "rb").read())
        K.rotate(fk)
        real = K.load_keyring(os.path.join(fk, "keyring.json"))
        fst = K.status(fk)
        forged_ring = _j.loads(_j.dumps(real))
        forged_ring["keys"][2]["created"] = "2099-01-01T00:00:00Z"
        forged_ring["keys"][2]["handover"] = k2.sign(K._handover_body(forged_ring["keys"][2])).hex()
        fp = os.path.join(d, "forked.json"); open(fp, "w").write(_j.dumps(forged_ring))
        fring = K.load_keyring(fp)
        t = "2098-01-01T00:00:00Z"
        late = {"signer": "forky", "kid": 2, "digest": "aa" * 32, "signed_utc": t,
                "sig": k2.sign(K._sig_body("forky", 2, "aa" * 32, t)).hex()}
        check("keys: the forked keyring makes a late stolen-key signature verify (what pins must catch)",
              K.verify(fring, late) is None and K.verify(real, late) is not None)
        L4 = os.path.join(d, "l4.jsonl")
        led = S.Ledger.load(L4)
        led.add(S.clean_entry({"key": "c1", "meta": {"title": "Invented E", "authors": [{"family": "Corvin"}],
                                                     "year": "1995"}}))
        dg4 = G.ledger_digest(1, S.Ledger.load(L4).head)
        with open(G.sigs_path(L4), "w") as fh:
            fh.write(_j.dumps({"lines": 1, "head": S.Ledger.load(L4).head, "digest": dg4, "signer": "forky",
                               "kid": 2, "signed_utc": t,
                               "sig": k2.sign(K._sig_body("forky", 2, dg4, t)).hex()}) + "\n")
        sg, pr3 = G.check_signatures(S.Ledger.load(L4), {"forky": fring},
                                     pins={"forky": [fst["first_pub"], (fst["current_kid"], fst["prefix_hash"])]})
        check("signing: a keyring forked and re-dated with a stolen older key fails the prefix pin",
              sg == 0 and any("pinned history" in p for p in pr3), (sg, pr3))
        sg, pr5 = G.check_signatures(S.Ledger.load(L4), {"forky": fring}, pins={"forky": None})
        check("signing: a pin that is not a list is a problem, not a crash", sg == 0 and pr5, pr5)
        # the documented limit: a pin at key 2 does not fix key 2's own retirement
        p2 = [fst["first_pub"], (2, K.prefix_hash(real, 2))]
        sg, pr6 = G.check_signatures(S.Ledger.load(L4), {"forky": fring}, pins={"forky": p2})
        check("signing: a pin at the stolen key itself does not catch the re-dated next key (documented limit)",
              sg == 1 and not pr6, (sg, pr6))
        sg, pr4 = G.check_signatures(S.Ledger.load(L4), {"forky": fring}, pins={"forky": []})
        check("signing: an empty pin is a problem, not a crash", sg == 0 and any("empty or malformed pin" in p for p in pr4), pr4)
        code, o, e = _cli(["sources", "sign", "--ledger", L3, "--signer-cmd", "'abc"])
        check("sources sign: an unclosed quote in --signer-cmd is an error, not a crash", code == 2, o + e)
        with open(G.sigs_path(L4), "a") as fh:
            fh.write("[" * 100000 + "]" * 100000 + "\n")
        code, o, e = _cli(["sources", "verify", "--ledger", L4, "--keyring", fp])
        check("sources verify: a deeply nested .sigs line is reported, not a crash", code == 1 and "not JSON" in o,
              (o + e)[-300:])
        deepcmd = sys.executable + " -c 'print(\"[\" * 100000 + \"]\" * 100000)'"
        code, o, e = _cli(["sources", "sign", "--ledger", L3, "--signer-cmd", deepcmd])
        check("sources sign: a signer printing deeply nested JSON is an error, not a crash", code == 2,
              (o + e)[-300:])
        # a hard-linked next.key is unlinked, never overwritten
        hv = os.path.join(d, "victim.txt"); open(hv, "w").write("keep me")
        os.link(hv, os.path.join(cd, "next.key"))
        K.sign(cd, ["cd" * 32])
        check("keys: a hard-linked next.key is removed without overwriting the other name",
              open(hv).read() == "keep me" and not os.path.exists(os.path.join(cd, "next.key")))
        second = os.path.join(d, "second_name.key")
        os.link(os.path.join(cd, "current.key"), second)
        try:
            K.sign(cd, ["cd" * 32]); ok = False
        except K.KeyError_ as e:
            ok = "hard-linked" in str(e)
        os.unlink(second)
        check("keys: a hard-linked current.key is refused (its second name would keep the key)", ok)


TESTS = [test_identifiers, test_ledger_chain, test_references, test_body, test_latex_and_reflist,
         test_resolve_and_cli, test_calibration, test_authors, test_real_formats, test_build_styles, test_build_cli, test_sanity_round1,
         test_sanity_round2, test_document_calibration,
         test_sanity_round3, test_compiled_record,
         test_record_real_tools, test_record_real_pandoc, test_import, test_keys]

if __name__ == "__main__":
    for t in TESTS:
        t()
    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed")
    sys.exit(1 if FAILED or not PASSED else 0)

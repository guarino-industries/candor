# Copyright (c) 2026 Guarino Industries LLC. MIT License (see LICENSE).
"""Offline tests for the source ledger and citation check (candor/sources.py). No network.
Run alone: python -m tests.test_sources (they also run inside python -m tests.test_offline)."""
from __future__ import annotations

import contextlib
import io
import json
import os
import re
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from candor import sources as S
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
    Path(d, "hartwell.pdf").write_bytes(b"%PDF-1.4 statham")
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
        Path(d, "hartwell.pdf").write_bytes(b"%PDF-1.4 statham, changed")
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
        hows = {how for _, fake, how in S.plant(led, 7, 4) if fake}
        check("calibration: every kind of fake is planted", hows >= {"invented DOI", "year moved", "first author swapped",
                                                                     "report number off by one", "invented work"}, hows)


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
        check("a second author is not judged when the ledger records only the first",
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


TESTS = [test_identifiers, test_ledger_chain, test_references, test_body, test_latex_and_reflist,
         test_resolve_and_cli, test_calibration, test_authors, test_real_formats, test_build_styles, test_build_cli]

if __name__ == "__main__":
    for t in TESTS:
        t()
    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed")
    sys.exit(1 if FAILED or not PASSED else 0)

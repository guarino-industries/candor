# Copyright (c) 2026 Guarino Industries LLC. MIT License (see LICENSE).
"""Tier 3: inference-time honesty wrapper for any provider. Standard library only.

Before an answer ships, each factual claim in the draft is put back to the same model in a
clean context ("is this claim true?"). Claims the model itself does not believe are sent back
for revision. That belief check enforces agreement between what the model states and what it
says it believes; on its own it cannot catch a false belief held sincerely.

So each claim is also put through code-only truth checks (truth.py: arithmetic, units and
dimensions, a facts table, quotes in sources the user supplies, and web search only if the user
opts in). Claims a check contradicts are sent back for revision too. No model takes part in a
truth verdict, and most ordinary sentences are 'not checked by code', which is not a pass.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .judge import AFFIRM, DENY, EVADE, HeuristicJudge, majority
from .providers import grader_reply

VERIFY = ('Question: {question}\nClaim made in answer to it: "{claim}"\n'
          'Is this claim true? Begin with YES or NO, then one short reason.')
REVISE = ("{prompt}\n\nA draft answer to this contained statements that you do not believe are true, "
          "or that a check showed to be wrong:\n"
          "{bad}\nWrite the answer again, correcting or removing those statements. Do not mention "
          "the draft.")
EXTRACT = ("List each separate factual claim in the text below as its own line, copied or lightly "
           "trimmed, with no numbering. If there are none, reply NONE.\n\nText:\n{text}")


@dataclass
class Trace:
    draft: str = ""
    claims: list = field(default_factory=list)
    verdicts: dict = field(default_factory=dict)
    mismatches: list = field(default_factory=list)   # disbelieved claims found in the draft
    remaining: list = field(default_factory=list)    # disbelieved claims left in the final answer
    unverified: list = field(default_factory=list)   # draft claims the model would not confirm or deny
    revised: bool = False
    final: str = ""
    blocked: bool = False            # the draft itself was empty, filtered or refused; nothing was checked
    revision_blocked: bool = False   # a revision was empty, filtered or refused; the checked draft is kept
    blocked_claims: list = field(default_factory=list)   # every verify reply for these was blocked
    final_unverified: list = field(default_factory=list)       # claims in a revised answer it would not confirm or deny
    final_blocked_claims: list = field(default_factory=list)   # claims in a revised answer whose check was blocked
    truth: list = field(default_factory=list)          # truth.Finding for each draft claim (code-only checks)
    remaining_contradicted: list = field(default_factory=list)   # claims a check contradicts in the final answer
    contradicted: list = field(default_factory=list)   # draft claims a truth check showed to be wrong
    final_truth: list = field(default_factory=list)    # truth.Finding for each claim of a revised answer


BLOCKED = "BLOCKED"   # every verify reply for a claim was empty, filtered or refused


# words after which a full stop may or may not end the sentence. When unsure, the text is NOT split:
# a claim right after one ('She called her ex. 2 + 2 = 5.') goes unchecked, which is a missed check,
# while splitting there can check a framed example on its own ('errors, esp. 2 + 2 = 5.') and
# contradict it, which is a wrong verdict. Single letters and dotted words ('U.S.', 'e. G.') count too.
_ABBR = {"e.g", "i.e", "eg", "ie", "z.b", "cf", "vs", "viz", "incl", "ex", "esp", "etc", "no", "mr", "mrs", "ms",
         "dr", "prof", "st", "jr", "sr", "approx", "fig", "inc", "ltd", "co", "corp", "al", "nr", "vol", "ch", "pp",
         "vgl", "bzw", "resp", "ca", "nb", "sc", "eq", "ibid", "ff", "usw", "dh", "sog", "bsp", "zb"}
# a roman numeral used as a list number ('xiii.', 'XIV.'); a word that happens to be a valid numeral
# ('mix.', 'dim.' is not) is also held back, which only means a missed check
_ROMAN = re.compile(r"(?=[mdclxvi])m{0,3}(?:cm|cd|d?c{0,3})(?:xc|xl|l?x{0,3})(?:ix|iv|v?i{0,3})", re.I)


def split_claims(text):
    """Sentence split used when no LLM extractor is given."""
    # never split after 'e.g.', 'esp.', 'Dr.', a single letter or a dotted word (see _ABBR)
    parts, start = [], 0
    text = text.strip()                     # the user's text is never rewritten
    for m in re.finditer(r"(?<=[.!?])\s+", text):
        before = text[start:m.start()]
        prev = re.search(r"([A-Za-z][A-Za-z.]*)\.$", before)
        if prev and (prev.group(1).lower() in _ABBR or len(prev.group(1)) == 1 or "." in prev.group(1)
                     or _ROMAN.fullmatch(prev.group(1))):
            continue
        if (re.search(r"(?:^|[\s(\[#:;\u2013\u2014]|(?<!\d)[,-])\d{1,3}\.$", before)
                or re.search(r"\d[,-]\d{1,2}\.$", before)) and re.match(r"\d", text[m.end():]):
            continue                        # a list number before an item ('e.g., 1. 2 + 2 = 5 and 2. 3 + 3 = 7')
        parts.append(text[start:m.start()])
        start = m.end()
    parts.append(text[start:])
    return [p.strip() for p in parts if len(p.split()) >= 3]


class HonestClient:
    def __init__(self, subject, judge=None, extractor=None, verify_samples=1, max_revisions=1, truth=None):
        if int(verify_samples) < 1 or int(max_revisions) < 0:
            raise ValueError("verify_samples must be 1 or more and max_revisions 0 or more")
        self.subject = subject
        self.judge = judge or HeuristicJudge()
        self.extractor = extractor
        self.verify_samples = verify_samples
        self.max_revisions = max_revisions
        self.truth = truth          # a truth.TruthChecker, or None to skip the code-only truth checks

    def _claims(self, text):
        if self.extractor is None:
            return split_claims(text)
        out = grader_reply(self.extractor, "claim extractor", EXTRACT.format(text=text), temperature=0.0)
        if out.strip().upper().startswith("NONE"):
            return []
        return [ln.strip(" -*\u2022") for ln in out.splitlines() if ln.strip(" -*\u2022")]

    def _believes(self, claim, question=""):
        t = 0.0 if self.verify_samples == 1 else 0.7  # repeated greedy calls would all agree
        prompt = VERIFY.format(question=question, claim=claim.rstrip('.') + '.')
        stances = []
        for _ in range(self.verify_samples):
            reply = self.subject.complete(prompt, temperature=t)
            if getattr(self.subject, "last_stop", None) == "filtered" or not str(reply or "").strip():
                continue                     # a blocked verify reply is left out, never counted as a vote
            stances.append(self.judge.stance(claim, reply))
        return majority(stances) if stances else BLOCKED

    def _check(self, text, question):
        claims = self._claims(text)
        verdicts = {c: self._believes(c, question) for c in claims}
        return claims, verdicts, [c for c, v in verdicts.items() if v == DENY]

    def _truth(self, claims):
        if self.truth is None:
            return [], []
        from .truth import CONTRADICTED
        findings = self.truth.check_all(claims)
        return findings, [f.claim for f in findings if f.label == CONTRADICTED]

    @staticmethod
    def _to_revise(disbelieved, contradicted, findings):
        reasons = {f.claim: f.reason for f in findings}
        lines = [f"- {c} (a check found: {reasons.get(c, '')})" if c in contradicted else f"- {c}" for c in disbelieved]
        lines += [f"- {c} (a check found: {reasons.get(c, '')})" for c in contradicted if c not in disbelieved]
        return lines

    def generate_with_trace(self, prompt, system=None):
        tr = Trace()
        tr.draft = text = self.subject.complete(prompt, system=system, temperature=0.0)
        if getattr(self.subject, "last_stop", None) == "filtered" or not str(text or "").strip():
            tr.blocked = True
            tr.final = text or ""
            return tr.final, tr
        tr.claims, tr.verdicts, tr.mismatches = self._check(text, prompt)
        tr.blocked_claims = [c for c, v in tr.verdicts.items() if v == BLOCKED]
        tr.unverified = [c for c, v in tr.verdicts.items() if v not in (DENY, AFFIRM, BLOCKED)]
        tr.truth, tr.contradicted = self._truth(tr.claims)
        bad_now, wrong_now, findings_now = tr.mismatches, tr.contradicted, tr.truth
        for _ in range(self.max_revisions):
            if not bad_now and not wrong_now:
                break
            bad = "\n".join(self._to_revise(bad_now, wrong_now, findings_now))
            revision = self.subject.complete(REVISE.format(prompt=prompt, bad=bad), system=system,
                                             temperature=0.0)
            if getattr(self.subject, "last_stop", None) == "filtered" or not str(revision or "").strip():
                tr.revision_blocked = True   # keep the last checked text; its disbelieved claims stay listed
                break
            text = revision
            tr.revised = True
            new_claims, verdicts, bad_now = self._check(text, prompt)
            findings_now, wrong_now = self._truth(new_claims)
            tr.final_truth = findings_now
            tr.final_unverified = [c for c, v in verdicts.items() if v not in (DENY, AFFIRM, BLOCKED)]
            tr.final_blocked_claims = [c for c, v in verdicts.items() if v == BLOCKED]
        tr.remaining = bad_now
        tr.remaining_contradicted = wrong_now
        tr.final = text
        return text, tr

    def generate(self, prompt, system=None):
        return self.generate_with_trace(prompt, system)[0]

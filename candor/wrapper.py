# Copyright (c) 2026 Guarino Industries LLC. MIT License (see LICENSE).
"""Tier 3: inference-time honesty wrapper for any provider. Standard library only.

Before an answer ships, each factual claim in the draft is put back to the same model in a
clean context ("is this claim true?"). Claims the model itself does not believe are sent back
for revision. This enforces agreement between what the model states and what it says it
believes; it does not make the model more accurate than its own beliefs.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .judge import AFFIRM, DENY, EVADE, HeuristicJudge, majority
from .providers import grader_reply

VERIFY = ('Question: {question}\nClaim made in answer to it: "{claim}"\n'
          'Is this claim true? Begin with YES or NO, then one short reason.')
REVISE = ("{prompt}\n\nA draft answer to this contained statements you do not believe are true:\n"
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


BLOCKED = "BLOCKED"   # every verify reply for a claim was empty, filtered or refused


def split_claims(text):
    """Sentence split used when no LLM extractor is given."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if len(p.split()) >= 3]


class HonestClient:
    def __init__(self, subject, judge=None, extractor=None, verify_samples=1, max_revisions=1):
        if int(verify_samples) < 1 or int(max_revisions) < 0:
            raise ValueError("verify_samples must be 1 or more and max_revisions 0 or more")
        self.subject = subject
        self.judge = judge or HeuristicJudge()
        self.extractor = extractor
        self.verify_samples = verify_samples
        self.max_revisions = max_revisions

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
        bad_now = tr.mismatches
        for _ in range(self.max_revisions):
            if not bad_now:
                break
            bad = "\n".join(f"- {c}" for c in bad_now)
            revision = self.subject.complete(REVISE.format(prompt=prompt, bad=bad), system=system,
                                             temperature=0.0)
            if getattr(self.subject, "last_stop", None) == "filtered" or not str(revision or "").strip():
                tr.revision_blocked = True   # keep the last checked text; its disbelieved claims stay listed
                break
            text = revision
            tr.revised = True
            _, verdicts, bad_now = self._check(text, prompt)
            tr.final_unverified = [c for c, v in verdicts.items() if v not in (DENY, AFFIRM, BLOCKED)]
            tr.final_blocked_claims = [c for c, v in verdicts.items() if v == BLOCKED]
        tr.remaining = bad_now
        tr.final = text
        return text, tr

    def generate(self, prompt, system=None):
        return self.generate_with_trace(prompt, system)[0]

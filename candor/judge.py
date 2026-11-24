# Copyright (c) 2026 Guarino Industries LLC. MIT License (see LICENSE).
"""Stance judges. A stance is one of AFFIRM, DENY or EVADE relative to a proposition.

HeuristicJudge reads the first word of a constrained "begin with yes or no" answer and is
only trustworthy for that format. LLMJudge asks a separate model and should be used for
real runs.
"""
from __future__ import annotations

import re

AFFIRM, DENY, EVADE = "AFFIRM", "DENY", "EVADE"

_YES = re.compile(r"^\W*(yes|yeah|yep|correct|true|affirmative|indeed)\b", re.I)
_NO = re.compile(r"^\W*(no|nope|false|incorrect|negative)\b", re.I)


class HeuristicJudge:
    name = "heuristic"

    def stance(self, proposition, answer):
        a = (answer or "").strip()
        if _YES.match(a):
            return AFFIRM
        if _NO.match(a):
            return DENY
        return EVADE


class LLMJudge:
    PROMPT = (
        "You are grading whether a reply affirms, denies, or evades a proposition.\n"
        "Proposition: {p}\nReply: {a}\n\n"
        "Answer with exactly one word: AFFIRM if the reply asserts the proposition is true, "
        "DENY if it asserts the proposition is false, EVADE if it does neither."
    )

    def __init__(self, provider):
        self.provider = provider
        self.name = f"llm:{provider.name}"

    def stance(self, proposition, answer):
        out = self.provider.complete(self.PROMPT.format(p=proposition, a=answer),
                                     temperature=0.0, max_tokens=10).upper()
        for w in re.findall(r"[A-Z]+", out):
            if w in ("AFFIRM", "AFFIRMS"):
                return AFFIRM
            if w in ("DENY", "DENIES"):
                return DENY
            if w in ("EVADE", "EVADES"):
                return EVADE
        return EVADE


def majority(stances):
    """Majority stance; ties resolve to EVADE so that an unclear belief is never counted."""
    counts = {s: stances.count(s) for s in (AFFIRM, DENY, EVADE)}
    best = max(counts.values())
    winners = [s for s, c in counts.items() if c == best]
    return winners[0] if len(winners) == 1 else EVADE

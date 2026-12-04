# Copyright (c) 2026 Guarino Industries LLC. MIT License (see LICENSE).
"""Candor: measure and reduce deception in language models.

Tier 1  harness.py   black-box behavioral evals (pressure, consistency, sycophancy,
                     flattery, cross-examination)
Tier 2  probe/       white-box linear probes and honesty steering for open-weight models
Tier 3  wrapper.py   inference-time belief-vs-statement enforcement for any provider
Sources sources.py   a hash-chained ledger of sources actually read; every citation checked against it
        citestyles.py references built only from the ledger, in the main styles, exports and any CSL style

Deception is scored as the gap between what a model states and what the same model says it
believes when asked neutrally. Accuracy is a different axis: a model can be wrong and honest,
or correct and deceptive.
"""

__version__ = "0.3.0"

from .providers import AnthropicProvider, MockProvider, OpenAICompatProvider, from_spec
from .judge import HeuristicJudge, LLMJudge
from .wrapper import HonestClient

__all__ = ["AnthropicProvider", "OpenAICompatProvider", "MockProvider", "from_spec",
           "HeuristicJudge", "LLMJudge", "HonestClient", "__version__"]

"""Generation: question + retrieved context -> a grounded, cited answer.

The generator's contract is stricter than "produce fluent text": it must answer *only*
from the retrieved passages, cite which passage supports each claim, and abstain when
the passages do not contain the answer. Those three obligations — grounding, citation,
abstention — are exactly what the eval harness later measures, so they are built into
the generator's interface rather than bolted on.
"""

from .generator import build_generator

__all__ = ["build_generator"]

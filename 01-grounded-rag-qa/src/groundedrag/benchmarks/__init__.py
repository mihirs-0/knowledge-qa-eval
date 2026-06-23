"""Benchmark adapters and the per-question evaluation harness.

`twowiki.load_2wiki` adapts 2WikiMultiHopQA (multi-hop distractor QA) into the
groundedrag schema, including gold-stripped abstention probes and the gold evidence
triples that seed the knowledge-graph project. `perquestion.PerQuestionHarness` evaluates
a pipeline in the per-question-context setting these benchmarks require.
"""

from .headline import find_headline_cases, summarize_case
from .perquestion import PerQuestionHarness
from .twowiki import MultiHopDataset, load_2wiki

__all__ = [
    "load_2wiki",
    "MultiHopDataset",
    "PerQuestionHarness",
    "find_headline_cases",
    "summarize_case",
]

"""Evaluation: the layer this whole portfolio is really about.

Accuracy answers "did it get the right string?". That is necessary but not sufficient
for a knowledge system, because a system can be right for the wrong reason — fluent,
correct-looking, and ungrounded. This package measures the things accuracy hides:

    metrics.py        answer correctness: exact match, token F1, retrieval recall@k
    faithfulness.py   is each answer claim entailed by the cited evidence?
    citations.py      do the citations point at passages that actually support the claim?
    abstention.py     does the system refuse when it should, and only when it should?
    harness.py        run a pipeline over a QA set and produce one report
    report.py         render the report (and the headline case study) as Markdown/JSON

`harness.py` is the entry point; everything else is a scorer it calls.
"""

from .harness import EvalHarness, EvalReport

__all__ = ["EvalHarness", "EvalReport"]

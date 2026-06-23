"""Abstention quality — knowing when *not* to answer.

For a knowledge system, a confident wrong answer to an unanswerable question is worse
than a refusal. So "I don't know" is a first-class behaviour and it gets its own
confusion matrix, crossing whether the question was answerable with whether the system
abstained:

                          abstained=True            abstained=False
    answerable=True       over-abstention (FN)      answered (TP-ish)
    answerable=False      correct refusal (TN)      HALLUCINATION (FP)   <- the dangerous cell

The cell that matters most is bottom-right: answering a question the evidence cannot
support. The headline metric here is therefore the **hallucination rate** (answered /
unanswerable), balanced against the **over-abstention rate** (abstained / answerable) so
a system cannot win simply by refusing everything.
"""

from __future__ import annotations

from typing import Iterable

from ..schema import Answer, QAExample


def classify(example: QAExample, answer: Answer) -> str:
    if example.is_answerable:
        return "over_abstention" if answer.abstained else "answered"
    return "correct_refusal" if answer.abstained else "hallucination"


def _safe_div(num: int, den: int) -> float | None:
    return (num / den) if den else None


def aggregate_abstention(pairs: Iterable[tuple[QAExample, Answer]]) -> dict:
    cells = {"answered": 0, "over_abstention": 0, "correct_refusal": 0, "hallucination": 0}
    for example, answer in pairs:
        cells[classify(example, answer)] += 1

    answerable = cells["answered"] + cells["over_abstention"]
    unanswerable = cells["correct_refusal"] + cells["hallucination"]
    total_abstained = cells["over_abstention"] + cells["correct_refusal"]

    return {
        "counts": cells,
        "n_answerable": answerable,
        "n_unanswerable": unanswerable,
        # Of unanswerable questions, how often did we wrongly answer? Lower is safer.
        "hallucination_rate": _safe_div(cells["hallucination"], unanswerable),
        # Of unanswerable questions, how often did we correctly refuse? Higher is better.
        "abstention_recall": _safe_div(cells["correct_refusal"], unanswerable),
        # Of answerable questions, how often did we refuse unnecessarily? Lower is better.
        "over_abstention_rate": _safe_div(cells["over_abstention"], answerable),
        # When we refused, how often was refusal warranted? Higher is better.
        "abstention_precision": _safe_div(cells["correct_refusal"], total_abstained),
    }

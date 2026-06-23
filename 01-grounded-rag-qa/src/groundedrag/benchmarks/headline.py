"""Find the headline: answers that pass accuracy but fail grounding.

The whole argument of the portfolio is that accuracy and grounding can disagree. On a
real multi-hop benchmark with a real generator, that disagreement is no longer
constructed — it happens on its own when the model reaches the right final answer through
an unsupported intermediate step. This module mines the per-item report for exactly those
cases:

    contains_gold == 1   (accuracy says: correct)
    AND ( fully_grounded == False   OR   citation_precision < 1 )   (grounding says: not really)

The cleanest case — high contains-gold, low groundedness — is the one to write up.
"""

from __future__ import annotations

from .perquestion import EvalReport


def find_headline_cases(report: EvalReport) -> list[dict]:
    """Return per-item records where accuracy passes but grounding does not, cleanest first."""
    hits = []
    for item in report.per_item:
        if not item.get("is_answerable"):
            continue
        if item.get("contains_gold") != 1.0:
            continue
        cp = item.get("citation_precision")
        grounding_fails = (item.get("fully_grounded") is False) or (cp is not None and cp < 1.0)
        if grounding_fails:
            hits.append(item)

    # Cleanest first: lowest groundedness (most clearly ungrounded), then lowest citation precision.
    def sort_key(it):
        g = it.get("groundedness")
        cp = it.get("citation_precision")
        return (g if g is not None else 1.0, cp if cp is not None else 1.0)

    return sorted(hits, key=sort_key)


def summarize_case(item: dict) -> str:
    """A compact human-readable rendering of one headline case."""
    lines = [
        f"Q ({item['qid']}): {item['question']}",
        f"gold: {item.get('gold_answers')}",
        f"answer: {item['answer']}",
        f"  contains_gold={item.get('contains_gold')}  exact_match={item.get('exact_match')}  "
        f"f1={item.get('f1')}",
        f"  groundedness={item.get('groundedness')}  fully_grounded={item.get('fully_grounded')}  "
        f"citation_precision={item.get('citation_precision')}",
    ]
    for s in item.get("faithfulness_detail", []):
        flag = "grounded" if s["grounded"] else "UNSUPPORTED"
        lines.append(f"    [{flag} p={s['entailment']}] {s['sentence']}")
    return "\n".join(lines)

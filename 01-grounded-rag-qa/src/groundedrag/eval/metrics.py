"""Answer-correctness and retrieval metrics — the "classic" half of evaluation.

These are the numbers everyone reports: exact match, token-level F1, and retrieval
recall@k. They are necessary and they are here, computed the standard (SQuAD-style) way.
The point of the rest of the eval package is that these numbers, on their own, can look
great while the system is quietly ungrounded — which is exactly what the case study in
`RESULTS.md` demonstrates.
"""

from __future__ import annotations

import re
import string
from collections import Counter

from ..schema import Answer, QAExample, RetrievedPassage

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b")
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def normalize_answer(s: str) -> str:
    """SQuAD-style normalisation: lowercase, drop punctuation/articles, fix whitespace."""
    s = s.lower()
    s = s.translate(_PUNCT_TABLE)
    s = _ARTICLES_RE.sub(" ", s)
    return " ".join(s.split())


def exact_match(prediction: str, golds: list[str]) -> float:
    npred = normalize_answer(prediction)
    return float(any(npred == normalize_answer(g) for g in golds))


def token_f1(prediction: str, golds: list[str]) -> float:
    """Best token-overlap F1 of the prediction against any gold answer."""
    pred_tokens = normalize_answer(prediction).split()
    best = 0.0
    for gold in golds:
        gold_tokens = normalize_answer(gold).split()
        if not pred_tokens and not gold_tokens:
            best = max(best, 1.0)
            continue
        if not pred_tokens or not gold_tokens:
            continue
        common = Counter(pred_tokens) & Counter(gold_tokens)
        overlap = sum(common.values())
        if overlap == 0:
            continue
        precision = overlap / len(pred_tokens)
        recall = overlap / len(gold_tokens)
        best = max(best, 2 * precision * recall / (precision + recall))
    return best


def answer_contains_gold(prediction: str, golds: list[str]) -> bool:
    """Substring-level hit — a looser correctness signal for long-form answers."""
    npred = normalize_answer(prediction)
    return any(normalize_answer(g) and normalize_answer(g) in npred for g in golds)


def retrieval_recall_at_k(contexts: list[RetrievedPassage], gold_passage_ids: list[str], k: int) -> float | None:
    """1.0 if any gold passage appears in the top-k contexts, else 0.0.

    Returns ``None`` when there are no gold passage labels, so the caller can exclude the
    item from the recall average rather than scoring it as a miss.
    """
    if not gold_passage_ids:
        return None
    gold = set(gold_passage_ids)
    topk = {c.passage.passage_id for c in contexts[:k]}
    return float(bool(gold & topk))


def score_answer(answer: Answer, example: QAExample) -> dict:
    """Per-item correctness scores. Abstention is correct iff the item is unanswerable.

    Three correctness views are returned on purpose. `exact_match` is strict; `f1` is
    token-level; `contains_gold` is the loosest (did the gold answer string appear at
    all). They can disagree, and the case study leans on `contains_gold` because a
    grounded extractive answer and a confident confabulation can *both* contain the gold
    string — tying on this metric while diverging sharply on grounding.
    """
    if not example.is_answerable:
        # No gold string to match; correctness is entirely about having abstained.
        return {
            "exact_match": float(answer.abstained),
            "f1": float(answer.abstained),
            "contains_gold": float(answer.abstained),
            "answerable": False,
        }
    if answer.abstained:
        # Abstaining on an answerable question scores zero on correctness (the cost of
        # caution); whether that caution was reasonable is judged in abstention.py.
        return {"exact_match": 0.0, "f1": 0.0, "contains_gold": 0.0, "answerable": True}
    return {
        "exact_match": exact_match(answer.text, example.answers),
        "f1": token_f1(answer.text, example.answers),
        "contains_gold": float(answer_contains_gold(answer.text, example.answers)),
        "answerable": True,
    }

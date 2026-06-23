from groundedrag.eval.metrics import (
    answer_contains_gold,
    exact_match,
    normalize_answer,
    retrieval_recall_at_k,
    token_f1,
)
from groundedrag.schema import Passage, RetrievedPassage


def test_normalize_strips_articles_and_punctuation():
    # SQuAD-style normalisation removes punctuation by deletion (not by spacing), so a
    # hyphenated token joins up — matching the canonical reference implementation.
    assert normalize_answer("The  Eiffel-Tower!") == "eiffeltower"
    assert normalize_answer("A test, of the   thing.") == "test of thing"


def test_exact_match_against_aliases():
    assert exact_match("Einstein", ["A. Einstein", "Einstein"]) == 1.0
    assert exact_match("Newton", ["Einstein"]) == 0.0


def test_token_f1_partial_overlap():
    f1 = token_f1("Albert Einstein the physicist", ["Albert Einstein"])
    assert 0.0 < f1 < 1.0


def test_contains_gold_is_looser_than_exact_match():
    pred = "The answer is Albert Einstein, a physicist."
    assert exact_match(pred, ["Albert Einstein"]) == 0.0
    assert answer_contains_gold(pred, ["Albert Einstein"]) is True


def _rp(pid: str) -> RetrievedPassage:
    return RetrievedPassage(passage=Passage(pid, pid, "", "text"), retriever_score=1.0)


def test_recall_hit_and_miss_and_unlabelled():
    ctx = [_rp("a::0"), _rp("b::0")]
    assert retrieval_recall_at_k(ctx, ["b::0"], k=10) == 1.0
    assert retrieval_recall_at_k(ctx, ["z::0"], k=10) == 0.0
    assert retrieval_recall_at_k(ctx, [], k=10) is None  # no labels -> excluded, not a miss

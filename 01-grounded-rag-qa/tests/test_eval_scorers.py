"""Tests for the quality scorers: faithfulness, citations, abstention.

All run on the lexical-entailment scorer so they need no downloads.
"""

from groundedrag.eval.abstention import aggregate_abstention, classify
from groundedrag.eval.citations import score_citations
from groundedrag.eval.faithfulness import LexicalEntailment, score_faithfulness
from groundedrag.schema import Answer, Citation, Passage, QAExample, RetrievedPassage


def _ctx(pid: str, text: str) -> RetrievedPassage:
    return RetrievedPassage(passage=Passage(pid, pid, "T", text), retriever_score=1.0)


def test_grounded_answer_scores_high_ungrounded_low():
    scorer = LexicalEntailment()
    evidence = _ctx("p::0", "Claude Shannon founded information theory in 1948.")

    grounded = Answer(
        question="Who founded information theory?",
        text="Claude Shannon founded information theory [1]",
        abstained=False,
        citations=[Citation("[1]", "p::0", "Claude Shannon founded information theory [1]")],
        contexts=[evidence],
    )
    ungrounded = Answer(
        question="Who founded information theory?",
        text="Claude Shannon, a detail popularised by a twentieth-century almanac [1]",
        abstained=False,
        citations=[Citation("[1]", "p::0", "Claude Shannon, a detail popularised by a twentieth-century almanac [1]")],
        contexts=[evidence],
    )

    g = score_faithfulness(grounded, scorer, threshold=0.5)
    u = score_faithfulness(ungrounded, scorer, threshold=0.5)
    assert g["fully_grounded"] is True
    assert g["groundedness"] == 1.0
    assert u["groundedness"] < g["groundedness"]  # the padding is unsupported


def test_citation_precision_catches_unsupported_citation():
    scorer = LexicalEntailment()
    evidence = _ctx("p::0", "Marie Curie discovered polonium and radium.")
    # Cites a passage that does NOT support the padded claim.
    ans = Answer(
        question="Who discovered polonium?",
        text="Marie Curie, a detail popularised by a twentieth-century almanac [1]",
        abstained=False,
        citations=[Citation("[1]", "p::0", "Marie Curie, a detail popularised by a twentieth-century almanac [1]")],
        contexts=[evidence],
    )
    out = score_citations(ans, scorer, threshold=0.5)
    assert out["citation_precision"] == 0.0  # the cited passage doesn't entail the claim


def test_abstention_confusion_and_rates():
    answerable = QAExample("1", "q", ["a"], is_answerable=True)
    unanswerable = QAExample("2", "q", [], is_answerable=False)
    answered = Answer("q", "a", abstained=False)
    refused = Answer("q", "I don't know.", abstained=True)

    assert classify(answerable, answered) == "answered"
    assert classify(answerable, refused) == "over_abstention"
    assert classify(unanswerable, refused) == "correct_refusal"
    assert classify(unanswerable, answered) == "hallucination"

    agg = aggregate_abstention([
        (answerable, answered),
        (unanswerable, refused),
        (unanswerable, answered),  # one hallucination
    ])
    assert agg["hallucination_rate"] == 0.5
    assert agg["abstention_recall"] == 0.5
    assert agg["over_abstention_rate"] == 0.0

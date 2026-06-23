"""Tests for the multi-hop benchmark layer: adapter, abstention probes, per-question
harness, and the headline hunt. All run on the lexical backend with a tiny synthetic
2Wiki-shaped fixture, so they need no network and no models.
"""

import json

from groundedrag.benchmarks import (
    PerQuestionHarness,
    find_headline_cases,
    load_2wiki,
)
from groundedrag.config import Config


def _write_fixture(tmp_path):
    records = [
        {
            "_id": "q1",
            "type": "compositional",
            "question": "Who founded the field that Claude Shannon is known for?",
            "answer": "Claude Shannon",
            "context": [
                ["Claude Shannon", ["Claude Shannon founded information theory in 1948."]],
                ["Distractor A", ["Some unrelated sentence about geography."]],
                ["Distractor B", ["Another unrelated sentence about cooking."]],
            ],
            "supporting_facts": [["Claude Shannon", 0]],
            "evidences": [["Claude Shannon", "founded", "information theory"]],
        },
        {
            "_id": "q2",
            "type": "comparison",
            "question": "Which came first, A or B?",
            "answer": "A",
            "context": [
                ["A", ["A was released in 1932."]],
                ["B", ["B was released in 1999."]],
                ["Distractor C", ["Filler text with no answer."]],
            ],
            "supporting_facts": [["A", 0], ["B", 0]],
            "evidences": [["A", "year", "1932"], ["B", "year", "1999"]],
        },
    ]
    path = tmp_path / "dev.json"
    path.write_text(json.dumps(records), encoding="utf-8")
    return str(path)


def test_adapter_builds_passages_and_gold(tmp_path):
    ds = load_2wiki(_write_fixture(tmp_path), limit=2, strip_gold_n=0)
    assert len(ds.examples) == 2
    q1 = next(e for e in ds.examples if e.qid == "q1")
    # Three passages, one of them gold (the supporting_facts title).
    assert len(ds.contexts_by_qid["q1"]) == 3
    assert q1.gold_passage_ids == ["q1::p0"]
    assert q1.is_answerable
    # Gold evidence triples are carried through for Move 2.
    assert ds.triples_by_qid["q1"] == [("Claude Shannon", "founded", "information theory")]


def test_strip_gold_creates_unanswerable_probe(tmp_path):
    ds = load_2wiki(_write_fixture(tmp_path), limit=2, strip_gold_n=1)
    # 2 answerable + 1 gold-stripped probe.
    assert len(ds.examples) == 3
    probe = next(e for e in ds.examples if e.qid.endswith("::nogold"))
    assert probe.is_answerable is False
    assert probe.gold_passage_ids == []
    # The gold passage is gone; only distractors remain in the probe's context.
    probe_ids = {p.passage_id for p in ds.contexts_by_qid[probe.qid]}
    assert "q1::p0" not in probe_ids
    assert len(probe_ids) == 2  # the two distractors


def test_per_question_harness_runs_on_lexical(tmp_path):
    ds = load_2wiki(_write_fixture(tmp_path), limit=2, strip_gold_n=1)
    report = PerQuestionHarness(Config()).run(ds, progress=False)
    assert report.n_examples == 3
    # The abstention axis is active because the probe is unanswerable.
    assert report.abstention["n_unanswerable"] == 1


def test_headline_hunt_filters_correctly():
    class _R:
        per_item = [
            # accuracy passes, grounding fails -> a hit
            {"is_answerable": True, "contains_gold": 1.0, "fully_grounded": False,
             "citation_precision": None, "groundedness": 0.0},
            # accuracy passes, fully grounded -> not a hit
            {"is_answerable": True, "contains_gold": 1.0, "fully_grounded": True,
             "citation_precision": 1.0, "groundedness": 1.0},
            # wrong answer -> not a hit regardless of grounding
            {"is_answerable": True, "contains_gold": 0.0, "fully_grounded": False,
             "citation_precision": None, "groundedness": 0.0},
        ]

    hits = find_headline_cases(_R())
    assert len(hits) == 1
    assert hits[0]["contains_gold"] == 1.0 and hits[0]["fully_grounded"] is False

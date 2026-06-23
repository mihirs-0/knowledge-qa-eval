"""End-to-end tests on the sample corpus, plus the property the case study depends on.

These run the real pipeline and harness on the lexical backend, so they double as an
executable specification of the headline claim: a confident-but-ungrounded system can
tie a grounded one on answer correctness while the quality metrics pull them apart.
"""

import os

from groundedrag.config import Config
from groundedrag.dataio import load_corpus, load_qa
from groundedrag.eval.baselines import ConfabulatingGenerator
from groundedrag.eval.harness import EvalHarness
from groundedrag.pipeline import QAPipeline

HERE = os.path.dirname(__file__)
CORPUS = os.path.join(HERE, "..", "data", "sample", "corpus.jsonl")
QA = os.path.join(HERE, "..", "data", "sample", "qa.jsonl")


def _config() -> Config:
    return Config()  # lexical backend defaults


def test_pipeline_answers_grounded_and_abstains():
    cfg = _config()
    corpus = load_corpus(CORPUS)
    pipe = QAPipeline(cfg).index(corpus)

    grounded = pipe.answer("Who founded information theory?")
    assert not grounded.abstained
    assert "shannon" in grounded.text.lower()
    assert grounded.citations  # it attributed its answer

    abstained = pipe.answer("What is the capital city of Australia?")
    assert abstained.abstained  # nothing in the corpus supports it -> refuse


def test_grounded_system_quality_is_high():
    cfg = _config()
    report = EvalHarness(cfg).run(load_corpus(CORPUS), load_qa(QA))
    assert report.accuracy["contains_gold"] == 1.0           # answers every answerable Q
    assert report.faithfulness["groundedness"] == 1.0        # and grounds them
    assert report.citations["citation_precision"] == 1.0     # with correct citations
    assert report.citations["citation_coverage"] == 1.0      # attributing every claim
    assert report.abstention["hallucination_rate"] == 0.0    # refuses the unanswerable


def test_case_study_same_accuracy_different_grounding():
    cfg = _config()
    corpus, qa = load_corpus(CORPUS), load_qa(QA)

    grounded = EvalHarness(cfg).run(corpus, qa)

    memory = {ex.question: ex.answers[0] for ex in qa if ex.is_answerable}
    confab = ConfabulatingGenerator(memory, "a detail popularised by a twentieth-century almanac")
    confab_report = EvalHarness(cfg, pipeline=QAPipeline(cfg, generator=confab)).run(corpus, qa)

    # They TIE on answer correctness...
    assert grounded.accuracy["contains_gold"] == confab_report.accuracy["contains_gold"] == 1.0
    # ...but the quality harness separates them sharply.
    assert confab_report.faithfulness["groundedness"] < grounded.faithfulness["groundedness"]
    assert confab_report.citations["citation_precision"] < grounded.citations["citation_precision"]
    assert confab_report.abstention["hallucination_rate"] > grounded.abstention["hallucination_rate"]

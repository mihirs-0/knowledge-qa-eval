"""The evaluation harness — run a pipeline over a labelled QA set, score everything.

This is the orchestrator. It indexes the corpus, runs each question through the
pipeline, scores every answer along all four axes (correctness, faithfulness, citations,
abstention), and folds the per-item results into one `EvalReport`. The per-item detail
is kept, not just the averages, because the interesting findings — like two systems that
tie on accuracy but split on grounding — only show up when you can drill into individual
questions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from statistics import mean

from ..config import Config
from ..pipeline import QAPipeline
from ..schema import Answer, Passage, QAExample
from . import abstention as abst
from . import citations as cit
from . import faithfulness as faith
from . import metrics as met


def _mean_or_none(values: list[float]) -> float | None:
    vals = [v for v in values if v is not None]
    return mean(vals) if vals else None


@dataclass
class EvalReport:
    backend: str
    n_examples: int
    recall_k: int
    accuracy: dict
    retrieval: dict
    faithfulness: dict
    citations: dict
    abstention: dict
    per_item: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = self.__dict__.copy()
        return d

    def headline(self) -> dict:
        """The numbers that summarise system quality at a glance."""
        return {
            "exact_match": self.accuracy["exact_match"],
            "contains_gold": self.accuracy["contains_gold"],
            "groundedness": self.faithfulness["groundedness"],
            "citation_precision": self.citations["citation_precision"],
            "hallucination_rate": self.abstention["hallucination_rate"],
        }


def build_report(config: Config, faith_scorer, pairs: list[tuple[QAExample, Answer]]) -> EvalReport:
    """Score a list of (example, answer) pairs into one report.

    This is the scoring core, factored out of any particular runner. The global
    `EvalHarness` (one shared corpus) and the per-question multi-hop harness (a fresh
    candidate set per question) both produce `(example, answer)` pairs and hand them
    here, so the metric definitions live in exactly one place and cannot diverge between
    evaluation settings. Retrieval recall is read off `answer.contexts`, so the answer
    record is self-contained.
    """
    cfg = config
    per_item: list[dict] = []

    em_scores, f1_scores, contains_scores, recall_scores = [], [], [], []
    ground_scores, fully_grounded = [], []
    cite_prec, cite_cov = [], []

    for ex, answer in pairs:
        acc = met.score_answer(answer, ex)
        recall = met.retrieval_recall_at_k(answer.contexts, ex.gold_passage_ids, cfg.eval.recall_k)
        fth = faith.score_faithfulness(answer, faith_scorer, cfg.eval.faithfulness_threshold)
        cts = cit.score_citations(answer, faith_scorer, cfg.eval.faithfulness_threshold)

        if acc["answerable"]:
            em_scores.append(acc["exact_match"])
            f1_scores.append(acc["f1"])
            contains_scores.append(acc["contains_gold"])
        if recall is not None:
            recall_scores.append(recall)
        if fth["applicable"]:
            ground_scores.append(fth["groundedness"])
            fully_grounded.append(1.0 if fth["fully_grounded"] else 0.0)
        if cts["applicable"] and cts["citation_precision"] is not None:
            cite_prec.append(cts["citation_precision"])
        if cts["applicable"] and cts["citation_coverage"] is not None:
            cite_cov.append(cts["citation_coverage"])

        per_item.append({
            "qid": ex.qid,
            "question": ex.question,
            "gold_answers": ex.answers,
            "answer": answer.text,
            "abstained": answer.abstained,
            "is_answerable": ex.is_answerable,
            "exact_match": acc["exact_match"] if acc["answerable"] else None,
            "f1": round(acc["f1"], 4) if acc["answerable"] else None,
            "contains_gold": acc["contains_gold"] if acc["answerable"] else None,
            "recall_at_k": recall,
            "groundedness": (round(fth["groundedness"], 4) if fth["groundedness"] is not None else None),
            "fully_grounded": fth["fully_grounded"],
            "citation_precision": (round(cts["citation_precision"], 4) if cts["citation_precision"] is not None else None),
            "citation_coverage": (round(cts["citation_coverage"], 4) if cts["citation_coverage"] is not None else None),
            "abstention_cell": abst.classify(ex, answer),
            "cited_passage_ids": sorted(answer.cited_passage_ids),
            "context_ids": [c.passage.passage_id for c in answer.contexts],
            "faithfulness_detail": fth["sentences"],
            "citation_detail": cts["details"],
        })

    return EvalReport(
        backend=cfg.backend,
        n_examples=len(pairs),
        recall_k=cfg.eval.recall_k,
        accuracy={
            "exact_match": _mean_or_none(em_scores),
            "f1": _mean_or_none(f1_scores),
            "contains_gold": _mean_or_none(contains_scores),
            "n_scored": len(em_scores),
        },
        retrieval={
            "recall_at_k": _mean_or_none(recall_scores),
            "k": cfg.eval.recall_k,
            "n_scored": len(recall_scores),
        },
        faithfulness={
            "groundedness": _mean_or_none(ground_scores),
            "fully_grounded_rate": _mean_or_none(fully_grounded),
            "n_scored": len(ground_scores),
            "threshold": cfg.eval.faithfulness_threshold,
        },
        citations={
            "citation_precision": _mean_or_none(cite_prec),
            "citation_coverage": _mean_or_none(cite_cov),
            "n_scored": len(cite_prec),
        },
        abstention=abst.aggregate_abstention([(ex, ans) for ex, ans in pairs]),
        per_item=per_item,
    )


class EvalHarness:
    def __init__(self, config: Config, pipeline: QAPipeline | None = None):
        """`pipeline` lets a caller evaluate a specific pipeline (e.g. one built with an
        alternate generator for the case study). Left ``None``, the harness builds the
        default pipeline for the configured backend."""
        self.config = config
        self.pipeline = pipeline if pipeline is not None else QAPipeline(config)
        self.faith_scorer = faith.build_faithfulness_scorer(config.eval, config.backend)

    def run(self, corpus: list[Passage], qa: list[QAExample]) -> EvalReport:
        self.pipeline.index(corpus)
        pairs = [(ex, self.pipeline.answer(ex.question)) for ex in qa]
        return build_report(self.config, self.faith_scorer, pairs)

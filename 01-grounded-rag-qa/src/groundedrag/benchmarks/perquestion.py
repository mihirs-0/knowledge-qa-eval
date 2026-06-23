"""Per-question retrieval harness for the distractor setting.

The global `EvalHarness` indexes one shared corpus. Multi-hop distractor benchmarks are
different: each question carries its *own* ~10 candidate passages, and retrieval must
happen within that set. This harness handles that by holding the heavy components
(embedder, reranker, generator, faithfulness scorer) once and re-indexing only the small
per-question candidate set for each question — so the expensive model loads happen a
single time, not once per question.

It produces `(example, answer)` pairs and hands them to the same `build_report` the
global harness uses, so every metric is defined in exactly one place regardless of
evaluation setting.
"""

from __future__ import annotations

import sys
import time
from typing import Callable

from ..config import Config
from ..eval.faithfulness import build_faithfulness_scorer
from ..eval.harness import EvalReport, build_report
from ..generate import build_generator
from ..retrieve import build_reranker
from ..retrieve.lexical import LexicalRetriever
from ..schema import Passage, RetrievedPassage
from .twowiki import MultiHopDataset


class PerQuestionHarness:
    def __init__(self, config: Config):
        self.config = config
        self.reranker = build_reranker(config.reranker, config.backend)
        self.generator = build_generator(config)
        self.faith_scorer = build_faithfulness_scorer(config.eval, config.backend)
        self._embedder = None
        if config.backend == "neural":
            from ..index import Embedder

            self._embedder = Embedder(
                config.retriever.embedding_model, normalize=config.retriever.normalize
            )

    def _retrieve(self, question: str, passages: list[Passage]) -> list[RetrievedPassage]:
        if self.config.backend == "lexical":
            retriever = LexicalRetriever().index(passages)
        else:
            from ..retrieve.dense import DenseRetriever

            retriever = DenseRetriever(self.config.retriever, embedder=self._embedder).index(passages)

        candidates = retriever.search(question, top_k=self.config.retriever.top_k)
        if self.reranker is not None:
            return self.reranker.rerank(question, candidates, top_k=self.config.reranker.top_k)
        return candidates[: self.config.reranker.top_k]

    def run(self, dataset: MultiHopDataset, progress: bool = True) -> EvalReport:
        pairs = []
        n = len(dataset.examples)
        t0 = time.time()
        for i, ex in enumerate(dataset.examples, start=1):
            contexts = self._retrieve(ex.question, dataset.contexts_by_qid[ex.qid])
            answer = self.generator.generate(ex.question, contexts)
            pairs.append((ex, answer))
            if progress and (i % 10 == 0 or i == n):
                rate = i / (time.time() - t0 + 1e-9)
                print(f"  [{i}/{n}] {rate:.1f} q/s", file=sys.stderr, flush=True)
        return build_report(self.config, self.faith_scorer, pairs)

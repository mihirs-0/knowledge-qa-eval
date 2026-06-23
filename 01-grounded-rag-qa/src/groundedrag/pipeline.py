"""The end-to-end QA pipeline: question in, grounded `Answer` out.

This is the thin wiring layer. All the substance lives in the stage modules; the
pipeline's only jobs are to hold the indexed retriever and to run a question through
retrieve -> (optional) rerank -> generate in order. Keeping it thin is intentional: the
eval harness drives this same object, so anything clever hidden in here would be
invisible to evaluation.
"""

from __future__ import annotations

from .config import Config
from .generate import build_generator
from .retrieve import build_retriever, build_reranker
from .schema import Answer, Passage, RetrievedPassage


class QAPipeline:
    def __init__(self, config: Config, generator=None):
        """Wire the stages together.

        `generator` is an optional override. In production it is left ``None`` and the
        backend's generator is built from config. The eval harness uses the override to
        swap in a *controlled* generator (e.g. a deliberately-ungrounded baseline) while
        holding retrieval and reranking fixed, so a quality difference can be attributed
        to the generator alone.
        """
        self.config = config
        self.retriever = build_retriever(config)
        self.reranker = build_reranker(config.reranker, config.backend)
        self.generator = generator if generator is not None else build_generator(config)
        self._indexed = False

    def index(self, passages: list[Passage]) -> "QAPipeline":
        self.retriever.index(passages)
        self._indexed = True
        return self

    def retrieve(self, question: str) -> list[RetrievedPassage]:
        if not self._indexed:
            raise RuntimeError("QAPipeline.retrieve called before index()")
        candidates = self.retriever.search(question, top_k=self.config.retriever.top_k)
        if self.reranker is not None:
            return self.reranker.rerank(question, candidates, top_k=self.config.reranker.top_k)
        # No reranker: still trim to the count the generator should read.
        return candidates[: self.config.reranker.top_k]

    def answer(self, question: str) -> Answer:
        contexts = self.retrieve(question)
        return self.generator.generate(question, contexts)

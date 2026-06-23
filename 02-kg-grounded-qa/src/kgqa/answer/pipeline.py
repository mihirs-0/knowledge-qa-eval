"""The two answering systems being compared, sharing one generator.

`GraphGroundedQA` answers from a knowledge graph: build the per-question graph from a set
of triples, retrieve the relevant subgraph, linearize it, and generate. `TextRAG` answers
from the raw passages exactly as Move 1 does (dense retrieval + cross-encoder rerank).

Both are handed the **same** generator instance at construction, so a difference in
answer quality is attributable to the context representation (triples vs paragraphs), not
to the model. That shared-generator discipline is the core of a fair graph-vs-text
comparison.
"""

from __future__ import annotations

from groundedrag.config import Config
from groundedrag.schema import Answer, Passage, RetrievedPassage

from ..graph.build import build_graph
from ..graph.retrieve import retrieve_subgraph
from ..schema import Triple
from .linearize import linearize


class GraphGroundedQA:
    def __init__(self, generator, hops: int = 3):
        self.generator = generator
        self.hops = hops

    def answer(self, question: str, triples: list[Triple]) -> tuple[Answer, list[Triple]]:
        """Returns the answer and the subgraph triples it was given (for path-faithfulness)."""
        graph = build_graph(triples)
        subgraph = retrieve_subgraph(question, graph, hops=self.hops)
        contexts = linearize(subgraph)
        answer = self.generator.generate(question, contexts)
        return answer, subgraph


class TextRAG:
    """Dense retrieval + cross-encoder rerank over a question's own passages (Move 1)."""

    def __init__(self, config: Config, generator):
        self.config = config
        self.generator = generator
        self._embedder = None
        from groundedrag.retrieve import build_reranker

        self.reranker = build_reranker(config.reranker, config.backend)
        if config.backend == "neural":
            from groundedrag.index import Embedder

            self._embedder = Embedder(config.retriever.embedding_model, normalize=config.retriever.normalize)

    def _retrieve(self, question: str, passages: list[Passage]) -> list[RetrievedPassage]:
        if self.config.backend == "lexical":
            from groundedrag.retrieve.lexical import LexicalRetriever

            retriever = LexicalRetriever().index(passages)
        else:
            from groundedrag.retrieve.dense import DenseRetriever

            retriever = DenseRetriever(self.config.retriever, embedder=self._embedder).index(passages)
        candidates = retriever.search(question, top_k=self.config.retriever.top_k)
        if self.reranker is not None:
            return self.reranker.rerank(question, candidates, top_k=self.config.reranker.top_k)
        return candidates[: self.config.reranker.top_k]

    def answer(self, question: str, passages: list[Passage]) -> Answer:
        contexts = self._retrieve(question, passages)
        return self.generator.generate(question, contexts)

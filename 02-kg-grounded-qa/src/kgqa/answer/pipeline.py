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
    def __init__(self, generator, hops: int = 2, max_triples: int = 12):
        self.generator = generator
        self.hops = hops
        self.max_triples = max_triples

    def answer(self, question: str, triples: list[Triple]) -> tuple[Answer, list[Triple]]:
        """Returns the answer and the subgraph triples it was given (for path-faithfulness)."""
        graph = build_graph(triples)
        subgraph = retrieve_subgraph(question, graph, hops=self.hops, max_triples=self.max_triples)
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


class HybridQA:
    """Graph + text: give the generator the extracted subgraph *and* the retrieved passages.

    This is the deployable system. Graph-only answering wins on compositional questions but
    loses whenever extraction drops a hop (no fact, no answer). Text-only is the opposite —
    robust recall, weak composition. Feeding both means the distilled triples carry the
    multi-hop chain when extraction got it, and the passages are still there as a fallback
    when it didn't — so the hybrid should never have *less* than text-only to work with.
    """

    def __init__(self, generator, text_rag: "TextRAG", hops: int = 2,
                 max_triples: int = 8, max_passages: int = 4):
        self.generator = generator
        self.text_rag = text_rag
        self.hops = hops
        self.max_triples = max_triples
        self.max_passages = max_passages

    def answer(self, question: str, passages: list[Passage], triples: list[Triple]):
        graph = build_graph(triples)
        subgraph = retrieve_subgraph(question, graph, hops=self.hops, max_triples=self.max_triples)
        triple_ctx = linearize(subgraph)
        text_ctx = self.text_rag._retrieve(question, passages)[: self.max_passages]
        # Triples first (distilled, high-value), then passages (recall fallback).
        answer = self.generator.generate(question, triple_ctx + text_ctx)
        return answer, subgraph

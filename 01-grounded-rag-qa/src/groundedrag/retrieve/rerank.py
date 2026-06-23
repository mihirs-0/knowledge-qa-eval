"""Second-stage reranking.

First-stage retrieval optimises for *recall* — pull a generous candidate set cheaply.
Reranking optimises for *precision at the top* — re-score those candidates with a more
expensive, more accurate model and keep the few the generator will actually read.

Two implementations behind one interface:

* `CrossEncoderReranker` (neural) scores each (query, passage) pair jointly with a
  cross-encoder, which is far more accurate than the bi-encoder's independent encodings
  but too expensive to run over the whole corpus — hence its place in stage two.
* `LexicalReranker` (no downloads) re-scores by token-overlap precision. It is a
  baseline, but it makes the reranking stage observable in the download-free demo, so
  the eval harness can report whether reranking changed the final answer set at all.
"""

from __future__ import annotations

from .lexical import tokenize
from ..config import RerankerConfig
from ..schema import RetrievedPassage


class LexicalReranker:
    """Re-score candidates by query-token coverage (a precision-flavoured signal)."""

    def rerank(self, query: str, candidates: list[RetrievedPassage], top_k: int) -> list[RetrievedPassage]:
        q_terms = set(tokenize(query))
        if not q_terms:
            return candidates[:top_k]
        for c in candidates:
            p_terms = set(tokenize(c.passage.text))
            overlap = len(q_terms & p_terms) / len(q_terms)
            c.reranker_score = overlap
        ranked = sorted(candidates, key=lambda c: c.score, reverse=True)[:top_k]
        for rank, c in enumerate(ranked):
            c.rank = rank
        return ranked


class CrossEncoderReranker:
    """Joint (query, passage) scoring with a cross-encoder."""

    def __init__(self, config: RerankerConfig):
        self.config = config
        self._model = None

    @property
    def model(self):
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:  # pragma: no cover
                raise ImportError(
                    "CrossEncoderReranker needs sentence-transformers. Use the neural "
                    "extras or `reranker.enabled: false` / the lexical backend."
                ) from exc
            self._model = CrossEncoder(self.config.model)
        return self._model

    def rerank(self, query: str, candidates: list[RetrievedPassage], top_k: int) -> list[RetrievedPassage]:
        if not candidates:
            return []
        scores = self.model.predict([(query, c.passage.text) for c in candidates])
        for c, s in zip(candidates, scores):
            c.reranker_score = float(s)
        ranked = sorted(candidates, key=lambda c: c.score, reverse=True)[:top_k]
        for rank, c in enumerate(ranked):
            c.rank = rank
        return ranked


def build_reranker(config: RerankerConfig, backend: str):
    """Factory: pick the reranker that matches the active backend."""
    if not config.enabled:
        return None
    return LexicalReranker() if backend == "lexical" else CrossEncoderReranker(config)

"""Dense retriever — the neural first stage.

Embeds every passage once with a bi-encoder (`Embedder`), stores the vectors in a
`VectorIndex`, and answers a query by embedding it and taking the nearest passages by
cosine similarity. This is the standard dual-encoder retrieval setup (the DPR family):
cheap to query because all passage encoding happens at index time.

It exposes the *same* `index` / `search` interface as `LexicalRetriever`, so the
pipeline and the eval harness are identical regardless of which backend is active. That
symmetry is the point — it lets the harness compare the two retrievers on exactly equal
footing.
"""

from __future__ import annotations

from typing import Iterable

from ..config import RetrieverConfig
from ..index import Embedder, VectorIndex
from ..schema import Passage, RetrievedPassage


class DenseRetriever:
    def __init__(self, config: RetrieverConfig, embedder: Embedder | None = None):
        """`embedder` is an optional shared instance. The per-question multi-hop harness
        re-indexes a fresh 10-passage candidate set for every question; passing one
        shared `Embedder` keeps the model loaded once instead of reloading it per
        question (which would dominate runtime)."""
        self.config = config
        self._embedder = embedder or Embedder(config.embedding_model, normalize=config.normalize)
        self._passages: dict[str, Passage] = {}
        self._index: VectorIndex | None = None

    def index(self, passages: Iterable[Passage]) -> "DenseRetriever":
        passages = list(passages)
        self._passages = {p.passage_id: p for p in passages}
        # Embed the title + body; titles carry strong topical signal for retrieval.
        texts = [f"{p.title}. {p.text}" for p in passages]
        vectors = self._embedder.encode(texts)
        self._index = VectorIndex(dim=vectors.shape[1])
        self._index.add([p.passage_id for p in passages], vectors)
        return self

    def search(self, query: str, top_k: int) -> list[RetrievedPassage]:
        if self._index is None:
            raise RuntimeError("DenseRetriever.search called before index()")
        qvec = self._embedder.encode_one(query)
        hits = self._index.search(qvec, top_k)
        return [
            RetrievedPassage(passage=self._passages[pid], retriever_score=score, rank=rank)
            for rank, (pid, score) in enumerate(hits)
        ]

    def __len__(self) -> int:
        return len(self._passages)

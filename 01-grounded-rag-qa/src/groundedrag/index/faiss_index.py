"""A small vector index abstraction.

Uses FAISS when it is available (the production choice — sub-linear search over
millions of vectors with an IVF/HNSW index), and transparently falls back to an exact
NumPy brute-force search when it is not. The fallback exists so the neural path still
runs on a machine without FAISS; for the corpus sizes this demo uses, exact search is
instant anyway.

Both paths use **inner product** as the similarity, which equals cosine similarity
because `Embedder` returns L2-normalised vectors.

`SCALING.md` covers how the flat index here becomes a sharded IVF/HNSW index at 10M+
passages; the interface (`add` / `search`) does not change.
"""

from __future__ import annotations

import numpy as np


class VectorIndex:
    def __init__(self, dim: int):
        self.dim = dim
        self._ids: list[str] = []
        self._faiss = None
        self._matrix: np.ndarray | None = None  # used only by the numpy fallback
        try:
            import faiss  # noqa: F401

            self._faiss_mod = faiss
            self._faiss = faiss.IndexFlatIP(dim)
        except ImportError:
            self._faiss_mod = None  # numpy fallback

    @property
    def backend(self) -> str:
        return "faiss" if self._faiss is not None else "numpy"

    def add(self, ids: list[str], vectors: np.ndarray) -> None:
        if vectors.shape[1] != self.dim:
            raise ValueError(f"expected dim {self.dim}, got {vectors.shape[1]}")
        self._ids.extend(ids)
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        if self._faiss is not None:
            self._faiss.add(vectors)
        else:
            self._matrix = vectors if self._matrix is None else np.vstack([self._matrix, vectors])

    def search(self, query: np.ndarray, top_k: int) -> list[tuple[str, float]]:
        """Return up to `top_k` (passage_id, score) pairs, highest score first."""
        if not self._ids:
            return []
        top_k = min(top_k, len(self._ids))
        query = np.ascontiguousarray(query.reshape(1, -1), dtype=np.float32)
        if self._faiss is not None:
            scores, idxs = self._faiss.search(query, top_k)
            return [(self._ids[i], float(s)) for i, s in zip(idxs[0], scores[0]) if i != -1]
        # NumPy fallback: exact inner-product search.
        sims = (self._matrix @ query.T).ravel()
        top = np.argpartition(-sims, top_k - 1)[:top_k]
        top = top[np.argsort(-sims[top])]
        return [(self._ids[i], float(sims[i])) for i in top]

    def __len__(self) -> int:
        return len(self._ids)

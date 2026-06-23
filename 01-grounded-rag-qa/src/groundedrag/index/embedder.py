"""Sentence embedding for the neural retrieval path.

A thin wrapper around `sentence-transformers` whose only jobs are: load the model
lazily (so importing the package costs nothing), batch the encode calls, and guarantee
L2-normalised vectors so the index can treat inner product as cosine similarity.

The import of `sentence_transformers` is deferred to first use on purpose — the lexical
backend never touches this file, and we do not want a missing optional dependency to
break `import groundedrag`.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


class Embedder:
    def __init__(self, model_name: str, normalize: bool = True, batch_size: int = 64):
        self.model_name = model_name
        self.normalize = normalize
        self.batch_size = batch_size
        self._model = None

    @property
    def model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:  # pragma: no cover
                raise ImportError(
                    "The neural backend needs sentence-transformers. Install the neural "
                    "extras (`pip install -r requirements-neural.txt`) or use "
                    "`backend: lexical`."
                ) from exc
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Return an (n, dim) float32 matrix of embeddings for `texts`."""
        vecs = self.model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(vecs, dtype=np.float32)

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode([text])[0]

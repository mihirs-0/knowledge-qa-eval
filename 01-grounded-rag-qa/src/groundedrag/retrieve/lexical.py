"""TF-IDF retriever — pure Python, zero downloads.

This is the first-stage retriever for the ``lexical`` backend. It is deliberately
written with nothing but the standard library so that the whole pipeline, and the eval
harness on top of it, runs on any machine in seconds. It is not meant to compete with a
dense retriever on quality — it is meant to make the *evaluation* reproducible, and to
be a clean baseline the neural path can be measured against.

It implements smoothed TF-IDF with cosine similarity over L2-normalised sparse vectors.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable

from ..schema import Passage, RetrievedPassage

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class LexicalRetriever:
    """In-memory TF-IDF index over a passage collection."""

    def __init__(self) -> None:
        self._passages: dict[str, Passage] = {}
        self._vectors: dict[str, dict[str, float]] = {}  # passage_id -> {term: weight}
        self._idf: dict[str, float] = {}
        self._n_docs = 0

    def index(self, passages: Iterable[Passage]) -> "LexicalRetriever":
        passages = list(passages)
        self._passages = {p.passage_id: p for p in passages}
        self._n_docs = len(passages)

        # Document frequency per term.
        df: Counter[str] = Counter()
        tokenized: dict[str, list[str]] = {}
        for p in passages:
            toks = tokenize(f"{p.title} {p.text}")
            tokenized[p.passage_id] = toks
            for term in set(toks):
                df[term] += 1

        # Smoothed IDF.
        self._idf = {
            term: math.log((self._n_docs + 1) / (count + 1)) + 1.0
            for term, count in df.items()
        }

        # Per-passage L2-normalised TF-IDF vectors.
        for pid, toks in tokenized.items():
            self._vectors[pid] = self._vectorize(toks)
        return self

    def _vectorize(self, tokens: list[str]) -> dict[str, float]:
        tf = Counter(tokens)
        if not tf:
            return {}
        vec = {term: count * self._idf.get(term, 0.0) for term, count in tf.items()}
        norm = math.sqrt(sum(w * w for w in vec.values())) or 1.0
        return {term: w / norm for term, w in vec.items()}

    def search(self, query: str, top_k: int) -> list[RetrievedPassage]:
        qvec = self._vectorize(tokenize(query))
        if not qvec:
            return []
        scored: list[tuple[str, float]] = []
        for pid, pvec in self._vectors.items():
            # Iterate the smaller vector for the dot product.
            small, large = (qvec, pvec) if len(qvec) < len(pvec) else (pvec, qvec)
            score = sum(w * large.get(term, 0.0) for term, w in small.items())
            if score > 0.0:
                scored.append((pid, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        results = []
        for rank, (pid, score) in enumerate(scored[:top_k]):
            results.append(
                RetrievedPassage(passage=self._passages[pid], retriever_score=score, rank=rank)
            )
        return results

    def __len__(self) -> int:
        return self._n_docs

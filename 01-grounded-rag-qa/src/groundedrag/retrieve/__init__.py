"""Retrieval: question -> ranked candidate passages.

A first-stage retriever (dense or lexical) pulls a generous candidate set; an optional
second-stage reranker sharpens the top. Both stages share one interface so the rest of
the system is backend-agnostic.

`build_retriever` is the only thing callers need: hand it a `Config` and it returns the
retriever that matches `config.backend`.
"""

from ..config import Config
from .lexical import LexicalRetriever
from .rerank import build_reranker

__all__ = ["build_retriever", "build_reranker", "LexicalRetriever"]


def build_retriever(config: Config):
    """Construct the first-stage retriever for the configured backend."""
    if config.backend == "lexical":
        return LexicalRetriever()
    if config.backend == "neural":
        from .dense import DenseRetriever  # deferred: avoids importing torch on the lexical path

        return DenseRetriever(config.retriever)
    raise ValueError(f"unknown backend {config.backend!r}; expected 'lexical' or 'neural'")

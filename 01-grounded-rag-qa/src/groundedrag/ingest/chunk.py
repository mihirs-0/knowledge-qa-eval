"""Document chunking — pure functions, no heavy dependencies.

Why chunking is a quality decision, not a formatting detail: the chunk is the unit of
evidence. If a chunk is too big, the grounding signal is diluted and citations point at
a paragraph when they should point at a sentence. If it is too small, a fact that spans
two sentences gets split and no single passage supports the answer. So chunking is
sized in *words with overlap*, and the overlap exists specifically so a claim that
straddles a boundary still lands wholly inside at least one chunk.

This logic is deliberately dependency-free so it can run identically in a unit test, in
the laptop demo, and inside a Spark executor (`spark_ingest.py` imports
`chunk_document` directly).
"""

from __future__ import annotations

import re
from typing import Iterator

from ..schema import Passage

_WORD_RE = re.compile(r"\S+")
_WS_RE = re.compile(r"\s+")


def normalize_whitespace(text: str) -> str:
    """Collapse runs of whitespace and strip — keeps chunk sizing meaningful."""
    return _WS_RE.sub(" ", text).strip()


def chunk_document(
    text: str,
    *,
    chunk_size: int = 120,
    overlap: int = 30,
) -> list[str]:
    """Split `text` into overlapping word-windows.

    Args:
        text: the document body.
        chunk_size: target window length in whitespace-delimited tokens.
        overlap: how many tokens consecutive windows share. Must be < chunk_size,
            otherwise the window never advances.

    Returns:
        A list of chunk strings. A short document yields a single chunk.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")

    text = normalize_whitespace(text)
    if not text:
        return []

    words = _WORD_RE.findall(text)
    if len(words) <= chunk_size:
        return [text]

    step = chunk_size - overlap
    chunks: list[str] = []
    for start in range(0, len(words), step):
        window = words[start : start + chunk_size]
        if not window:
            break
        chunks.append(" ".join(window))
        if start + chunk_size >= len(words):
            break  # last window already reached the end; don't emit a tail duplicate
    return chunks


def passages_from_record(
    record: dict,
    *,
    chunk_size: int = 120,
    overlap: int = 30,
) -> Iterator[Passage]:
    """Turn one source document record into a stream of `Passage` objects.

    Expected record keys: ``doc_id``, ``title``, ``text``; optional ``url``.
    Passage ids are derived deterministically as ``{doc_id}::{n}`` so re-ingesting the
    same corpus produces identical ids — which keeps gold passage labels stable across
    runs.
    """
    doc_id = str(record["doc_id"])
    title = record.get("title", "")
    url = record.get("url")
    body = record.get("text", "")

    for i, chunk in enumerate(chunk_document(body, chunk_size=chunk_size, overlap=overlap)):
        yield Passage(
            passage_id=f"{doc_id}::{i}",
            doc_id=doc_id,
            title=title,
            text=chunk,
            url=url,
        )

"""Ingestion: raw documents -> clean, retrievable passages.

`chunk.py` holds the pure, dependency-free chunking logic and is the unit that gets
tested. `spark_ingest.py` wraps that same logic in a PySpark job so the identical
chunking runs over a 10M+ passage dump on a cluster — the laptop path and the cluster
path call the same function, so they cannot drift apart.
"""

from .chunk import chunk_document, passages_from_record

__all__ = ["chunk_document", "passages_from_record"]

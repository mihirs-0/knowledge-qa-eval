"""Indexing: passages -> embeddings -> a searchable vector index.

Only the *neural* retrieval path uses this package. The lexical path
(`retrieve/lexical.py`) builds its own in-memory TF-IDF index and needs nothing here,
which is what keeps the download-free demo download-free.
"""

from .embedder import Embedder
from .faiss_index import VectorIndex

__all__ = ["Embedder", "VectorIndex"]

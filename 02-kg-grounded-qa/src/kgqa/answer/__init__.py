"""Answering systems: graph-grounded and text-only, sharing one generator."""
from .pipeline import GraphGroundedQA, TextRAG
from .linearize import linearize

__all__ = ["GraphGroundedQA", "TextRAG", "linearize"]

"""kgqa — knowledge-graph-grounded multi-hop QA, compared against text-only RAG.

Built on top of the `groundedrag` package (Project 1): it reuses that project's
generator, 2WikiMultiHop loader, and correctness metrics, and adds the graph layer —
triple extraction, graph construction, subgraph retrieval, and per-hop path-faithfulness.
The deliverable is a measured answer to "where does graph grounding beat text-only RAG?",
sliced by hop count, with a gold-triple ceiling and an extracted-triple real number whose
gap is the extraction tax.
"""
from .dataset import load_2wiki_kg
from .schema import KGExample, Triple

__all__ = ["load_2wiki_kg", "KGExample", "Triple"]

"""Comparison harness + path-faithfulness (per-hop grounding the graph enables)."""
from .compare import run_comparison
from .path_faithfulness import path_faithfulness

__all__ = ["run_comparison", "path_faithfulness"]

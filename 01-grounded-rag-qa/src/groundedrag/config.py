"""Configuration loading.

Nothing important is hard-coded. The whole pipeline is driven by a YAML file
(`config/default.yaml`) that is parsed into typed dataclasses here, so a reviewer can
see every knob in one place and an experiment is reproducible from its config alone.

The `backend` field is the single most important switch:

* ``backend: lexical`` runs the entire pipeline with zero model downloads — a
  deterministic TF-IDF retriever, an extractive generator, and a lexical-entailment
  faithfulness check. This is what makes the demo and the headline case study
  reproducible on any laptop in seconds, and what the unit tests run against.
* ``backend: neural`` swaps in a dense retriever (sentence-transformers), a
  cross-encoder reranker, a FLAN-T5 generator, and an NLI-based faithfulness model.
  Identical interfaces, identical eval harness — only the components change.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from typing import Any

try:
    import yaml
except ImportError:  # pragma: no cover - yaml is a light dependency, but degrade gracefully
    yaml = None


@dataclass
class RetrieverConfig:
    top_k: int = 20                       # candidates pulled by first-stage retrieval
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    normalize: bool = True                # L2-normalize embeddings -> cosine via inner product


@dataclass
class RerankerConfig:
    enabled: bool = True
    top_k: int = 5                        # passages kept after reranking, fed to the generator
    model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@dataclass
class GeneratorConfig:
    model: str = "google/flan-t5-base"    # ties to prior FLAN-T5 work; small enough to run on CPU
    max_input_tokens: int = 1024
    max_new_tokens: int = 128
    # Abstention threshold: if the generator's grounding confidence falls below this,
    # it must answer "I don't know" instead of guessing. See generate/generator.py.
    abstain_threshold: float = 0.30
    # Ask the generator to expose its chain of facts before the answer. Makes multi-hop
    # grounding measurable (each hop becomes a checkable sentence); needs a capable model.
    expose_reasoning: bool = False


@dataclass
class EvalConfig:
    # NLI entailment probability above which a sentence counts as "grounded" in its
    # evidence. Lexical backend uses a token-overlap proxy with the same threshold.
    faithfulness_threshold: float = 0.50
    # A retrieved set "covers" the question if recall@k hits at this k.
    recall_k: int = 10
    nli_model: str = "cross-encoder/nli-deberta-v3-base"


@dataclass
class Config:
    backend: str = "lexical"              # "lexical" (no downloads) | "neural"
    corpus_path: str = "data/sample/corpus.jsonl"
    qa_path: str = "data/sample/qa.jsonl"
    index_dir: str = "artifacts/index"
    retriever: RetrieverConfig = field(default_factory=RetrieverConfig)
    reranker: RerankerConfig = field(default_factory=RerankerConfig)
    generator: GeneratorConfig = field(default_factory=GeneratorConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    @staticmethod
    def _build(cls: type, data: dict[str, Any]):
        """Construct a dataclass from a dict, ignoring unknown keys with a clear error."""
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown config keys for {cls.__name__}: {sorted(unknown)}")
        return cls(**data)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Config":
        data = dict(data or {})
        nested = {
            "retriever": RetrieverConfig,
            "reranker": RerankerConfig,
            "generator": GeneratorConfig,
            "eval": EvalConfig,
        }
        kwargs: dict[str, Any] = {}
        for key, sub_cls in nested.items():
            if key in data:
                kwargs[key] = cls._build(sub_cls, data.pop(key) or {})
        # Whatever remains are top-level scalar fields.
        top_known = {f.name for f in fields(cls)} - set(nested)
        unknown = set(data) - top_known
        if unknown:
            raise ValueError(f"Unknown top-level config keys: {sorted(unknown)}")
        kwargs.update(data)
        return cls(**kwargs)

    @classmethod
    def load(cls, path: str | None = None) -> "Config":
        """Load config from YAML; fall back to all-defaults if no path/file given.

        The default backend is ``lexical`` precisely so that ``Config.load()`` with no
        arguments yields a fully runnable, download-free system.
        """
        if path is None or not os.path.exists(path):
            return cls()
        if yaml is None:
            raise RuntimeError(
                "PyYAML is required to load a config file. `pip install pyyaml`, "
                "or call Config() for defaults."
            )
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        return cls.from_dict(data)

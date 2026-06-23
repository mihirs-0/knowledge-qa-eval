"""groundedrag — a retrieval-augmented QA system with a quality-evaluation harness.

The package is organised by concern, mirroring the stages of the pipeline:

    ingest/    raw documents  -> clean, chunked passages (Spark at scale)
    index/     passages       -> embeddings + a searchable index
    retrieve/  question       -> ranked candidate passages (dense -> rerank)
    generate/  question+ctx   -> a grounded, cited, possibly-abstaining answer
    eval/      answers        -> faithfulness / citation / abstention / accuracy report

`pipeline.py` wires the runtime stages together; `eval/harness.py` wires the
evaluation stages together. Read `schema.py` first — it defines the records that flow
between every stage.
"""

from .config import Config
from .schema import Answer, Citation, Passage, QAExample, RetrievedPassage

__all__ = [
    "Config",
    "Answer",
    "Citation",
    "Passage",
    "QAExample",
    "RetrievedPassage",
]

__version__ = "0.1.0"

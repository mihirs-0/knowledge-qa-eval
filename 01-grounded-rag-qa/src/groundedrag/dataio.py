"""Reading the corpus and the labelled QA set from JSONL.

JSONL is the interchange format throughout: one JSON object per line, streamable, and
the exact shape a Spark job writes out. These loaders are the boundary between "bytes on
disk" and the typed records in `schema.py`.
"""

from __future__ import annotations

import json
from typing import Iterator

from .schema import Passage, QAExample


def _read_jsonl(path: str) -> Iterator[dict]:
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_corpus(path: str) -> list[Passage]:
    """Load already-chunked passages.

    Accepts either pre-chunked passage records (with ``passage_id``/``text``) or raw
    document records (with ``doc_id``/``text``), chunking the latter on the fly so the
    same loader serves both the sample corpus and a Spark-produced passage dump.
    """
    from .ingest import passages_from_record

    passages: list[Passage] = []
    for rec in _read_jsonl(path):
        if "passage_id" in rec:
            passages.append(
                Passage(
                    passage_id=str(rec["passage_id"]),
                    doc_id=str(rec.get("doc_id", rec["passage_id"])),
                    title=rec.get("title", ""),
                    text=rec["text"],
                    url=rec.get("url"),
                )
            )
        else:
            passages.extend(passages_from_record(rec))
    return passages


def load_qa(path: str) -> list[QAExample]:
    examples: list[QAExample] = []
    for rec in _read_jsonl(path):
        examples.append(
            QAExample(
                qid=str(rec.get("qid", len(examples))),
                question=rec["question"],
                answers=rec.get("answers", []),
                gold_passage_ids=rec.get("gold_passage_ids", []),
                is_answerable=rec.get("is_answerable", True),
            )
        )
    return examples

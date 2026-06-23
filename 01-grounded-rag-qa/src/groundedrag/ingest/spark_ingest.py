"""Distributed ingestion + embedding with PySpark.

This is the production-scale path. The laptop demo chunks a few thousand passages in
process; this job chunks and embeds **10M+** passages across a cluster. Crucially it
imports `chunk_document` from `chunk.py` — the *same* function the demo and the unit
tests use — so the chunking can never silently differ between scales.

Run (cluster):

    spark-submit \
        --master yarn \
        --conf spark.executor.memory=8g \
        --conf spark.sql.shuffle.partitions=512 \
        src/groundedrag/ingest/spark_ingest.py \
        --input  s3://corpus/wikipedia/*.parquet \
        --output s3://corpus/wikipedia-passages/ \
        --embed  --embedding-model sentence-transformers/all-MiniLM-L6-v2 \
        --chunk-size 120 --overlap 30

Run (local smoke test, no cluster):

    spark-submit src/groundedrag/ingest/spark_ingest.py \
        --input data/sample/corpus.jsonl --output artifacts/spark_passages/ \
        --chunk-size 120 --overlap 30

Design notes for reviewers:

* **Why Spark and not a for-loop.** Chunking is embarrassingly parallel, but embedding
  is the expensive part and is GPU/CPU-bound per record. The job partitions the corpus,
  loads the embedding model **once per partition** (`mapPartitions`, not `map`), and
  amortises model load and batching across thousands of passages. This is the difference
  between a job that finishes and one that reloads a model 10M times.
* **Output is columnar Parquet**, partitioned for downstream index sharding. The vector
  column is written alongside the text so the index builder is a pure read — no second
  embedding pass.
* **Determinism.** Passage ids are content-derived (`{doc_id}::{n}`), so reruns are
  idempotent and gold-passage labels stay valid.

The functions are importable so the chunking step can be unit-tested without a
SparkSession; `main()` only runs under `spark-submit`.
"""

from __future__ import annotations

import argparse
from typing import Iterable, Iterator

# Reuse the exact chunker the rest of the system uses. No second implementation.
from .chunk import chunk_document, normalize_whitespace


def _explode_to_passages(rows: Iterable, chunk_size: int, overlap: int) -> Iterator[dict]:
    """Map a partition of document rows to a stream of passage rows.

    Kept as a free function so it can be exercised with plain dicts in a test, with no
    Spark in the loop.
    """
    for row in rows:
        doc_id = str(row["doc_id"])
        title = row.get("title", "") if isinstance(row, dict) else (row["title"] or "")
        url = (row.get("url") if isinstance(row, dict) else getattr(row, "url", None))
        body = row.get("text", "") if isinstance(row, dict) else (row["text"] or "")
        for i, chunk in enumerate(chunk_document(body, chunk_size=chunk_size, overlap=overlap)):
            yield {
                "passage_id": f"{doc_id}::{i}",
                "doc_id": doc_id,
                "title": title,
                "url": url,
                "text": chunk,
            }


def _embed_partition(rows: Iterable, model_name: str, batch_size: int = 256) -> Iterator[dict]:
    """Embed a partition's worth of passage rows, loading the model exactly once.

    The model load lives here, inside the executor, on purpose: the driver never holds
    the model and it is not re-loaded per record. Embeddings are L2-normalised so the
    downstream index can use inner-product as cosine similarity.
    """
    from sentence_transformers import SentenceTransformer  # imported on the executor

    model = SentenceTransformer(model_name)
    buffer: list[dict] = []

    def flush() -> Iterator[dict]:
        if not buffer:
            return
        vectors = model.encode(
            [r["text"] for r in buffer],
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        for r, v in zip(buffer, vectors):
            out = dict(r)
            out["embedding"] = [float(x) for x in v]
            yield out
        buffer.clear()

    for row in rows:
        buffer.append(row)
        if len(buffer) >= batch_size:
            yield from flush()
    yield from flush()


def main() -> None:  # pragma: no cover - requires a SparkSession
    from pyspark.sql import SparkSession

    parser = argparse.ArgumentParser(description="Distributed corpus chunking + embedding.")
    parser.add_argument("--input", required=True, help="JSONL or Parquet of documents.")
    parser.add_argument("--output", required=True, help="Output directory for passage Parquet.")
    parser.add_argument("--chunk-size", type=int, default=120)
    parser.add_argument("--overlap", type=int, default=30)
    parser.add_argument("--embed", action="store_true", help="Also compute embeddings.")
    parser.add_argument("--embedding-model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--repartition", type=int, default=None,
                        help="Repartition before chunking to control parallelism.")
    args = parser.parse_args()

    spark = SparkSession.builder.appName("groundedrag-ingest").getOrCreate()

    reader = spark.read
    docs = reader.json(args.input) if args.input.endswith((".jsonl", ".json")) \
        else reader.parquet(args.input)

    if args.repartition:
        docs = docs.repartition(args.repartition)

    chunk_size, overlap = args.chunk_size, args.overlap
    passages = docs.rdd.mapPartitions(
        lambda part: _explode_to_passages((r.asDict() for r in part), chunk_size, overlap)
    )

    if args.embed:
        model_name = args.embedding_model
        passages = passages.mapPartitions(lambda part: _embed_partition(part, model_name))

    df = spark.createDataFrame(passages)
    df.write.mode("overwrite").parquet(args.output)

    n = df.count()
    print(f"[groundedrag] wrote {n:,} passages to {args.output}")
    spark.stop()


if __name__ == "__main__":  # pragma: no cover
    main()

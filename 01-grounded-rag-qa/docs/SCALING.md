# Scaling: from a laptop demo to 10M+ passages

The repo runs end-to-end on a sampled corpus with small components so every claim is
reproducible in seconds. This document is the honest accounting of what changes between
that and a production-scale system over 10M+ Wikipedia passages, and where in the code
each change lands. The principle throughout: **the interfaces don't change, only the
implementations behind them.**

## What stays the same

- **Record contracts** (`schema.py`) — `Passage`, `RetrievedPassage`, `Answer` are
  scale-independent.
- **Chunking logic** (`ingest/chunk.py`) — the *same* `chunk_document` function runs in
  the unit test, the laptop demo, and the Spark executor. This is deliberate: chunking
  that differed between scales would silently invalidate every downstream label.
- **The eval harness** (`eval/`) — identical. Faithfulness, citations, and abstention are
  defined per-answer and don't care how big the corpus is.
- **The retrieve/rerank/generate interfaces** — a 10M-passage FAISS index and the demo's
  NumPy fallback expose the same `add`/`search`; the pipeline is unchanged.

## What changes, stage by stage

### Ingestion — laptop loop → Spark job

| | Demo | Production |
|---|---|---|
| Driver | in-process loop over a JSONL file | `spark_ingest.py` via `spark-submit` on YARN/k8s |
| Input | `data/sample/corpus.jsonl` (12 passages) | `s3://corpus/wikipedia/*.parquet` (millions of docs) |
| Embedding | none needed (lexical) or in-process | `mapPartitions`, model loaded **once per partition** |
| Output | in-memory | partitioned Parquet with a vector column |

The single most important production detail is in
[`spark_ingest.py`](../src/groundedrag/ingest/spark_ingest.py): embedding is done with
`mapPartitions`, not `map`, so the embedding model is loaded **once per partition** and
batched across thousands of passages. The difference between that and the naive `map` is
the difference between a job that finishes and one that reloads a model 10M times. The
output is columnar Parquet with the embedding written alongside the text, so the index
builder is a pure read — no second embedding pass.

```bash
spark-submit --master yarn --conf spark.executor.memory=8g \
  src/groundedrag/ingest/spark_ingest.py \
  --input s3://corpus/wikipedia/*.parquet --output s3://corpus/wikipedia-passages/ \
  --embed --embedding-model sentence-transformers/all-MiniLM-L6-v2 \
  --chunk-size 120 --overlap 30
```

### Indexing — exact search → ANN

| | Demo | Production |
|---|---|---|
| Index | `IndexFlatIP` / exact NumPy scan | IVF or HNSW (FAISS), sharded |
| Cost | O(N) per query, fine at N≈10³ | sub-linear; O(N) is hopeless at N≈10⁷ |
| Memory | one process | sharded across hosts; quantized vectors (PQ/SQ) to fit |

`faiss_index.py` already isolates this behind `VectorIndex`. The production change is the
index *factory string* (`IndexIVFFlat`, `IndexHNSWFlat`, or a PQ-compressed variant) plus
sharding by passage id; `add`/`search` are unchanged, so retrieval, reranking, and eval
code are untouched.

### Generation — small CPU model → served GPU model

This is the seam to **Project 3** (serving & latency). The demo runs FLAN-T5-base on CPU;
production serves a larger generator under QPS, where quantization (INT8/INT4) and
KV-cache reuse trade a measured amount of quality for latency. Project 3 plots that
quality-vs-latency curve so the trade-off is a number, not an assumption.

### Evaluation — full set → stratified sample + CI

At demo scale the harness scores every item. At production scale you evaluate on a
**stratified, frozen** eval set (by question type, answerability, and source domain) and
track the four axes over time, gating releases on grounding and hallucination — not just
accuracy. The per-item output the harness already emits is exactly the granularity needed
to compute confidence intervals and slice metrics by stratum.

## Known demo-scale simplifications (stated plainly)

- The lexical backend's TF-IDF retriever and lexical-entailment grounding are
  **baselines**, not SOTA; they exist to make the *evaluation* reproducible. The neural
  backend is the real system.
- The sample corpus is curated and small, so retrieval recall is trivially 100%. At scale
  recall is the hard part and the reason first-stage retrieval is recall-tuned.
- Thresholds are fixed defaults; production would tune them on a dev set and report a
  risk–coverage curve.

None of these change the *shape* of the system or the meaning of the metrics — which is
why the demo is a faithful miniature of the production design rather than a different
thing wearing its name.

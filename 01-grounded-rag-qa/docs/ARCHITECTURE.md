# Architecture

This document explains *why the pipeline is shaped the way it is*, stage by stage. The
code is small and readable; this is the context a reviewer needs to follow the decisions
without having watched me make them.

## The data flow

```
raw docs ──ingest──► passages ──index──► vectors/TF-IDF
                                              │
question ──────────────────────────────────► retriever ──► rerank ──► generator ──► Answer ──► eval
```

Everything that flows between stages is one of the small records in
[`schema.py`](../src/groundedrag/schema.py): `Passage`, `RetrievedPassage`, `Citation`,
`Answer`, `QAExample`. Reading that file first makes the rest of the system obvious,
because every stage's input and output is named there.

## Stage 1 — Ingestion (`ingest/`)

**Job:** turn documents into the *unit of evidence*, the passage.

The key decision is chunking, and it is a quality decision, not a formatting one. The
chunk is what gets retrieved, cited, and grounded against. Too large and the grounding
signal is diluted and a citation points at a paragraph when it should point at a
sentence; too small and a fact spanning two sentences is split so no single passage
supports the answer. We chunk into **overlapping word-windows** (default 120 words,
30-word overlap). The overlap exists specifically so a claim straddling a boundary still
lands wholly inside at least one chunk.

Passage ids are content-derived (`{doc_id}::{n}`), which makes ingestion **idempotent**:
re-running over the same corpus yields identical ids, so gold-passage labels stay valid
across runs. This matters more than it looks — non-deterministic ids silently invalidate
your retrieval-recall labels.

`chunk.py` is pure and dependency-free; `spark_ingest.py` imports the *same*
`chunk_document` function and runs it inside a PySpark job (see
[SCALING.md](SCALING.md)). The laptop path and the cluster path therefore cannot drift.

## Stage 2 — Indexing (`index/`)

**Job:** make passages searchable. (Neural path only; the lexical retriever builds its
own in-memory TF-IDF index.)

`embedder.py` wraps a sentence-transformers bi-encoder and **L2-normalizes** every
vector, which lets the index treat inner product as cosine similarity.
`faiss_index.py` wraps FAISS when present and falls back to exact NumPy search when not,
behind one `add`/`search` interface. At demo scale exact search is instant; at 10M+
passages this becomes a sharded IVF/HNSW index — the interface does not change.

## Stage 3 — Retrieval + reranking (`retrieve/`)

**Job:** given a question, surface the few passages most likely to contain the answer.

This is two stages on purpose — the classic recall/precision split:

1. **First-stage retrieval** (dense bi-encoder or TF-IDF) optimizes **recall**. It is
   cheap per query because, for the dense path, all passage encoding happened at index
   time. Pull a generous candidate set (default top-20).
2. **Reranking** (a cross-encoder) optimizes **precision at the top**. A cross-encoder
   scores each `(query, passage)` pair *jointly*, which is far more accurate than the
   bi-encoder's independent encodings but far too expensive to run over the whole corpus
   — hence stage two, over only the 20 candidates. Keep the top-5 for the generator.

`RetrievedPassage` keeps the first-stage and rerank scores separately, so the eval layer
can answer "did the reranker actually change the ordering, or is it cosmetic?" — a real
cost/quality question.

## Stage 4 — Generation (`generate/`)

**Job:** answer the question from the retrieved passages — grounded, cited, and willing
to abstain.

The generator's contract is stricter than "produce fluent text", and the contract is
written in plain language in [`prompts.py`](../src/groundedrag/generate/prompts.py):

1. Answer **only** from the numbered passages (grounding).
2. Mark each claim with the passage number(s) that support it, e.g. `[2]` (citation).
3. If the passages don't contain the answer, say exactly "I don't know." (abstention).

Those three obligations map one-to-one onto the three quality metrics, so the thing the
generator is asked to do and the thing the harness measures can't drift apart.

Two implementations:

- **`ExtractiveGenerator`** (lexical): selects the best-supported sentence from the
  top passage and cites it. Its abstention is grounded in **evidence coverage** — if the
  retrieved passages don't cover the question's content words above a threshold, it
  refuses rather than surfacing a weakly-related sentence.
- **`Seq2SeqGenerator`** (neural): prompts FLAN-T5 with the contract, parses the
  citations it emits, and abstains when the model says "I don't know." *or* when the top
  retrieval score is below threshold (a guard against fluent-but-ungrounded answers).

Citation **parsing** lives with the generator (it knows the format it produced);
citation **verification** lives in the eval layer (which must not trust the generator's
bookkeeping). That separation is deliberate.

## Stage 5 — Evaluation (`eval/`)

**Job:** score each answer along correctness, faithfulness, citations, and abstention,
and aggregate into one report. This is the subject of its own document:
[EVAL_METHODOLOGY.md](EVAL_METHODOLOGY.md).

## Cross-cutting: the backend switch

A single config field, `backend: lexical | neural`, selects every component. The
factories (`build_retriever`, `build_reranker`, `build_generator`,
`build_faithfulness_scorer`) are the only place the switch is read; nothing downstream
knows which backend is active. This is what lets the eval harness run identically over
both, and what keeps the whole system reproducible-by-default on the lexical path.

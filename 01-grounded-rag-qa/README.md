# Project 1 — Grounded RAG QA + Quality Eval Harness

> **The keystone.** A retrieval-augmented question-answering system end to end —
> retriever → reranker → grounded generator — *and* the evaluation layer that catches
> the failures answer-accuracy hides: ungrounded claims, wrong citations, and confident
> answers to unanswerable questions.

This is the project to read if you read only one. It closes the biggest gap in my
background for a knowledge-Q&A role (retrieval) while showcasing the thing I do best
(evaluation), in a single artifact.

| Maps to this requirement | Where |
|--------------------------|-------|
| RAG-based generative AI | the whole pipeline (`retrieve/`, `generate/`) |
| Knowledge Q&A | open-domain QA over a passage corpus |
| Evaluation of answer quality | the eval harness (`eval/`) — the centerpiece |
| Large-scale ingestion (Spark) | `ingest/spark_ingest.py`, [`docs/SCALING.md`](docs/SCALING.md) |
| Transformer generation (FLAN-T5) | the neural generator |

---

## The 30-second version

A QA system can be **right and untrustworthy at the same time**. It can produce the
correct answer string while citing a passage that doesn't support it, or while padding
the answer with confident detail that appears in no source, or by answering a question
the evidence cannot actually settle. Exact-match scores all of those as wins.

This project builds the retrieval system *and* the harness that scores what exact-match
can't: **faithfulness** (is each claim entailed by the evidence?), **citation accuracy**
(do the citations point at passages that actually support the claim?), and
**abstention** (does it refuse when it should?).

The headline result, computed by the harness in this repo and reproducible in seconds:

| Metric | Grounded RAG | Confident-but-ungrounded system |
|--------|:---:|:---:|
| **Answer correctness** (contains gold) | **100%** | **100%** |
| Groundedness | 100% | **0%** |
| Citation precision | 100% | **0%** |
| Hallucination rate (on unanswerable Qs) | 0% | **100%** |

Two systems, **identical answer accuracy**, opposite trustworthiness. Plain accuracy
rated them the same; the quality harness pulls them apart. That gap is the product.
([full results & methodology →](docs/RESULTS.md))

### From toy corpus to a real benchmark (Move 1)

The case study above proves the *harness* on a controlled corpus. The same harness then
runs against a real, external, multi-hop benchmark — **2WikiMultiHopQA** — with a real
generator (**FLAN-T5-large**), dense retrieval, and a cross-encoder reranker, plus
**gold-stripped abstention probes** that re-activate the hallucination axis. This is the
step that turns the headline into measured numbers on data I did not write.

It runs behind a flag, so the five-second demo stays untouched:

```bash
pip install -r requirements-neural.txt
make bench      # writes results/neural.json
```

The run produced both a clean finding (hallucination under missing evidence) and a
*methods* finding I chose to surface rather than hide — single-step NLI faithfulness has a
real blind spot for compositional multi-hop answers, which is itself the argument for the
knowledge-graph project (Move 2). Full write-up:
[**docs/BENCHMARK_2WIKI.md**](docs/BENCHMARK_2WIKI.md).

---

## Run it (no downloads, ~5 seconds)

The default backend is `lexical`: TF-IDF retrieval, extractive generation, and
lexical-entailment grounding — **zero model downloads**, so the whole thing, including
the case study above, runs on any laptop immediately.

```bash
cd 01-grounded-rag-qa
pip install -r requirements.txt        # just pyyaml + numpy

make ask Q="Who founded information theory?"   # answer one question, with evidence
make eval                                       # full quality report over the sample QA set
make casestudy                                  # the grounded-vs-ungrounded comparison
make test                                       # 16 unit tests
```

Example of a single grounded answer (`make ask`):

```
Q: Who founded information theory?
A: Claude Shannon founded information theory in his 1948 paper
   A Mathematical Theory of Communication [1].
   abstained=False
   citations: [1] -> shannon::0
   evidence considered:
     [1] (Claude Shannon)  score=0.750  Claude Shannon founded information theory ...
     [2] (Albert Einstein) score=0.250  Albert Einstein developed the theory of ...
```

Ask it something the corpus can't support and it refuses instead of guessing:

```
Q: What is the capital city of Australia?
A: I don't know.    abstained=True
```

### Running the real neural backend

```bash
pip install -r requirements-neural.txt          # torch, transformers, sentence-transformers, faiss
# set `backend: neural` in config/default.yaml, then the same commands work unchanged
```

The neural backend swaps in a dense retriever (`all-MiniLM-L6-v2`), a cross-encoder
reranker (`ms-marco-MiniLM-L-6-v2`), a **FLAN-T5** generator, and an **NLI** faithfulness
model. The interfaces and the eval harness are byte-for-byte identical — only the
components change. (See [Why two backends](#why-two-backends).)

---

## Architecture

```
question
   │
   ▼
┌─────────────┐   top-20 candidates   ┌────────────┐   top-5   ┌──────────────┐
│  retriever  │ ────────────────────► │  reranker  │ ────────► │  generator   │
│ dense / TFIDF│  (recall-oriented)   │ cross-enc  │ (precision)│ FLAN-T5 / extr│
└─────────────┘                       └────────────┘           └──────┬───────┘
                                                                       │ grounded, cited,
                                                                       │ possibly-abstaining
                                                                       ▼
                                                                    Answer
                                                                       │
                                                                       ▼
                  ┌──────────────────────── eval harness ────────────────────────┐
                  │ correctness (EM/F1/contains)  ·  faithfulness (entailment)    │
                  │ citation precision & coverage ·  abstention confusion matrix  │
                  └───────────────────────────────────────────────────────────────┘
```

Two-stage retrieval is the standard precision/recall split: a cheap bi-encoder (or
TF-IDF) pulls a generous candidate set optimized for **recall**, then an expensive
cross-encoder reranks for **precision at the top** so the generator only reads the few
passages most likely to contain the answer. Full design in
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## The eval harness (the part that matters)

Each answer is scored along four axes. The first is the one everyone reports; the other
three are the reason this project exists.

| Axis | Question it answers | Module |
|------|---------------------|--------|
| **Correctness** | Did it get the right string? (EM, token-F1, contains-gold, recall@k) | [`eval/metrics.py`](src/groundedrag/eval/metrics.py) |
| **Faithfulness** | Is every claim entailed by the retrieved evidence? | [`eval/faithfulness.py`](src/groundedrag/eval/faithfulness.py) |
| **Citations** | Do the citations point at passages that truly support the claim? (precision) Are claims attributed at all? (coverage) | [`eval/citations.py`](src/groundedrag/eval/citations.py) |
| **Abstention** | Does it refuse when it should, and only then? (hallucination vs over-abstention) | [`eval/abstention.py`](src/groundedrag/eval/abstention.py) |

The unit of grounding judgement is the **sentence**: a claim sentence is "grounded" only
if an entailment scorer says the evidence supports it. A separate, deliberately-ungrounded
baseline (`eval/baselines.py`) is used to prove the harness can actually *detect* a
grounding failure — a detector you can't show catching a known-bad system is just a
number generator. Full definitions and design rationale in
[`docs/EVAL_METHODOLOGY.md`](docs/EVAL_METHODOLOGY.md).

---

## Why two backends

A reviewer should be able to reproduce every claim here without a GPU, a download, or a
network. So the system ships with two interchangeable implementations behind one set of
interfaces:

- **`lexical`** (default) — TF-IDF retrieval, extractive generation, lexical-entailment
  grounding. Pure standard library + numpy. This is what the demo, the tests, and the
  case study run on. It is *not* meant to be state of the art; it is meant to make the
  **evaluation** reproducible and to be a clean baseline.
- **`neural`** — dense retrieval + cross-encoder reranking + FLAN-T5 generation +
  NLI faithfulness. This is the system you would actually ship.

Because the eval harness is identical across both, the harness can compare them on equal
footing — which is itself an evaluation question worth asking.

This is also an honesty mechanism: anything clever I might have hidden in the pipeline
would have to survive the same harness either way.

---

## Layout

```
src/groundedrag/
├── schema.py            data records that flow between every stage (read this first)
├── config.py            typed, YAML-driven config; the `backend` switch lives here
├── pipeline.py          thin wiring: retrieve → rerank → generate
├── ingest/
│   ├── chunk.py         overlapping-window chunking (pure, tested)
│   └── spark_ingest.py  the SAME chunker inside a PySpark job for 10M+ passages
├── index/
│   ├── embedder.py      sentence-transformers wrapper (neural path)
│   └── faiss_index.py   FAISS index with an exact NumPy fallback
├── retrieve/
│   ├── lexical.py       TF-IDF retriever (no downloads)
│   ├── dense.py         dual-encoder dense retriever
│   └── rerank.py        cross-encoder / lexical reranker
├── generate/
│   ├── prompts.py       the grounding contract, in plain language
│   └── generator.py     extractive + FLAN-T5 generators, with citations & abstention
├── eval/
│   ├── metrics.py       correctness + retrieval recall
│   ├── faithfulness.py  sentence-level entailment grounding
│   ├── citations.py     citation precision & coverage
│   ├── abstention.py    refuse-when-you-should confusion matrix
│   ├── baselines.py     controlled ungrounded baseline (validates the harness)
│   ├── harness.py       build_report (shared) + the global EvalHarness
│   └── report.py        Markdown / JSON rendering + the comparison view
└── benchmarks/          Move 1: real multi-hop benchmark
    ├── twowiki.py       2WikiMultiHop adapter + gold-stripped abstention probes
    ├── perquestion.py   per-question-context harness (distractor setting)
    └── headline.py      mine per-item results for accuracy-passes/grounding-fails

docs/   ARCHITECTURE · EVAL_METHODOLOGY · SCALING · RESULTS
config/ default.yaml
data/sample/ corpus.jsonl + qa.jsonl (the reproducible mini-benchmark)
tests/  16 unit tests, all on the lexical backend
```

---

## What is real vs. demo-scale

Honest about scale, because a quality portfolio that fudged its own numbers would be
self-defeating:

- **Real and reproducible here:** the full pipeline, all four eval axes, the case study,
  and 16 passing tests — over a small curated corpus, on the lexical backend.
- **Designed and documented, scale-dependent:** 10M+ Wikipedia passages, GPU FLAN-T5
  generation, a FAISS IVF/HNSW index, and a real Spark cluster. Every place the
  laptop-scale choice differs from the production-scale choice is called out explicitly
  in [`docs/SCALING.md`](docs/SCALING.md).

Every number in [`docs/RESULTS.md`](docs/RESULTS.md) is produced by running the harness
in this repo.

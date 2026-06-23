# Knowledge Quality — Retrieval, Grounding, and Evaluation

> **The one-line version:** most ML portfolios say *"I build models."* This one says
> *"I measure whether the answers are actually good."* That distinction is the entire
> point of a Knowledge Quality team, and it is the thread that runs through every
> project here.

This repository is a portfolio of three connected projects built around a single
question that gets harder the larger a knowledge system gets:

**When a question-answering system gives you an answer, how do you know it is right —
and how do you know it is right *for the reason it claims*?**

Plain accuracy does not answer that. A system can be correct on the benchmark and
ungrounded in the source. It can cite a passage that does not support its claim. It can
confidently answer a question it should have refused. Each of those is a *quality*
failure that an accuracy number hides. The work here is about surfacing those failures,
measuring them, and building retrieval systems that are accountable to their sources.

---

## Why this portfolio is shaped the way it is

I come from an **evaluation-first** background. My prior work was about catching the
moment a metric stops meaning what you think it means — including a case where a
headline number collapsed from **6.15% to 0.04%** once the evaluation frame was
corrected, the *marginals* line of work on how aggregate metrics mislead, and
**TraceAI**, a harness for tracing *why* a model produced an answer rather than just
*whether* it was right.

That lens — *measure the thing that actually matters, not the thing that is easy to
count* — is exactly what a Knowledge Quality team buys. These three projects extend it
from model evaluation into **retrieval-augmented knowledge systems**, which is where the
hard quality questions live today.

| # | Project | What it proves | Status |
|---|---------|----------------|--------|
| **1** | [**Grounded RAG QA + Quality Eval Harness**](./01-grounded-rag-qa) | Retrieval-augmented QA end to end, plus the eval layer that catches grounding failures accuracy hides — now also run on the real **2WikiMultiHop** benchmark | **Keystone — built + benchmarked** |
| 2 | [Knowledge-Graph-Grounded QA](./02-kg-grounded-qa) | Entity/relation extraction → KG → subgraph retrieval; graph-grounded vs text-only on multi-hop, with a gold-triple ceiling and an extraction-tax measurement | **Built** |
| 3 | [Serving & Latency Study](./03-serving-latency-study) | Quantization + KV-cache → throughput/latency under load, plotted against quality | Design + roadmap |

Read them in that order. **Project 1 is the one to read if you read only one** — it
contains both the retrieval system and the evaluation harness, and it is where the
evaluation thesis is made concrete.

---

## The through-line: three kinds of "is this answer good?"

Each project takes the quality question from a different angle:

- **Project 1 — Is the answer grounded in the retrieved evidence?**
  Build a real retriever → reranker → generator pipeline, then build the harness that
  scores *faithfulness*, *citation accuracy*, and *appropriate abstention* — not just
  exact-match. The centerpiece is a reproducible case where two systems tie on answer
  accuracy but differ sharply on grounding, which only the quality harness can see.

- **Project 2 — Is the answer supported by structured knowledge, and can it survive a
  multi-hop question?** Extract a knowledge graph from unstructured text and answer via
  subgraph retrieval, then measure where graph grounding beats text-only RAG and where
  it does not.

- **Project 3 — Does the answer survive being served fast?** Quantize the generator,
  push it under load, and plot the *quality-vs-latency curve* so the trade-off is a
  measured number rather than an assumption.

---

## How to navigate this repo

Every project is self-contained and self-documenting. If you are browsing rather than
running, start with each project's `README.md`, then its `docs/` folder:

```
01-grounded-rag-qa/
├── README.md              ← start here: what, why, how, results
├── docs/
│   ├── ARCHITECTURE.md     ← the retriever→reranker→generator design and the data flow
│   ├── EVAL_METHODOLOGY.md ← the heart of it: how each quality metric is defined and why
│   ├── SCALING.md          ← demo-scale today → 10M+ passages with Spark
│   └── RESULTS.md          ← the headline case study + metric tables
├── src/groundedrag/        ← the actual implementation, one concern per module
├── config/                 ← config-driven; nothing important is hard-coded
├── scripts/                ← one-command demo + data prep
└── tests/                  ← unit tests for the parts that must not silently break
```

The code is written to be **read**, not just run: small modules with one responsibility
each, docstrings that explain the *why*, and documentation that fills in the context a
reviewer needs to follow a decision without having watched me make it.

---

## Skills this portfolio is built to demonstrate

| Capability | Where it lives |
|------------|----------------|
| Retrieval-augmented generation (dense retrieval, reranking, grounded generation) | Project 1 |
| Evaluation of generative systems (faithfulness, citation accuracy, abstention/calibration) | Project 1 (+ the thesis behind all three) |
| Large-scale ingestion & indexing (Spark) | Project 1 (`ingest/spark_ingest.py`, [`SCALING.md`](./01-grounded-rag-qa/docs/SCALING.md)) |
| Knowledge extraction over unstructured text → graph ML | Project 2 |
| Quantization, KV-cache, throughput/latency under load | Project 3 |
| Transformer fine-tuning & generation (FLAN-T5 family) | Project 1 generator |

What I deliberately **do not** re-prove here — because my prior work already
over-satisfies it — is bare transformer architecture, framework fluency (PyTorch + TF),
and from-scratch model training (FLAN-T5 fine-tuning; a 1.3B-parameter Marathi LLM).
Those show up as *tools used*, not as the thing being demonstrated.

---

## A note on scale and honesty

These projects run end-to-end on a laptop over a **sampled** corpus with **small**
models, so the whole pipeline is reproducible in minutes. Wherever the laptop-scale
choice differs from the production-scale choice (10M+ passages, GPU serving, a real
Spark cluster), [`SCALING.md`](./01-grounded-rag-qa/docs/SCALING.md) says so explicitly.
Any number presented as a result is produced by running the harness in this repo; where
a number is illustrative of a format rather than measured, it is labeled as such. The
point of a Knowledge Quality portfolio would be undercut by a quality claim I could not
reproduce.

---

*Built as application material for knowledge-Q&A / evaluation roles. Each project's
README states exactly which job requirement it maps to.*

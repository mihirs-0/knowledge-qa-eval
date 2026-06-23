# Project 3 — Serving & Latency Study for the QA Generator

> **Status: design + roadmap.** This README is the full design; implementation follows
> Project 1. Priority for this portfolio is **1 ≫ 3 > 2**, so this is the second build:
> it's small, high-leverage, and turns inference knowledge I already have into a measured
> artifact.

> **The gap it closes.** A "stranded asset," not a true gap: I know quantization and
> KV-cache from inference-optimization prep but have no artifact proving it. The job
> description mentions serving at high QPS. **One serving study unlocks all of that for
> résumé use** — and, in keeping with the portfolio's thesis, it measures the
> **quality cost** of going fast rather than reporting latency alone.

| Maps to this requirement | How |
|--------------------------|-----|
| Serving / high-QPS inference | throughput (QPS) + p50/p99 latency under load |
| Efficiency under constraints | INT8/INT4 quantization + KV-cache reuse |
| Evaluation (the through-line) | the **quality-vs-latency curve** — quality measured with Project 1's harness at each operating point |

---

## The question this project answers

Most serving write-ups report latency and stop. The interesting question for a *Knowledge
Quality* portfolio is: **what does the answer quality cost to make it fast?** Quantizing
a generator to INT8/INT4 and reusing the KV-cache cuts latency — but does groundedness or
answer correctness drop, and by how much? A latency number with no quality axis is half
the story. This project plots the **whole curve** so the trade-off is a measured point you
can choose from, not an assumption.

The generator under study is Project 1's FLAN-T5 generator, so the quality measurement is
*free*: run Project 1's eval harness at each serving configuration and read off
groundedness, citation precision, and contains-gold alongside latency.

---

## Design

```
                  ┌──────────── for each configuration ────────────┐
                  │  precision:  fp16 / INT8 / INT4                 │
generator ───────►│  kv-cache:   on / off                          │
(FLAN-T5)         │  batch:      1, 8, 32                          │
                  └───────────────────────┬────────────────────────┘
                                           │
                     ┌─────────────────────┼─────────────────────┐
                     ▼                                             ▼
            load generator               run two measurements on the SAME config:
            (quantized)                   (a) latency/throughput under load
                                          (b) answer quality via Project 1's harness
                                           │
                                           ▼
                          quality-vs-latency curve  +  a chosen operating point
```

### Axes swept

- **Precision:** fp16 (baseline) → INT8 → INT4 weight quantization.
- **KV-cache:** on vs off, to isolate its latency contribution on multi-token generation.
- **Batching / concurrency:** to find the throughput knee and report p50/p99 under load,
  not just single-request latency.

### Measured at each point

1. **Latency & throughput** — p50/p99 per-request latency and sustained QPS under a load
   generator, warm-cache, with tail latency reported (averages hide the tail that
   actually matters at scale).
2. **Quality** — the *same* four axes from Project 1's harness (correctness, groundedness,
   citations, abstention), so a 2× speedup that quietly drops groundedness 8 points is
   visible, not hidden.

### The deliverable

A single plot — **quality on one axis, latency/QPS on the other** — with the configurations
as points, and a recommended operating point of the form:

> "INT8 + KV-cache: **X% latency reduction** at **< Y-point quality drop**; INT4 crosses
> the quality cliff and is not worth it for this generator."

(Bracketed targets are filled by measurement, not asserted.)

---

## Planned layout

```
03-serving-latency-study/
├── src/serving/
│   ├── quantize.py     fp16 / INT8 / INT4 loading of the generator
│   ├── kvcache.py      generation with/without KV-cache reuse
│   ├── loadtest.py     concurrency-driven load generator; p50/p99 + QPS
│   └── sweep.py        run the grid; for each point call Project 1's eval harness
├── results/            curve.png + raw measurements (committed)
└── docs/               METHOD.md · RESULTS.md
```

## Why this is the second build, not the third

It's cheap (a focused study, not a system), it converts knowledge I already have into
proof, and — most importantly for this portfolio — it extends the evaluation thesis to a
new axis: **quality under a latency budget**. That makes it a better second move than the
knowledge-graph project, which is larger and is sequenced last. The keystone (Project 1)
still comes first and still carries the portfolio on its own.

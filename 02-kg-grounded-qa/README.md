# Project 2 — Knowledge-Graph-Grounded QA

> **Status: design + roadmap.** This README is the full design; implementation is the
> next build after Project 1. It is written to be browsable and to be built from, not to
> claim work that isn't here yet. Project 1 (the keystone) is the one that's implemented
> end-to-end.

> **The gap it closes.** "ML systems over graph data" and "knowledge extraction over
> semi-structured / unstructured feeds." Project 1 grounds answers in *passages*; this
> project grounds them in a *structured knowledge graph* and measures when that helps.

| Maps to this requirement | How |
|--------------------------|-----|
| ML systems over graph data | a knowledge graph + subgraph retrieval for QA |
| Knowledge extraction from unstructured feeds | entity/relation extraction → triples |
| Evaluation (the through-line) | reuses Project 1's faithfulness/citation harness to compare graph vs text grounding |

---

## The question this project answers

Text RAG (Project 1) retrieves *passages*. It is strong on single-hop, locally-stated
facts and weak when an answer requires **composing facts that never co-occur in one
passage** — multi-hop questions like *"What is the nationality of the person who founded
the field Claude Shannon is known for?"* No single passage states that; you have to
traverse `Shannon —founded→ information theory` and `Shannon —nationality→ American`.

A knowledge graph makes that traversal explicit. The project's thesis, and its
evaluation, is precisely about **where graph grounding beats text-only RAG and where it
doesn't** — because "use a knowledge graph" is only a good idea where it measurably pays
off, and an evaluation-first portfolio should prove that rather than assume it.

---

## Design

```
unstructured text ──extract──► (entity, relation, entity) triples ──► knowledge graph
                                                                          │
question ──entity-link──► seed entities ──subgraph retrieval──► subgraph + supporting text
                                                                          │
                                                                          ▼
                                                            grounded answer + provenance
                                                                          │
                                                              ┌───────────┴───────────┐
                                                              │  reuse Project 1 eval  │
                                                              │  graph-grounded  vs    │
                                                              │  text-only RAG         │
                                                              └────────────────────────┘
```

### Stage 1 — Knowledge extraction (unstructured → triples)

Turn free text into `(head, relation, tail)` triples. Two complementary extractors so
the graph isn't hostage to one method:

- **Schema-guided extraction** for a closed relation set (e.g. `founded`, `nationality`,
  `field_of_work`) — high precision, prompt- or model-driven, easy to evaluate.
- **Open information extraction** for the long tail of relations — higher recall, noisier,
  needs canonicalization.

Then **entity resolution / canonicalization** (alias merging, disambiguation) so
`"Einstein"`, `"A. Einstein"`, and `"Albert Einstein"` are one node. This is where most
KG quality is won or lost, so it gets a real evaluation: precision/recall of extracted
triples against a labelled gold set.

### Stage 2 — Graph construction & storage

Triples → a property graph. Start with an in-memory `networkx` graph for the demo (mirrors
Project 1's "runs anywhere" stance); document the path to a real graph store (Neo4j /
a triplestore) and to graph-native indices for neighborhood queries at scale.

### Stage 3 — Subgraph retrieval & answering

1. **Entity-link** the question to seed nodes.
2. **Retrieve a subgraph** around the seeds (k-hop neighborhood, or a learned/scored path
   search for multi-hop questions).
3. **Answer** from a *hybrid* context: the retrieved subgraph (as linearized triples) plus
   the supporting source sentences for each edge — so the answer keeps **passage-level
   provenance** and stays compatible with Project 1's citation metric.

### Stage 4 — Evaluation (the point)

Reuse Project 1's harness almost wholesale. The comparison is the deliverable:

| System | Grounding source |
|--------|------------------|
| Text-only RAG (Project 1) | retrieved passages |
| Graph-grounded QA (this project) | retrieved subgraph + supporting sentences |

Both scored on the **same four axes** (correctness, faithfulness, citations, abstention),
**sliced by hop count**. The expected, and to-be-measured, finding: graph grounding's
advantage is small on single-hop and grows with hops — and where it doesn't, that's a
finding too. Plus a graph-specific metric: **path faithfulness** — is every edge in the
answer's supporting path backed by a real extracted triple with a real source sentence?

---

## Planned layout

```
02-kg-grounded-qa/
├── src/kgqa/
│   ├── extract/      schema-guided + open IE → triples; entity resolution
│   ├── graph/        graph build, storage adapter, k-hop + path retrieval
│   ├── link/         question → seed-entity linking
│   ├── answer/       hybrid subgraph+text grounded generation (provenance-preserving)
│   └── eval/         thin layer over Project 1's harness + path-faithfulness metric
├── data/sample/      tiny text corpus + gold triples + multi-hop QA set
└── docs/             EXTRACTION.md · GRAPH_RETRIEVAL.md · RESULTS.md
```

## Why it's sequenced after Projects 1 and 3

Per the role's priorities, this gap is real but the most expensive to fake well, and
Project 1 alone is the interview-earning artifact. So this is designed in full here and
implemented after the keystone (Project 1) and the serving study (Project 3). Building it
on top of Project 1's eval harness — rather than as a standalone — is what keeps the
comparison honest and the portfolio coherent.

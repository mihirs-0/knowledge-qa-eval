# Project 2 — Knowledge-Graph-Grounded QA

> **Built.** Entity/relation extraction → a per-question knowledge graph → subgraph
> retrieval → answering, compared head-to-head against text-only RAG on **2WikiMultiHop**,
> with a gold-triple ceiling and an extracted-triple real number. This grew directly out
> of Move 1's finding that single-step NLI can't verify multi-hop grounding — a graph
> makes the hops explicit and checkable.

> **The gap it closes.** "ML systems over graph data" and "knowledge extraction over
> unstructured feeds." Project 1 grounds answers in passages; this grounds them in a
> structured graph and **measures where that helps**.

| Maps to this requirement | Where |
|--------------------------|-------|
| ML systems over graph data | a knowledge graph + subgraph retrieval (`graph/`) |
| Knowledge extraction from unstructured text | dependency-based open IE (`extract/`) |
| Evaluation (the through-line) | the measured graph-vs-text comparison + path faithfulness (`eval/`) |

---

## The question, and the discipline

The hypothesis under test is **not** "graphs are better." It is: *where does graph
grounding beat text-only RAG, and by how much, as a function of hops and extraction
quality?* The result is the measured comparison, whichever way it falls — including
"helps a lot with perfect triples, much less with a generic extractor," which is what the
data shows.

The experiment runs **three systems on the same questions with the same generator**
(FLAN-T5-large), so any difference is the context representation, not the model:

| System | Context the generator reads |
|--------|------------------------------|
| `text` | raw passages, dense-retrieved + reranked (Move 1) |
| `graph_gold` | subgraph from 2Wiki's **gold** triples — the ceiling |
| `graph_extracted` | subgraph from triples **extracted** from the passages — the real number |

The `graph_gold` − `graph_extracted` gap is the **extraction tax**. Running both is the
move that signals taste: without the gold ceiling you cannot tell "graph grounding doesn't
help" from "my extractor is bad."

**Results table (overall, by hop, by question type, plus path-faithfulness):**
[**docs/RESULTS.md**](docs/RESULTS.md). The headline is large and honest in both
directions — graph grounding with perfect triples helps enormously on the compositional
multi-hop questions text RAG struggles with, and a generic off-the-shelf extractor pays a
steep tax that quantifies exactly how much engineering stands between the method and a
deployable system.

---

## Path faithfulness — the Move 1 → Move 2 payoff

Move 1 found that single-step NLI can't verify a compositional multi-hop answer (correct
answers scored ~0 entailment) because the hops are implicit in free text. The graph fixes
this. Every edge carries the **source sentence** that asserts it, so grounding is checked
*per hop*:

> locate the answer in the subgraph → find a path from a question entity to it → confirm
> every edge on that path is backed by a real source sentence.

That is the verification NLI couldn't do, and it's why this project is the right sequel to
Move 1 rather than a standalone. Design: [docs/GRAPH_RETRIEVAL.md](docs/GRAPH_RETRIEVAL.md).

---

## Run it

```bash
# from the repo root — both projects share code, so put both src dirs on the path
pip install -r 01-grounded-rag-qa/requirements-neural.txt
pip install -r 02-kg-grounded-qa/requirements.txt
python -m spacy download en_core_web_sm

cd 02-kg-grounded-qa
PYTHONPATH=../01-grounded-rag-qa/src:src python -m kgqa.cli \
    --limit 120 --systems text,graph_gold,graph_extracted \
    --out results/comparison.json
```

Tests (synthetic triples + spaCy, no generator, fast):

```bash
PYTHONPATH=../01-grounded-rag-qa/src:src python -m pytest -q
```

---

## Architecture

```
2Wiki question + its 10 passages + gold triples
        │
        ├── text  ─────────► dense retrieve + rerank passages ─┐
        │                                                       │   same
        ├── graph_gold ────► graph(gold triples) ──┐            ├── generator ──► answer
        │                                           ├─ subgraph ─┘   (FLAN-T5-large)
        └── graph_extracted ► extract → graph ──────┘  retrieval
                                                        + linearize
                                                              │
                                                              ▼
                                                   path faithfulness (per-hop grounding)
```

Built on Project 1: `groundedrag`'s generator, retrieval, 2Wiki loader, and metrics are
reused wholesale; the graph layer is the only new code.

```
src/kgqa/
├── dataset.py        2Wiki → KGExample (passages + gold triples + provenance + hop count)
├── schema.py         Triple (with source-sentence provenance), KGExample
├── extract/
│   └── spacy_ie.py   dependency-based open IE (the 'real' triples)
├── graph/
│   ├── build.py      triples → networkx MultiDiGraph (light entity resolution)
│   └── retrieve.py   entity-link → k-hop subgraph
├── answer/
│   ├── linearize.py  subgraph → context the generator reads
│   └── pipeline.py   GraphGroundedQA + TextRAG, sharing one generator
└── eval/
    ├── compare.py            run the systems, slice by hop / type
    └── path_faithfulness.py  per-hop, provenance-verified grounding
```

---

## What's real vs demo-scale

- **Real:** the full three-way comparison over 2WikiMultiHop with a real generator, real
  gold triples, and a real (if generic) extractor; per-hop path faithfulness; results in
  `results/comparison.json`.
- **Demo-scale, documented:** per-question graphs (not one global KG); light
  normalized-name entity resolution rather than full disambiguation; an off-the-shelf
  spaCy extractor rather than a tuned relation model. [docs/EXTRACTION.md](docs/EXTRACTION.md)
  states each simplification and why it doesn't change the conclusion (the gold ceiling
  guards the interpretation).

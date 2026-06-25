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

The experiment runs **four systems on the same questions with the same generator**
(FLAN-T5-large), so any difference is the context representation, not the model:

| System | Context the generator reads | Accuracy |
|--------|------------------------------|:---:|
| `graph_gold` | subgraph from 2Wiki's **gold** triples — the ceiling | **82.5%** |
| `text` | raw passages, dense-retrieved + reranked (Move 1) | 41.7% |
| `hybrid` | extracted triples **+** passages — the best deployable variant | 37.5% |
| `graph_extracted` | subgraph from REBEL-extracted triples only | 33.3% |

**The honest result is a negative one, and it's reported as one:** with realistic
extraction, graph grounding does *not* beat text-only RAG (37.5% vs 41.7%). It wins only
with near-perfect triples (82.5%). What makes that worth showing is the **gold ceiling**,
which proves the gap is an extraction/reasoning problem and not a flaw in the idea, and a
clean **decomposition of the bottleneck**: graph-extracted accuracy = *answer reachable in
the subgraph* (48%, vs gold's 87.5%) × *generator answers it correctly* (67%) ≈ 33%. About
half the deficit is extraction recall, about a third is the small generator's reasoning
over triples — and the ceiling bounds the headroom at ~45 points.

Full tables (overall, by hop, by type, the extraction gradient spaCy→REBEL→hybrid, and
path-faithfulness): [**docs/RESULTS.md**](docs/RESULTS.md). The discipline throughout: the
measured comparison is the result, whichever way it falls — and here it falls on "the
method works, realistic extraction doesn't beat text RAG yet, and here is exactly why."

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
export PYTHONPATH=../01-grounded-rag-qa/src:src

# 1. extract triples once with REBEL and cache them (slow step, generator not loaded)
python -m kgqa.cli --build-cache --limit 120 --rebel-cache results/rebel_triples.json

# 2. run the comparison (instant extraction from cache); --extractor spacy for the baseline
python -m kgqa.cli --limit 120 --systems text,graph_gold,graph_extracted,hybrid \
    --extractor rebel --out results/comparison_rebel.json
```

Four systems: `text` (Move 1 RAG), `graph_gold` (ceiling), `graph_extracted` (graph alone,
real REBEL triples), and `hybrid` (graph **+** text — the deployable system). Extractor is
pluggable (`--extractor spacy|rebel`); the cache is committed, so the comparison reproduces
without re-running REBEL.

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

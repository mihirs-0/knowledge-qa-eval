<!-- Numbers are from results/comparison.json, produced by `python -m kgqa.cli`. -->

# Results: where does graph grounding beat text-only RAG?

120 multi-hop questions from 2WikiMultiHop, three systems, **one shared generator**
(FLAN-T5-large). The only thing that differs between systems is the context the generator
reads. Reproduce with `python -m kgqa.cli --limit 120 --systems text,graph_gold,graph_extracted`.

## Headline

| | text-only RAG | graph (gold triples) | graph (extracted triples) |
|---|:---:|:---:|:---:|
| **Answer accuracy** (contains-gold) | 41.7% | **82.5%** | 28.3% |
| Exact match | 36.7% | 82.5% | 28.3% |

Two findings, in tension, which is the whole point of running it twice:

1. **With perfect triples, graph grounding nearly doubles accuracy** — 41.7% → 82.5%.
2. **With a generic extractor, the graph is a net negative** — 28.3%, *below* text-only.

The 54-point gap between the two graph columns is the **extraction tax**. Reporting either
number alone would mislead: the gold column says "graphs are great," the extracted column
says "graphs hurt," and only together do they say the true thing — *the method works; the
bottleneck is extraction.*

## Where the graph helps — by question type

| Question type | text | graph (gold) | graph (extracted) |
|---------------|:---:|:---:|:---:|
| compositional | 32.7% | **92.3%** | 7.7% |
| inference | 0.0% | **73.3%** | 0.0% |
| comparison | 73.3% | 90.0% | 56.7% |
| bridge_comparison | 47.8% | 56.5% | 56.5% |

The gold graph's advantage is **largest exactly where text RAG is weakest**:

- **inference** questions: text RAG scores **0%**; the gold graph rescues them to **73.3%**.
  These require chaining facts the passages never state together — the case text retrieval
  handles worst and an explicit graph handles best.
- **compositional** questions: **32.7% → 92.3%**. Same mechanism — the graph hands the
  generator the distilled chain instead of making it compose facts across distractor
  passages.
- **comparison / bridge_comparison**: text RAG already does relatively well (it can lean on
  memorized popularity/recency), so the graph's added value is smaller.

## By hop count

| hops | n | text | graph (gold) | graph (extracted) |
|------|---|:---:|:---:|:---:|
| 2 | 95 | 39.0% | **88.4%** | 21.1% |
| 4 | 24 | 54.2% | 62.5% | 58.3% |
| 6 | 1 | 0.0% | 0.0% | 0.0% |

The gold graph's edge is largest on 2-hop questions (39% → 88%), where a clean two-edge
chain is exactly what the generator needs. On 4-hop questions the advantage narrows
(54% → 62%) — longer gold chains are noisier to linearize and the 4-hop set is mostly
comparison-style questions text already handles. (The single 6-hop item is noise, shown for
honesty, not signal.)

## Grounding, not just accuracy — path faithfulness

Move 1's open problem was that single-step NLI could not verify a compositional multi-hop
answer. The graph resolves it: every edge carries its source sentence, so grounding is
checked **per hop** — is there a path from a question entity to the answer where every edge
is backed by a real sentence?

| | graph (gold) | graph (extracted) |
|---|:---:|:---:|
| answer present in retrieved subgraph | 87.5% | 49.2% |
| **path-faithful** (provenance-verified chain to the answer) | **82.5%** | 49.2% |

The gold graph has a verified chain to the answer 82.5% of the time — the per-hop grounding
verification NLI couldn't give us at all. The extracted graph drops to 49.2%, the same
extraction tax seen at the grounding level: missed hops break the chain, so the path is no
longer faithful.

## Two questions, concretely

**The extraction tax in one item** (compositional):

> Q: "When did John V, Prince of Anhalt-Zerbst's father die?" — gold **12 June 1516**.
> - text RAG → "4 February 1551" (**wrong** — grabbed the wrong person's death date)
> - graph (gold) → "12 June 1516" (**correct**, path-faithful: father → father's death-date)
> - graph (extracted) → "I don't know" — the generic extractor produced 27 triples for this
>   question but none connected the father to his death date, so the chain was broken.

**The graph rescuing a question text RAG fails outright** (inference):

> Q: "Who is Charles Bretagne Marie de La Trémoille's paternal grandfather?" — gold
> **Charles Armand René de La Trémoille**.
> - text RAG → "married the Calvinist Émilie…" (**wrong** — lost in the passages)
> - graph (gold) → "Charles Armand René de La Trémoille" (**correct**, two clean hops)

## The honest answer to "where does graph help?"

- **Method:** graph grounding helps a lot, and most on the compositional/inference
  multi-hop questions text RAG is worst at — when triples are good. That is a real,
  measured "yes."
- **Reality:** with a generic off-the-shelf extractor it helps *negatively* — the
  extraction tax (−54 points from the ceiling) sinks it below text-only. The deployable
  bottleneck is knowledge extraction, not graph retrieval or the graph idea.
- **Why the split matters:** without the gold ceiling, the extracted result alone would
  read as "graphs don't help here," which is the wrong conclusion. The ceiling shows the
  method is sound and quantifies exactly how much better the extractor needs to be.

## What I'd do next

- **Stronger extraction** (a tuned relation model such as REBEL, or an LLM extractor) to
  close the tax, then re-measure — the ceiling says the headroom is ~54 points.
- **Hybrid graph + text** context (give the generator both), to get the graph's
  compositional benefit without losing recall when extraction misses a fact.
- **Better entity resolution** (beyond normalized-name matching) for a global, cross-question
  graph rather than per-question graphs.

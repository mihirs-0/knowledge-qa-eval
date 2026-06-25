<!-- Numbers are from results/comparison_rebel.json (text, graph_gold, graph_extracted-REBEL,
     hybrid) and results/comparison_spacy.json (spaCy baseline), produced by
     `python -m kgqa.cli`. All systems share the same fixed retrieval + generator. -->

# Results: where does graph grounding beat text-only RAG?

120 multi-hop questions from 2WikiMultiHop, four systems, **one shared generator**
(FLAN-T5-large). The only thing that differs between systems is the context the generator
reads. The honest answer to the title question is **"only with near-perfect triples"** —
and the value of this project is in showing that precisely, and locating exactly why.

## Headline

| System | What it reads | Answer accuracy |
|--------|---------------|:---:|
| graph (gold triples) | the perfect fact chain | **82.5%** |
| **text-only RAG** | raw passages (Move 1) | **41.7%** |
| graph + text (hybrid) | extracted triples **+** passages | 37.5% |
| graph (extracted, REBEL) | extracted triples only | 33.3% |
| graph (extracted, spaCy) | generic-IE triples only | 25.8% |

Two true statements, and the project is about holding both:

1. **With perfect triples, graph grounding nearly doubles accuracy** (41.7% → 82.5%) and
   rescues the question types text RAG fails outright (see below). The *method* is sound.
2. **With realistic extraction, graph grounding does *not* beat text-only RAG.** Even the
   best deployable variant — a hybrid of REBEL-extracted triples plus the passages —
   reaches 37.5%, still below text's 41.7%. This is a negative result, and it is reported
   as one.

So the gold column is not a victory lap; it is the *ceiling* that proves the gap below it
is an extraction-and-reasoning problem, not a flaw in the idea.

## The extraction gradient (better extraction helps, but not enough)

Holding retrieval and the generator fixed and varying only the triple source:

```
spaCy 25.8%  ──►  REBEL 33.3%  ──►  REBEL + hybrid 37.5%   |   text-only 41.7%   |   gold 82.5%
       (generic IE)     (relation model)   (+ passage fallback)        (baseline)         (ceiling)
```

Swapping the generic spaCy extractor for REBEL (a purpose-built relation model) buys +7.5
points; adding the passages back as a hybrid buys another +4.2. Together they close the gap
to text-only from −16 to −4 points — real, measurable progress — but they do not clear it.
The ceiling says ~45 points of headroom remain, all of it on the extraction/reasoning side.

## Why — the bottleneck, localized

Graph-extracted accuracy is the product of two losses, and measuring both is the point:

| Stage | graph (REBEL) | gold | what it means |
|-------|:---:|:---:|---------------|
| **Answer reachable in the subgraph** | 48% | 87.5% | extraction recall — REBEL misses ~half the specific answer-chain hops |
| **...and then answered correctly** | 67% of those | — | the generator's reasoning over linearized triples |

`0.48 × 0.67 ≈ 0.33` — which is exactly the graph-extracted accuracy. So the deficit splits
cleanly: **about half is extraction recall** (the right fact was never extracted, or was
extracted under an entity name that didn't link the chain), and **about a third of what
survives is lost in the generator**, which only partly reasons over a bag of triples (a
small model, handed even a clean subgraph, still drops a third of reachable answers). The
hybrid converts reachable answers *worse* (59%) — passages add recall on the unreachable
items but also distract on the reachable ones — yet wins overall by covering cases the
graph missed entirely.

This decomposition is the actual contribution: it says where to spend the next engineering
hour (extraction recall first, then the triple-reasoner), and the gold ceiling proves the
hours would pay off.

## Where the graph helps and hurts — by question type

| Question type | text | graph (gold) | graph (REBEL) | hybrid |
|---------------|:---:|:---:|:---:|:---:|
| compositional | 32.7% | **92.3%** | 9.6% | 25.0% |
| inference | 0.0% | **73.3%** | **13.3%** | 6.7% |
| comparison | 73.3% | 90.0% | 66.7% | 60.0% |
| bridge_comparison | 47.8% | 56.5% | 56.5% | 56.5% |

- **The gold graph's wins are concentrated where text RAG is weakest** — compositional
  (32.7% → 92.3%) and inference (0% → 73.3%). That is the strongest evidence the method is
  real: it does the most where composing implicit facts is the bottleneck.
- **Real extraction's one genuine win is inference** (text 0% → REBEL 13.3%): when text RAG
  scores nothing, even a lossy graph adds signal. Everywhere else, realistic extraction
  trails text — most starkly on compositional (9.6% vs 32.7%), where missing a single hop
  breaks the chain and a wrong-but-fluent text answer at least sometimes lands.

By hop count, the gold advantage is largest on 2-hop questions (39% → 88%); on the 24
4-hop questions every system ties at 62.5% (the graph neither helps nor hurts there).

## The honest answer to "where does graph help?"

- **As a method:** a lot, and most on the multi-hop question types text RAG is worst at —
  *when the triples are good.* Measured, not asserted.
- **As a deployable system today:** not enough. With a real extractor and a hybrid
  fallback it reaches parity-minus on this benchmark (37.5% vs 41.7%), held back by
  extraction recall and a small generator's limited reasoning over triples. I am not going
  to dress that as a win it isn't.
- **The value:** the gap is *localized and bounded* — ~half extraction recall, ~a third
  generator reasoning, with an 82.5% ceiling proving the headroom is real. That is a more
  useful result for a knowledge-quality team than a single number, because it says exactly
  what to fix and how much it would buy.

## What I'd do next (and the expected payoff, from the ceiling)

- **Extraction recall** is the first ~half of the gap: a higher-recall extractor (REBEL
  with beam search / multiple spans, or an LLM extractor) and real entity disambiguation so
  chains link across name variants ("Xawery Żuławski" vs the page title).
- **The triple-reasoner** is the second piece: a stronger generator, or asking it to reason
  over the subgraph step by step instead of reading a flat triple list.
- **Re-measure against the 82.5% ceiling** after each — the ceiling is the yardstick that
  says whether an extraction improvement is actually closing the gap or just churning.

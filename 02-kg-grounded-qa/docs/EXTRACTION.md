# Knowledge extraction: text → triples (with provenance)

The graph is only as good as the triples in it, so extraction is where most of the quality
is won or lost. This project deliberately runs the experiment **twice** — once with perfect
(gold) triples and once with triples extracted from text — because that is the only way to
separate "graph grounding doesn't help" from "my extractor is bad." The gap between the two
is the **extraction tax**.

## Gold triples (the ceiling)

2WikiMultiHop ships, for every question, the gold evidence chain as `(subject, relation,
object)` triples — e.g. `(Polish-Russian War, director, Xawery Żuławski)` then
`(Xawery Żuławski, mother, Małgorzata Braunek)`. These are loaded directly
(`dataset.py`).

**Provenance.** Each gold triple is aligned to the sentence that asserts it, using the
dataset's `supporting_facts` (which name the gold `(title, sentence-index)` pairs). The
alignment matches the triple's subject to a supporting-fact title — normalized, because
2Wiki titles carry disambiguators the triple drops ("Polish-Russian War" vs
"Polish-Russian War (film)"). The result is that every gold edge knows the sentence behind
it, which is what makes [path faithfulness](GRAPH_RETRIEVAL.md#path-faithfulness)
checkable.

The gold run answers one question cleanly: **does graph grounding help a multi-hop QA
generator when the triples are perfect?** If even the gold graph doesn't help, the method
is wrong; if it helps, then any shortfall in the extracted run is the extractor's fault,
not the method's.

## Extracted triples (the real number)

`extract/spacy_ie.py` is a deliberately **generic, off-the-shelf** open-IE extractor —
dependency-based, built on spaCy's `en_core_web_sm`. It is not tuned to 2Wiki's relation
set, on purpose: the extraction tax is only honest if the extractor is generic. It handles
the patterns that carry most Wikipedia facts:

| Pattern | Example | Triple |
|---------|---------|--------|
| copula | "X is a 1960 British film" | (X, is, 1960 British film) |
| passive + agent | "X was directed by Y" | (X, directed by, Y) |
| participial modifier | "X is a film **directed by** Y" | (X, directed by, Y) |
| subject-verb-object / prep | "X was born in Z" | (X, born in, Z) |

Two design choices that materially help recall on this data:

- **Cheap coreference.** A pronoun subject ("She has won...") is resolved to the passage's
  page entity — passages are about their title, so this is a safe, high-yield heuristic
  that recovers facts otherwise lost to "She/He/It".
- **Participle subject inheritance.** In "Polish-Russian War is a film directed by Y", the
  participle "directed" has no grammatical subject of its own (its subject lives on the
  noun it modifies). We attach it to the sentence's primary subject, which recovers the
  load-bearing `directed by` relation that a naive SVO extractor drops.

**Entity resolution** is light: nodes are keyed by a normalized name (lowercased,
punctuation-stripped), so the same entity spelled the same way merges. This is enough for
the per-question graphs here; a global graph at scale would need real disambiguation, noted
as a limitation.

Every extracted triple keeps its source sentence, exactly like the gold triples, so the
same path-faithfulness check applies — the extracted graph is held to the same grounding
standard as the gold one.

## Why the tax is the interesting number

A perfect-triple graph that aces the benchmark proves the *method*. A generic-extractor
graph that lags it measures the *engineering distance* to making the method real. Reporting
only one of them would be misleading in opposite directions — so this project reports both,
and the headline of the results is the size of the gap.

# Subgraph retrieval, answering, and path faithfulness

Once the triples exist (gold or extracted), three things happen: build a graph, retrieve
the relevant subgraph for a question, and answer from it — then check the answer's grounding
hop by hop.

## Graph construction (`graph/build.py`)

Triples become a `networkx.MultiDiGraph`: nodes are entities (keyed by normalized name, so
repeated mentions merge), directed edges carry the relation and the originating triple —
including its provenance. `MultiDiGraph` because two entities can be linked by more than one
relation.

The graph is built **per question**. For gold triples it is the tiny 2–4 fact chain; for
extracted triples it is everything pulled from all ten passages, distractors included —
which is precisely why retrieval, not "use the whole graph", is needed in the extracted
case.

## Subgraph retrieval (`graph/retrieve.py`)

Two steps, mirroring how a person answers a multi-hop question against a graph:

1. **Entity linking.** Find the nodes the question actually mentions — the seeds. A
   bridge question ("...the director of film *Polish-Russian War*") has one seed; a
   comparison question ("Which came first, *A* or *B*?") has two. Linking is by normalized
   substring match of the entity in the question, backed by a token-coverage threshold.
2. **k-hop expansion.** Walk out from the seeds — edges treated as undirected, since a
   chain may need to be followed either way — and collect every triple within `k` hops
   (default 3). Those triples are the subgraph the generator reads.

If nothing links (rare), the retriever falls back to the whole per-question graph rather
than answering on an empty context.

## Answering (`answer/`)

The retrieved subgraph is **linearized** into one-line "passages" (`subject — relation —
object.`) and handed to the generator as a list of `RetrievedPassage` — the *same* object
type the text-RAG system feeds it. This is the crux of a fair comparison: graph and text
systems share one generator (FLAN-T5-large) and one calling convention; the *only* thing
that differs is whether the context is distilled triples or raw paragraphs.

This reuse is why the project sits on top of Project 1: `groundedrag`'s generator,
retrieval, and metrics are imported wholesale, and the graph layer is the only new code.

## Path faithfulness (`eval/path_faithfulness.py`)

This is the grounding check Move 1 could not do. Single-step NLI cannot verify a
compositional multi-hop answer because the hops are implicit in free text. The graph makes
them explicit, so we can verify them one at a time:

1. Locate the answer as a node in the retrieved subgraph.
2. Find a path from a question seed to that answer node.
3. Check **every edge on the path is provenance-verified** — it has a source sentence, and
   that sentence actually mentions the edge's object.

`path_faithful` is true only if a supported path exists end to end. It fails loudly when
the graph lacks a verified chain to the answer — which is exactly what happens when
extraction drops a hop (the chain breaks) or fabricates one (the edge has no supporting
sentence). On the gold graph it is near-total by construction; on the extracted graph it
drops, and that drop is a grounding-level view of the extraction tax — complementary to the
accuracy view.

This is the concrete pay-off of the Move 1 → Move 2 argument: the limitation that single-step
NLI couldn't verify multi-hop grounding is *resolved* here, because a graph with provenance
turns "is this multi-hop answer grounded?" into a sequence of single-edge checks.

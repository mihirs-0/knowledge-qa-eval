"""Subgraph retrieval: question -> the relevant triples.

Two steps, mirroring how a person answers a multi-hop question over a graph:

1. **Entity linking** — find the graph nodes the question actually mentions (the seeds).
   For a bridge question the seed is the starting entity ("...film Polish-Russian War");
   for a comparison question there are two seeds (both compared entities).
2. **k-hop expansion** — walk out from the seeds (edges treated as undirected, because a
   chain may need to be followed either way) and collect every triple within `hops`.

The collected triples are the subgraph the generator gets to read. For the gold graph
this returns the clean fact chain; for the noisy extracted graph it filters the
relevant neighbourhood out of everything pulled from the distractor passages — the step
that makes the graph usable rather than just a pile of triples.
"""

from __future__ import annotations

import re

import networkx as nx

from ..schema import Triple
from .build import norm_entity

_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    "the a an of in on at to and or who what when where which is was were be been "
    "first come out later earlier die died born".split()
)
# Generic head nouns that must not, on their own, link a node — otherwise the noise node
# "film" links to every question that contains the word "film".
_GENERIC = frozenset(
    "film movie novel book song show series album game band person city town country "
    "director actor writer author name place date year".split()
)


def _content_tokens(s: str) -> set[str]:
    return {t for t in _WORD.findall(s.lower()) if t not in _STOP}


def link_entities(question: str, graph: nx.MultiDiGraph, max_seeds: int = 4) -> list[str]:
    """Return the graph nodes the question actually mentions.

    Robust to the noisy extracted graph, which contains junk nodes ("film", single
    letters) that a naive substring match links to everything. A node links only on a
    *distinctive* signal: a multi-word phrase match, or a shared content token that is not
    a generic head noun. Seeds are ranked by overlap and capped, so retrieval starts from
    the few entities the question is really about.
    """
    q_norm = " ".join(_WORD.findall(question.lower()))
    q_tokens = _content_tokens(question)

    scored: list[tuple[str, int]] = []
    for node_id, data in graph.nodes(data=True):
        if len(node_id) < 3:
            continue  # drop single letters / fragments
        node_tokens = _content_tokens(data.get("label", node_id))
        if not node_tokens:
            continue
        overlap = node_tokens & q_tokens
        distinctive = {t for t in overlap if t not in _GENERIC and len(t) >= 4}
        # A multi-word entity appearing verbatim in the question is a strong link; a single
        # generic-word overlap ("film") is not enough on its own. This is what kills the
        # junk-node links the naive matcher produced.
        phrase_match = len(node_id) >= 5 and " " in node_id and node_id in q_norm
        if phrase_match or len(overlap) >= 2 or distinctive:
            score = len(overlap) + (5 if phrase_match else 0) + (2 if distinctive else 0)
            scored.append((node_id, score))

    scored.sort(key=lambda x: x[1], reverse=True)
    return [n for n, _ in scored[:max_seeds]]


def retrieve_subgraph(question: str, graph: nx.MultiDiGraph, hops: int = 2,
                      max_triples: int = 12) -> list[Triple]:
    """The `max_triples` triples nearest the question's entities, within `hops`.

    Two changes that matter a lot in the extracted (noisy) graph: a tighter hop radius, and
    a **cap with proximity ranking**. The extracted graph is dense, so an unbounded k-hop
    neighbourhood can pull 40–60 triples — far too many for the generator, which then
    drowns and emits garbage. Ranking edges by their distance to a seed and keeping only the
    closest few preserves the answer chain (it sits right next to the seed) while dropping
    the distant noise. This is ordinary retrieval hygiene — precision at the top — applied
    to a graph.
    """
    seeds = link_entities(question, graph)
    if not seeds:
        return _all_triples(graph)[:max_triples]

    undirected = graph.to_undirected(as_view=True)
    dist: dict[str, int] = {}
    for seed in seeds:
        if seed in undirected:
            for node, d in nx.single_source_shortest_path_length(undirected, seed, cutoff=hops).items():
                dist[node] = min(dist.get(node, 1_000), d)

    seen, scored = set(), []
    for u, v, data in graph.edges(data=True):
        if u not in dist and v not in dist:
            continue
        t: Triple = data["triple"]
        if t.key in seen:
            continue
        seen.add(t.key)
        proximity = min(dist.get(u, 1_000), dist.get(v, 1_000))  # closer to a seed = better
        scored.append((proximity, t))

    scored.sort(key=lambda x: x[0])
    return [t for _, t in scored[:max_triples]]


def _all_triples(graph: nx.MultiDiGraph) -> list[Triple]:
    seen, out = set(), []
    for _, _, data in graph.edges(data=True):
        t = data["triple"]
        if t.key not in seen:
            seen.add(t.key)
            out.append(t)
    return out

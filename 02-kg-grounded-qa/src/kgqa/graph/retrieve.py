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
_STOP = frozenset("the a an of in on at to and or film movie who what when where which is was".split())


def _content_tokens(s: str) -> set[str]:
    return {t for t in _WORD.findall(s.lower()) if t not in _STOP}


def link_entities(question: str, graph: nx.MultiDiGraph) -> list[str]:
    """Return node ids the question mentions, by normalized substring or token coverage."""
    q_norm = " ".join(_WORD.findall(question.lower()))
    q_tokens = _content_tokens(question)
    seeds = []
    for node_id, data in graph.nodes(data=True):
        label = data.get("label", node_id)
        if not node_id:
            continue
        # Substring match of the (multi-word) entity in the question is the strong signal.
        if node_id in q_norm:
            seeds.append(node_id)
            continue
        # Otherwise require the entity's content tokens to be well covered by the question.
        ent_tokens = _content_tokens(label)
        if ent_tokens and len(ent_tokens & q_tokens) / len(ent_tokens) >= 0.75:
            seeds.append(node_id)
    return seeds


def retrieve_subgraph(question: str, graph: nx.MultiDiGraph, hops: int = 3) -> list[Triple]:
    """Triples within `hops` of any entity the question mentions, de-duplicated."""
    seeds = link_entities(question, graph)
    if not seeds:
        # No link: fall back to the whole (small) graph rather than answering on nothing.
        return _all_triples(graph)

    undirected = graph.to_undirected(as_view=True)
    reachable: set[str] = set()
    for seed in seeds:
        if seed in undirected:
            reachable |= set(nx.single_source_shortest_path_length(undirected, seed, cutoff=hops))

    seen, triples = set(), []
    for u, v, data in graph.edges(data=True):
        if u in reachable or v in reachable:
            t: Triple = data["triple"]
            if t.key not in seen:
                seen.add(t.key)
                triples.append(t)
    return triples


def _all_triples(graph: nx.MultiDiGraph) -> list[Triple]:
    seen, out = set(), []
    for _, _, data in graph.edges(data=True):
        t = data["triple"]
        if t.key not in seen:
            seen.add(t.key)
            out.append(t)
    return out

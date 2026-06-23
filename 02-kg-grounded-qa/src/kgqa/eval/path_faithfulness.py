"""Path faithfulness — the grounding check the graph makes possible.

Move 1's finding was that single-step NLI cannot verify a compositional multi-hop answer:
the hops are implicit in free text. A knowledge graph makes them explicit, so we can ask
the question NLI couldn't: **is there a path from the question's entities to the answer,
made of edges that are each backed by a real source sentence?**

For one (question, answer, subgraph) we:

1. locate the answer as a node in the subgraph,
2. find a path from a question-mentioned seed to that answer node,
3. check every edge on the path is *provenance-verified* — it has a source sentence, and
   that sentence actually mentions the edge's object.

`path_faithful` is true only if all three hold. This is per-hop grounding: it fails
loudly when the graph doesn't actually contain a supported chain to the answer — which is
exactly what happens when extraction drops or fabricates a hop.
"""

from __future__ import annotations

import re

import networkx as nx

from ..graph.build import build_graph, norm_entity
from ..graph.retrieve import link_entities
from ..schema import Triple

_WORD = re.compile(r"[a-z0-9]+")


def _norm(s: str) -> str:
    return " ".join(_WORD.findall(s.lower()))


def _find_answer_node(graph: nx.MultiDiGraph, answer: str) -> str | None:
    """Locate the node corresponding to the answer (exact, then containment match)."""
    na = norm_entity(answer)
    if na in graph:
        return na
    for node_id, data in graph.nodes(data=True):
        if na and (na in node_id or node_id in na):
            return node_id
    return None


def _edge_verified(triple: Triple) -> bool:
    """An edge is verified if its source sentence exists and actually mentions the object."""
    if not triple.source_sentence:
        return False
    return _norm(triple.object) in _norm(triple.source_sentence)


def path_faithfulness(question: str, answer: str, subgraph: list[Triple]) -> dict:
    graph = build_graph(subgraph)
    ans_node = _find_answer_node(graph, answer)
    seeds = link_entities(question, graph)

    result = {
        "answer_in_graph": ans_node is not None,
        "path_found": False,
        "path_len": None,
        "path_faithful": False,
    }
    if ans_node is None or not seeds:
        return result

    undirected = graph.to_undirected(as_view=True)
    best_path = None
    for seed in seeds:
        if seed in undirected and ans_node in undirected and nx.has_path(undirected, seed, ans_node):
            path = nx.shortest_path(undirected, seed, ans_node)
            if best_path is None or len(path) < len(best_path):
                best_path = path
    if not best_path:
        return result

    result["path_found"] = True
    result["path_len"] = len(best_path) - 1

    # Verify every edge on the path. MultiDiGraph stores edges in either direction.
    all_verified = True
    for u, v in zip(best_path, best_path[1:]):
        triples = []
        for a, b in ((u, v), (v, u)):
            if graph.has_edge(a, b):
                triples += [d["triple"] for d in graph.get_edge_data(a, b).values()]
        if not any(_edge_verified(t) for t in triples):
            all_verified = False
            break
    result["path_faithful"] = all_verified
    return result

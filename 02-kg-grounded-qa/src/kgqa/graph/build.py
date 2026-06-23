"""Build a knowledge graph from triples.

Nodes are entities (keyed by a normalized name so "Xawery Żuławski" mentioned twice is
one node — light entity resolution); directed edges carry the relation and, crucially,
the originating `Triple` with its provenance. A `MultiDiGraph` is used because two
entities can be linked by more than one relation.

The graph is built per question. For gold triples it is tiny (the 2–4 fact chain); for
extracted triples it is larger and noisier (everything pulled from all 10 passages,
distractors included), which is exactly why subgraph *retrieval* — not just "use the
whole graph" — is needed for the extracted case.
"""

from __future__ import annotations

import re

import networkx as nx

from ..schema import Triple

_WORD = re.compile(r"[a-z0-9]+")


def norm_entity(name: str) -> str:
    return " ".join(_WORD.findall(name.lower()))


def build_graph(triples: list[Triple]) -> nx.MultiDiGraph:
    g = nx.MultiDiGraph()
    for t in triples:
        s, o = norm_entity(t.subject), norm_entity(t.object)
        if not s or not o:
            continue
        # Keep a human-readable label; first spelling seen wins.
        g.add_node(s, label=g.nodes.get(s, {}).get("label", t.subject))
        g.add_node(o, label=g.nodes.get(o, {}).get("label", t.object))
        g.add_edge(s, o, relation=t.relation, triple=t)
    return g

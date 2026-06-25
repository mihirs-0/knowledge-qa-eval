"""Tests for the knowledge-graph layer: graph build/retrieve, provenance, path
faithfulness, and extraction. All run without the neural generator (synthetic triples +
spaCy), so they're fast and need no model downloads beyond the cached spaCy model.
"""

from kgqa.dataset import _record_to_example
from kgqa.extract.spacy_ie import extract_triples
from kgqa.graph.build import build_graph
from kgqa.graph.retrieve import link_entities, retrieve_subgraph
from kgqa.eval.path_faithfulness import path_faithfulness
from kgqa.schema import Triple


def _chain():
    # film -> director -> mother chain, with provenance.
    return [
        Triple("Polish-Russian War", "director", "Xawery Zulawski",
               source_sentence="Polish-Russian War is a film directed by Xawery Zulawski.",
               source_title="Polish-Russian War"),
        Triple("Xawery Zulawski", "mother", "Malgorzata Braunek",
               source_sentence="Xawery Zulawski is the son of Malgorzata Braunek.",
               source_title="Xawery Zulawski"),
    ]


def test_entity_linking_and_khop_retrieval():
    g = build_graph(_chain())
    q = "Who is the mother of the director of film Polish-Russian War?"
    seeds = link_entities(q, g)
    assert "polish russian war" in seeds          # the question's entity is linked
    sub = retrieve_subgraph(q, g, hops=3)
    assert len(sub) == 2                            # both hops reached from the seed


def test_path_faithfulness_traces_verified_chain():
    q = "Who is the mother of the director of film Polish-Russian War?"
    out = path_faithfulness(q, "Malgorzata Braunek", _chain())
    assert out["answer_in_graph"] is True
    assert out["path_found"] is True
    assert out["path_len"] == 2                     # two hops
    assert out["path_faithful"] is True             # every edge has a supporting source sentence


def test_path_faithfulness_fails_without_provenance():
    # Same chain but the second edge's source sentence does not mention the object.
    chain = _chain()
    chain[1] = Triple("Xawery Zulawski", "mother", "Malgorzata Braunek",
                      source_sentence="Xawery Zulawski is a Polish director.",  # no object support
                      source_title="Xawery Zulawski")
    out = path_faithfulness("... director of film Polish-Russian War?", "Malgorzata Braunek", chain)
    assert out["path_found"] is True
    assert out["path_faithful"] is False            # the unsupported hop breaks faithfulness


def test_provenance_alignment_from_record():
    rec = {
        "_id": "x1", "type": "compositional",
        "question": "Who is the mother of the director of film F?",
        "answer": "M",
        "context": [
            ["F (film)", ["F is a film.", "F is directed by D."]],
            ["D", ["D is a director.", "D is the son of M."]],
        ],
        "supporting_facts": [["F (film)", 1], ["D", 1]],
        "evidences": [["F", "director", "D"], ["D", "mother", "M"]],
    }
    ex = _record_to_example(rec)
    assert ex.n_hops == 2
    # The first gold triple's subject "F" aligns to title "F (film)" -> its sentence.
    t0 = ex.gold_triples[0]
    assert t0.source_sentence == "F is directed by D."


def test_extractor_pulls_directed_by():
    from groundedrag.schema import Passage

    p = Passage("p0", "d", "Beat Girl",
                "Beat Girl is a 1960 British film directed by Edmond T. Greville.")
    triples = extract_triples([p])
    # The participial "directed by" relation should be recovered, attributed to the film.
    assert any(t.relation.endswith("by") and "greville" in t.object.lower()
               and "beat girl" in t.subject.lower() for t in triples)


def test_rebel_output_parser():
    # REBEL emits `<triplet> SUBJECT <subj> OBJECT <obj> RELATION`; the parser must recover
    # (subject, relation, object) in that order. Pure decoding logic, no model needed.
    from kgqa.extract.rebel_ie import parse_triplets

    decoded = ("<s><triplet> Polish-Russian War <subj> Xawery Zulawski <obj> director "
               "<triplet> Xawery Zulawski <subj> Malgorzata Braunek <obj> mother</s>")
    triples = parse_triplets(decoded)
    assert ("Polish-Russian War", "director", "Xawery Zulawski") in triples
    assert ("Xawery Zulawski", "mother", "Malgorzata Braunek") in triples

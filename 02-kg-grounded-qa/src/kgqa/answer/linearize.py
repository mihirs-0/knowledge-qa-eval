"""Turn a retrieved subgraph into context the generator can read.

Each triple becomes a one-line "passage" (`subject — relation — object.`). We deliberately
feed the generator the *same kind of object* a text-RAG system feeds it — a list of
`RetrievedPassage` — so the only thing that differs between the graph and text systems is
the **content** of the context (distilled triples vs raw paragraphs), never the
generator or the plumbing. That is what makes the comparison fair.
"""

from __future__ import annotations

from groundedrag.schema import Passage, RetrievedPassage

from ..schema import Triple


def linearize(triples: list[Triple]) -> list[RetrievedPassage]:
    contexts = []
    for i, t in enumerate(triples):
        passage = Passage(
            passage_id=f"triple::{i}",
            doc_id="kg",
            title="",  # the verbalized triple already names the subject
            text=t.verbalize(),
        )
        contexts.append(RetrievedPassage(passage=passage, retriever_score=1.0, rank=i))
    return contexts

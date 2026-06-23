"""Core records for the knowledge-graph QA project.

A `Triple` is the unit the whole project is built on — a `(subject, relation, object)`
fact, optionally carrying the **source sentence** it came from. That provenance is the
point: a knowledge graph is only trustworthy for QA if every edge can be traced back to
the text that asserts it, which is exactly what lets us check grounding *per hop* — the
thing single-step NLI could not do for free text in Move 1.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Triple:
    subject: str
    relation: str
    object: str
    # Provenance: the sentence (and its document title) that asserts this fact. Present
    # for gold triples and for extracted triples; None only if it could not be aligned.
    source_sentence: str | None = None
    source_title: str | None = None

    def verbalize(self) -> str:
        """A natural-language rendering the generator can read."""
        return f"{self.subject} — {self.relation} — {self.object}."

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.subject.lower().strip(), self.relation.lower().strip(), self.object.lower().strip())


@dataclass
class KGExample:
    """One 2WikiMultiHop question with everything both systems need to answer it."""

    qid: str
    question: str
    answer: str
    qtype: str                       # 2Wiki type: compositional / inference / comparison / bridge_comparison
    n_hops: int                      # number of gold evidence triples — the hop-count axis
    passages: list                   # list[groundedrag.schema.Passage] — the 10 context paragraphs
    gold_triples: list[Triple] = field(default_factory=list)

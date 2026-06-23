"""Core data structures passed between stages of the pipeline.

Everything in the system is one of these small, explicit records. Keeping the
contracts in one place means the retriever, generator, and eval harness all agree
on what a "passage" or an "answer" is, and a reviewer can read this file first to
understand the whole data flow before touching any logic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class Passage:
    """A chunk of source text that the retriever can return as evidence.

    `doc_id` identifies the source document (e.g. a Wikipedia article); `passage_id`
    is unique per chunk. `title` is carried through because grounding judgements and
    citations read much better with the source title attached.
    """

    passage_id: str
    doc_id: str
    title: str
    text: str
    # Optional provenance, useful when ingesting from a real dump.
    url: Optional[str] = None
    char_start: Optional[int] = None
    char_end: Optional[int] = None


@dataclass
class RetrievedPassage:
    """A passage plus the scores it picked up on the way through retrieval.

    Two scores are kept separately on purpose: the first-stage dense (or lexical)
    `retriever_score` and the second-stage `reranker_score`. Keeping both lets the
    eval layer answer questions like "did the reranker actually change the ordering,
    or is it cosmetic?" — a question that matters for cost/quality trade-offs.
    """

    passage: Passage
    retriever_score: float
    reranker_score: Optional[float] = None
    rank: Optional[int] = None  # final rank after the last stage that ran

    @property
    def score(self) -> float:
        """The score that determines final ordering (reranker if present)."""
        return self.reranker_score if self.reranker_score is not None else self.retriever_score


@dataclass
class Citation:
    """A claim-to-evidence link the generator emits.

    The generator is asked to answer using bracketed citation markers like ``[1]``
    that index into the retrieved passages. We resolve each marker back to the
    passage it points at so the citation-accuracy metric can check whether the cited
    passage actually supports the sentence that cites it.
    """

    marker: str            # e.g. "[1]"
    passage_id: str        # the passage the marker resolves to
    sentence: str          # the answer sentence that carried this marker


@dataclass
class Answer:
    """The end-to-end output for one question.

    `abstained` is first-class, not an afterthought: a system that says "I don't
    know" when the evidence is insufficient is doing the right thing, and the eval
    harness scores that behaviour explicitly rather than counting it as a wrong
    answer.
    """

    question: str
    text: str
    abstained: bool
    citations: list[Citation] = field(default_factory=list)
    contexts: list[RetrievedPassage] = field(default_factory=list)
    # Free-form, backend-specific diagnostics (model name, latencies, raw logprobs...).
    meta: dict = field(default_factory=dict)

    @property
    def cited_passage_ids(self) -> set[str]:
        return {c.passage_id for c in self.citations}


@dataclass
class QAExample:
    """One labelled evaluation item.

    `answers` is a list because open-domain QA gold answers are sets of acceptable
    aliases. `gold_passage_ids`, when present, lets us compute retrieval recall.
    `is_answerable=False` items are the abstention probes: the right behaviour is to
    refuse, and answering them confidently is the failure we want to catch.
    """

    qid: str
    question: str
    answers: list[str] = field(default_factory=list)
    gold_passage_ids: list[str] = field(default_factory=list)
    is_answerable: bool = True

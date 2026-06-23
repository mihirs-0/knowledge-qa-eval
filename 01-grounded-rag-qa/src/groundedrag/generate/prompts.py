"""Prompt templates for the neural generator.

The *grounding contract* in plain language — two obligations the harness then checks:

1. Answer only from the provided context (grounding).
2. If the context does not contain the answer, say exactly "I don't know." (abstention).

A note learned from running this: small instruction-tuned models (FLAN-T5-base) follow a
short, direct grounded-QA instruction well, but collapse to degenerate output if you also
demand an inline citation format like ``[2]`` in the same prompt — they emit the marker
*instead of* the answer. So citation *format* is not forced on a weak generator here;
attribution is measured from whatever markers a capable model emits, and the lexical
case study (Project 1) is where citation precision/coverage is demonstrated cleanly. The
prompt keeps the two obligations that a base model can actually honour.
"""

from __future__ import annotations

from ..schema import RetrievedPassage

# The full contract, kept as documentation. A capable model can be given this verbatim;
# the prompt actually sent to a base model is the shorter `build_prompt` below.
SYSTEM_INSTRUCTION = (
    "Answer the question using only the context. Do not use outside knowledge. "
    "If the context does not contain the answer, reply exactly: I don't know."
)

ABSTAIN_STRING = "I don't know."


def format_context(passages: list[RetrievedPassage]) -> str:
    """Render retrieved passages as a numbered block the model (and citations) index into.

    The 1-based numbering is the same numbering `citations.py` parses back out, so if a
    capable model does emit ``[n]`` markers they resolve to the right passage.
    """
    lines = []
    for i, rp in enumerate(passages, start=1):
        title = rp.passage.title.strip()
        prefix = f"[{i}] ({title}) " if title else f"[{i}] "
        lines.append(prefix + rp.passage.text.strip())
    return "\n".join(lines)


def build_prompt(question: str, passages: list[RetrievedPassage], reasoning: bool = False) -> str:
    """Build the generator prompt.

    `reasoning=True` asks the model to state the chain of facts before the answer. This is
    what makes multi-hop grounding *measurable*: a bare entity answer hides its hops, so a
    confabulated intermediate step is invisible; an exposed chain turns each hop into a
    single sentence the faithfulness scorer can check against the evidence. It needs a
    generator strong enough to follow it (FLAN-T5-large, not -base).
    """
    if reasoning:
        return (
            "Use only the context to answer the question. First state the facts from the "
            "context that lead to the answer, then give the final answer. If the context "
            "does not contain the answer, reply exactly: I don't know.\n\n"
            f"Context:\n{format_context(passages)}\n\n"
            f"Question: {question}\nFacts and answer:"
        )
    return (
        "Answer the question using only the context below. "
        "If the context does not contain the answer, reply exactly: I don't know.\n\n"
        f"Context:\n{format_context(passages)}\n\n"
        f"Question: {question}\nAnswer:"
    )

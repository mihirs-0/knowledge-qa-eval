"""Controlled baselines used to validate that the eval harness has teeth.

A detector you cannot show catches a known failure is just a number generator. To trust
the faithfulness and citation metrics, we need a system that is *deliberately* ungrounded
in a known way and confirm the harness scores it down even when its answers are correct.
That is what `ConfabulatingGenerator` is for — it is an evaluation instrument, not a
product component, which is why it lives under `eval/` and not `generate/`.

`ConfabulatingGenerator` models the single most important real-world RAG failure: the
model gets the answer *right* but pads it with confident, specific detail that no
retrieved passage supports ("confabulated elaboration"). On a correctness metric it ties
a properly grounded system; on groundedness and citation precision it should fall apart.
If the harness cannot see that gap, the harness is broken.
"""

from __future__ import annotations

from ..schema import Answer, Citation, RetrievedPassage


class ConfabulatingGenerator:
    """Right answer, ungrounded elaboration, no honest citation.

    Args:
        memory: question (verbatim) -> a correct short answer the model "knows".
        elaboration: a templated clause appended to every answer using tokens that do
            **not** appear in the corpus, so the padding is provably unsupported. This is
            what a fluent model's confabulation looks like, in a controlled, reproducible
            form.
    """

    def __init__(self, memory: dict[str, str], elaboration: str):
        self.memory = memory
        self.elaboration = elaboration

    def generate(self, question: str, contexts: list[RetrievedPassage]) -> Answer:
        known = self.memory.get(question)
        if known is None:
            # Closed-book overconfidence: it answers anyway rather than abstaining.
            known = "It is widely documented"
        text = f"{known}, {self.elaboration}."
        # It cites the top passage regardless of whether that passage supports the claim —
        # the citation is decorative, which is exactly what citation precision should catch.
        citations = []
        if contexts:
            citations = [Citation(marker="[1]", passage_id=contexts[0].passage.passage_id, sentence=text)]
            text = f"{known}, {self.elaboration} [1]."
        return Answer(
            question=question,
            text=text,
            abstained=False,  # never abstains — overconfident by construction
            citations=citations,
            contexts=contexts,
            meta={"backend": "confabulating-baseline"},
        )

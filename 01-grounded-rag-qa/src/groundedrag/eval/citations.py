"""Citation accuracy — are the citations honest?

A citation is a promise: "this specific passage supports this specific claim." This
scorer checks the promise independently of the generator's own bookkeeping. For each
citation we take the cited passage as the premise and the citing sentence as the
hypothesis and ask the entailment scorer whether the passage actually supports it.

Two failure modes are reported, because they are different problems:

* **Citation precision** — of the citations the answer made, how many point at a passage
  that genuinely supports the claim? Low precision means the system cites things that do
  not back it up (citation hallucination).
* **Citation coverage (recall)** — of the answer's claim-bearing sentences, how many
  carry at least one citation at all? Low coverage means the system asserts things
  without attributing them, even if what it does cite is correct.

A system can score perfectly on answer accuracy and badly on either of these. That gap
is the product this metric exists to surface.
"""

from __future__ import annotations

from ..generate.generator import split_sentences, _content_terms, _CITE_RE
from ..schema import Answer


def _passage_text_by_id(answer: Answer) -> dict[str, str]:
    return {c.passage.passage_id: c.passage.text for c in answer.contexts}


def score_citations(answer: Answer, scorer, threshold: float) -> dict:
    if answer.abstained:
        return {
            "applicable": False,
            "citation_precision": None,
            "citation_coverage": None,
            "n_citations": 0,
            "details": [],
        }

    by_id = _passage_text_by_id(answer)

    # --- Precision: each made citation, checked against the passage it names. ---
    details = []
    supported = 0
    for cit in answer.citations:
        premise = by_id.get(cit.passage_id, "")
        claim = _CITE_RE.sub("", cit.sentence).strip()
        score = scorer.entailment(premise, claim) if premise else 0.0
        ok = bool(premise) and score >= threshold
        supported += int(ok)
        details.append(
            {
                "marker": cit.marker,
                "passage_id": cit.passage_id,
                "entailment": round(float(score), 4),
                "supported": ok,
            }
        )
    citation_precision = supported / len(answer.citations) if answer.citations else None

    # --- Coverage: do the answer's claim sentences carry any citation at all? ---
    claim_sentences = [s for s in split_sentences(answer.text) if _content_terms(_CITE_RE.sub("", s))]
    cited_sentences = [s for s in claim_sentences if _CITE_RE.search(s)]
    citation_coverage = (len(cited_sentences) / len(claim_sentences)) if claim_sentences else None

    return {
        "applicable": True,
        "citation_precision": citation_precision,
        "citation_coverage": citation_coverage,
        "n_citations": len(answer.citations),
        "details": details,
    }

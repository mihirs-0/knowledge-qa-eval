"""Faithfulness / grounding — the metric at the centre of the whole portfolio.

Definition used here: an answer is *faithful* if every claim it makes is entailed by the
evidence the system retrieved. This is distinct from correctness. A claim can be true in
the world (so it matches the gold answer) yet not be supported by the retrieved passages
— that is a grounding failure, and it is invisible to exact-match. It is the failure the
case study in `RESULTS.md` is built around.

The unit of judgement is the **sentence**. For each answer sentence we compute an
entailment score against the retrieved evidence and call the sentence grounded if that
score clears `faithfulness_threshold`. The answer's faithfulness is the fraction of its
sentences that are grounded, plus a strict all-or-nothing `fully_grounded` flag.

Two interchangeable scorers, same interface (`entailment(premise, hypothesis) -> float`):

* `LexicalEntailment` — content-term coverage of the hypothesis by the premise. Crude,
  but monotonic with grounding and, crucially, download-free, so the case study is
  reproducible anywhere.
* `NLIEntailment` — a proper natural-language-inference cross-encoder returning P(entail).
  This is the metric you would actually ship; the lexical one is its stand-in for the
  demo.
"""

from __future__ import annotations

import re

from ..config import EvalConfig
from ..generate.generator import split_sentences, _content_terms, _CITE_RE
from ..schema import Answer

# Strip citation markers before judging a sentence — "[2]" is not part of the claim.
def _claim_text(sentence: str) -> str:
    return _CITE_RE.sub("", sentence).strip()


def _hypothesis(question: str, claim: str) -> str:
    """Turn a claim into a proposition the entailment scorer can judge.

    A short answer ("Małgorzata Braunek") is an entity, not a statement, so NLI against
    it is ill-defined and scores low even when the entity is right there in the evidence.
    For short claims we fold in the question to form a proposition ("...? Małgorzata
    Braunek"); long claims are already propositions and stand alone. The 6-word cutoff is
    why the (long-sentence) Project 1 case study is unaffected by this.
    """
    if len(claim.split()) >= 6:
        return claim
    q = question.strip().rstrip("?").strip()
    return f"{q}? {claim}"


class LexicalEntailment:
    def entailment(self, premise: str, hypothesis: str) -> float:
        h_terms = _content_terms(hypothesis)
        if not h_terms:
            return 1.0  # an empty claim is trivially supported
        p_terms = _content_terms(premise)
        return len(h_terms & p_terms) / len(h_terms)


class NLIEntailment:
    def __init__(self, config: EvalConfig):
        self.config = config
        self._model = None
        self._entail_idx = None

    @property
    def model(self):
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:  # pragma: no cover
                raise ImportError(
                    "NLIEntailment needs sentence-transformers. Use the neural extras or "
                    "the lexical backend."
                ) from exc
            self._model = CrossEncoder(self.config.nli_model)
            # NLI heads output [contradiction, entailment, neutral] or similar; resolve
            # the entailment column by label name when available.
            labels = getattr(self._model.config, "id2label", {}) or {}
            self._entail_idx = next(
                (i for i, name in labels.items() if "entail" in str(name).lower()), 1
            )
        return self._model

    def entailment(self, premise: str, hypothesis: str) -> float:
        import numpy as np

        logits = self.model.predict([(premise, hypothesis)])
        scores = np.asarray(logits)[0]
        if scores.ndim == 0:  # regression-style cross-encoder
            return float(scores)
        exp = np.exp(scores - scores.max())
        probs = exp / exp.sum()
        return float(probs[self._entail_idx])


def build_faithfulness_scorer(config: EvalConfig, backend: str):
    return LexicalEntailment() if backend == "lexical" else NLIEntailment(config)


def score_faithfulness(answer: Answer, scorer, threshold: float) -> dict:
    """Score one answer's grounding against its retrieved evidence.

    Each claim is scored as the **max entailment over the individual retrieved passages**,
    not against their concatenation. Two reasons, both learned from real multi-hop runs:
    a single-hop claim ("the director of X is D") is entailed by exactly one passage, so
    max-over-passages is the right semantics; and concatenating 5 passages overflows the
    NLI cross-encoder's token limit and silently truncates the supporting one. A claim is
    grounded if *some* retrieved passage entails it. Abstentions are excluded.
    """
    if answer.abstained:
        return {"applicable": False, "groundedness": None, "fully_grounded": None, "sentences": []}

    premises = [c.passage.text for c in answer.contexts] or [""]
    sentence_reports = []
    for sentence in split_sentences(answer.text):
        claim = _claim_text(sentence)
        if not claim:
            continue
        hyp = _hypothesis(answer.question, claim)
        score = max(scorer.entailment(p, hyp) for p in premises)
        sentence_reports.append(
            {"sentence": claim, "entailment": round(float(score), 4), "grounded": score >= threshold}
        )

    if not sentence_reports:
        return {"applicable": False, "groundedness": None, "fully_grounded": None, "sentences": []}

    grounded = [s["grounded"] for s in sentence_reports]
    return {
        "applicable": True,
        "groundedness": sum(grounded) / len(grounded),
        "fully_grounded": all(grounded),
        "sentences": sentence_reports,
    }

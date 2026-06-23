"""The grounded generator, in two interchangeable forms.

Both forms honour the same contract and return the same `Answer` record:

* `ExtractiveGenerator` (lexical backend, no downloads) answers by selecting the
  best-supported sentence from the retrieved passages and citing the passage it came
  from. Its abstention is grounded in *evidence coverage*: if the retrieved passages do
  not cover the question's content words, it returns "I don't know." rather than
  surfacing a weakly-related sentence. This makes abstention a real, inspectable
  decision in the download-free demo.

* `Seq2SeqGenerator` (neural backend) prompts a FLAN-T5 model with the grounding
  contract from `prompts.py`, parses the citations it emits, and abstains either when
  the model itself says "I don't know." or when the top retrieval score is below the
  confidence threshold (a guard against fluent-but-ungrounded answers).

Citation parsing lives here because the generator *declares* its citations; the eval
layer's job is to independently *verify* them. Keeping declaration and verification in
different modules is deliberate — the checker must not trust the generator's bookkeeping.
"""

from __future__ import annotations

import math
import re

from ..config import Config, GeneratorConfig
from ..schema import Answer, Citation, RetrievedPassage
from .prompts import ABSTAIN_STRING, build_prompt

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_CITE_RE = re.compile(r"\[(\d+)\]")

# A compact stopword list — enough to keep evidence-coverage meaningful without pulling
# in a tokeniser dependency on the lexical path.
_STOPWORDS = frozenset(
    """a an and are as at be by for from has have how in is it its of on or that the to
    was were what when where which who whom why will with did does do done """.split()
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _content_terms(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS}


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_SPLIT_RE.split(text.strip()) if s.strip()]


def _attach_marker(sentence: str, marker: str) -> str:
    """Place a citation marker *inside* the sentence (before terminal punctuation).

    If the marker is appended after the final period, sentence-splitting treats it as a
    sentence of its own and the citation-coverage metric cannot see that the claim was
    attributed. Keeping the marker inside the sentence is the difference between a
    citation that the eval layer counts and one it silently misses.
    """
    s = sentence.rstrip()
    if s and s[-1] in ".!?":
        return f"{s[:-1].rstrip()} {marker}{s[-1]}"
    return f"{s} {marker}"


def parse_citations(answer_text: str, contexts: list[RetrievedPassage]) -> list[Citation]:
    """Resolve ``[n]`` markers in `answer_text` back to passage ids, per sentence.

    A marker whose number falls outside the context range is dropped here (it cannot be
    resolved); the citation-accuracy metric will separately count it as a malformed /
    unsupported citation. We do not silently invent a target.
    """
    citations: list[Citation] = []
    for sentence in split_sentences(answer_text):
        for m in _CITE_RE.finditer(sentence):
            idx = int(m.group(1))
            if 1 <= idx <= len(contexts):
                citations.append(
                    Citation(
                        marker=f"[{idx}]",
                        passage_id=contexts[idx - 1].passage.passage_id,
                        sentence=sentence,
                    )
                )
    return citations


class ExtractiveGenerator:
    def __init__(self, config: GeneratorConfig):
        self.config = config

    def generate(self, question: str, contexts: list[RetrievedPassage]) -> Answer:
        q_terms = _content_terms(question)
        if not contexts or not q_terms:
            return self._abstain(question, contexts, confidence=0.0)

        # Pick the passage with the best content-term coverage of the question.
        best_idx, best_cov = 0, -1.0
        for i, rp in enumerate(contexts):
            cov = len(q_terms & _content_terms(rp.passage.text)) / len(q_terms)
            if cov > best_cov:
                best_idx, best_cov = i, cov

        if best_cov < self.config.abstain_threshold:
            return self._abstain(question, contexts, confidence=best_cov)

        # Within that passage, pick the sentence that best overlaps the question.
        passage = contexts[best_idx].passage
        sentences = split_sentences(passage.text) or [passage.text]
        answer_sentence = max(
            sentences, key=lambda s: len(q_terms & _content_terms(s))
        )
        marker = f"[{best_idx + 1}]"
        text = _attach_marker(answer_sentence, marker)
        citations = [Citation(marker=marker, passage_id=passage.passage_id, sentence=text)]
        return Answer(
            question=question,
            text=text,
            abstained=False,
            citations=citations,
            contexts=contexts,
            meta={"backend": "extractive", "confidence": round(best_cov, 4)},
        )

    def _abstain(self, question, contexts, confidence: float) -> Answer:
        return Answer(
            question=question,
            text=ABSTAIN_STRING,
            abstained=True,
            citations=[],
            contexts=contexts,
            meta={"backend": "extractive", "confidence": round(confidence, 4)},
        )


class Seq2SeqGenerator:
    def __init__(self, config: GeneratorConfig):
        self.config = config
        self._tok = None
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            except ImportError as exc:  # pragma: no cover
                raise ImportError(
                    "Seq2SeqGenerator needs transformers. Install the neural extras or "
                    "use `backend: lexical`."
                ) from exc
            self._tok = AutoTokenizer.from_pretrained(self.config.model)
            self._model = AutoModelForSeq2SeqLM.from_pretrained(self.config.model)

    def generate(self, question: str, contexts: list[RetrievedPassage]) -> Answer:
        self._load()
        # Confidence guard: a fluent answer over weak evidence should still abstain.
        # Cross-encoder rerank scores are unbounded logits, while cosine scores are already
        # ~[0,1]; map anything out of range through a sigmoid so `abstain_threshold` is a
        # comparable relevance probability either way.
        raw_top = max((c.score for c in contexts), default=0.0)
        top_score = raw_top if 0.0 <= raw_top <= 1.0 else 1.0 / (1.0 + math.exp(-raw_top))
        prompt = build_prompt(question, contexts, reasoning=self.config.expose_reasoning)
        inputs = self._tok(
            prompt, return_tensors="pt", truncation=True,
            max_length=self.config.max_input_tokens,
        )
        out = self._model.generate(**inputs, max_new_tokens=self.config.max_new_tokens)
        text = self._tok.decode(out[0], skip_special_tokens=True).strip()

        # Robust abstention detection: a reasoning-style answer may wrap the refusal in a
        # sentence rather than emitting it verbatim.
        low = text.lower()
        said_idk = ("i don't know" in low or "i dont know" in low
                    or low.rstrip(".").strip() in {"unknown", "not enough information"})
        weak_evidence = top_score < self.config.abstain_threshold
        if said_idk or weak_evidence:
            return Answer(
                question=question, text=ABSTAIN_STRING, abstained=True,
                citations=[], contexts=contexts,
                meta={"backend": "seq2seq", "model": self.config.model,
                      "top_score": round(float(top_score), 4),
                      "reason": "model_idk" if said_idk else "weak_evidence"},
            )

        citations = parse_citations(text, contexts)
        return Answer(
            question=question, text=text, abstained=False,
            citations=citations, contexts=contexts,
            meta={"backend": "seq2seq", "model": self.config.model,
                  "top_score": round(float(top_score), 4)},
        )


def build_generator(config: Config):
    if config.backend == "lexical":
        return ExtractiveGenerator(config.generator)
    if config.backend == "neural":
        return Seq2SeqGenerator(config.generator)
    raise ValueError(f"unknown backend {config.backend!r}")

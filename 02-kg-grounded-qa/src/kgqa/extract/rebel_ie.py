"""End-to-end relation extraction with REBEL (Babelscape/rebel-large).

The spaCy extractor (`spacy_ie.py`) is a generic dependency-based open-IE baseline; it pays
a large extraction tax because it misses the relation phrasings Wikipedia leans on. REBEL
is a purpose-built seq2seq relation-extraction model — it reads text and emits `(subject,
relation, object)` triples directly, with relations drawn from a Wikidata-style schema.
Swapping it in is the upgrade that turns the graph's *deployable* number from "below
text-only" toward "above it."

Design choices that matter:
- **Per sentence.** REBEL is run on individual sentences, so each extracted triple's
  provenance is the exact sentence it came from — which keeps path-faithfulness honest
  (a triple is verified against the one sentence that produced it, not a whole paragraph).
- **Batched, greedy.** Sentences are batched and decoded greedily to keep CPU wall-clock
  tractable over thousands of sentences.

`parse_triplets` implements REBEL's standard linearized-output decoder.
"""

from __future__ import annotations

import re

from ..schema import Triple

_TOK = None
_MODEL = None
_SENT = re.compile(r"(?<=[.!?])\s+")


def _load():
    global _TOK, _MODEL
    if _MODEL is None:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        _TOK = AutoTokenizer.from_pretrained("Babelscape/rebel-large")
        _MODEL = AutoModelForSeq2SeqLM.from_pretrained("Babelscape/rebel-large")
    return _TOK, _MODEL


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT.split(text.strip()) if s.strip()]


def parse_triplets(decoded: str) -> list[tuple[str, str, str]]:
    """Decode REBEL's linearized output into (subject, relation, object) tuples.

    REBEL emits `<triplet> SUBJECT <subj> OBJECT <obj> RELATION` (repeated). This is the
    canonical parser from the REBEL reference implementation.
    """
    triplets, subject, relation, object_, current = [], "", "", "", None
    text = decoded.replace("<s>", "").replace("<pad>", "").replace("</s>", "")
    for token in text.split():
        if token == "<triplet>":
            current = "t"
            if relation:
                triplets.append((subject.strip(), relation.strip(), object_.strip()))
                relation = ""
            subject = ""
        elif token == "<subj>":
            current = "s"
            if relation:
                triplets.append((subject.strip(), relation.strip(), object_.strip()))
            object_ = ""
        elif token == "<obj>":
            current = "o"
            relation = ""
        else:
            if current == "t":
                subject += " " + token
            elif current == "s":
                object_ += " " + token
            elif current == "o":
                relation += " " + token
    if subject and relation and object_:
        triplets.append((subject.strip(), relation.strip(), object_.strip()))
    return triplets


def extract_triples(passages, batch_size: int = 32) -> list[Triple]:
    """Extract triples from a list of `groundedrag.schema.Passage` (one question's context)."""
    tok, model = _load()
    units = [(sent, p.title) for p in passages for sent in _sentences(p.text)]
    out: list[Triple] = []
    for i in range(0, len(units), batch_size):
        chunk = units[i : i + batch_size]
        enc = tok([u[0] for u in chunk], return_tensors="pt", truncation=True,
                  max_length=128, padding=True)
        gen = model.generate(**enc, max_length=128, num_beams=1)
        decoded = tok.batch_decode(gen, skip_special_tokens=False)
        for (sent, title), d in zip(chunk, decoded):
            for s, r, o in parse_triplets(d):
                if s and r and o:
                    out.append(Triple(s, r, o, source_sentence=sent, source_title=title))
    return out


def make_extractor():
    """Return an extractor function `KGExample -> list[Triple]`."""
    return lambda ex: extract_triples(ex.passages)

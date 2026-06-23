"""Open information extraction with spaCy — the 'real' triples, vs the gold ceiling.

Off-the-shelf dependency-based extraction: for each sentence, pull (subject, relation,
object) from verbs and copulas, where subject/object are noun chunks or named entities.
This is intentionally *not* a tuned, dataset-specific extractor — the point of the
extraction-tax experiment is to measure what a generic extractor costs you versus perfect
triples, so a generic extractor is the honest choice. Every extracted triple keeps the
sentence it came from as provenance, so path-faithfulness applies to it too.

It handles the patterns that carry most Wikipedia facts:
- copula:        "X is a 1960 British film"            -> (X, is, film)
- passive+agent: "X was directed by Y"                 -> (X, directed by, Y)
- subject-verb-object and verb+preposition:            "X won Y", "X born in Z"
"""

from __future__ import annotations

from ..schema import Triple

_NLP = None


def _nlp():
    global _NLP
    if _NLP is None:
        import spacy

        _NLP = spacy.load("en_core_web_sm")
    return _NLP


_PRONOUNS = frozenset("he she it they him her them his hers its their this that which who".split())
_DETERMINERS = frozenset("a an the this that these those".split())


def _phrase(token, chunk_of) -> str:
    """The noun-chunk text for a token, falling back to the token itself."""
    chunk = chunk_of.get(token.i)
    text = chunk.text if chunk is not None else token.text
    # Strip a leading determiner so "a 1960 British film" -> "1960 British film".
    toks = text.split()
    if toks and toks[0].lower() in _DETERMINERS:
        toks = toks[1:]
    return " ".join(toks).strip()


def _resolve(text: str, title: str) -> str:
    """Cheap coreference: a pronoun subject refers to the passage's page entity."""
    if text.lower().strip() in _PRONOUNS:
        return title
    return text


def _ok(text: str) -> bool:
    t = text.lower().strip()
    return bool(t) and t not in _PRONOUNS and t not in _DETERMINERS and len(t) > 1


def _triples_from_sentence(sent, title: str) -> list[Triple]:
    chunk_of = {}
    for chunk in sent.noun_chunks:
        for tok in chunk:
            chunk_of[tok.i] = chunk

    # The sentence's primary subject — used as a fallback for participles ("...film
    # directed by Y") whose own subject lives on the noun they modify.
    root = sent.root
    root_subj = next((w for w in root.lefts if w.dep_ in ("nsubj", "nsubjpass")), None)
    sent_subject = _resolve(_phrase(root_subj, chunk_of), title) if root_subj is not None else title

    triples: list[Triple] = []
    for tok in sent:
        if tok.pos_ not in ("VERB", "AUX"):
            continue
        own_subjects = [w for w in tok.lefts if w.dep_ in ("nsubj", "nsubjpass")]
        is_modifier = tok.dep_ in ("acl", "relcl", "advcl") or tok.tag_ == "VBN"

        targets: list[tuple[str, object]] = []
        for w in tok.rights:
            if w.dep_ in ("dobj", "attr", "oprd", "acomp"):
                targets.append((tok.lemma_, w))
            elif w.dep_ == "prep":
                for p in w.children:
                    if p.dep_ == "pobj":
                        targets.append((f"{tok.lemma_} {w.text}", p))
            elif w.dep_ == "agent":  # passive "directed by Y"
                for p in w.children:
                    if p.dep_ == "pobj":
                        targets.append((f"{tok.lemma_} by", p))
        if not targets:
            continue

        # Subjects: the verb's own, or (for participial modifiers) the sentence subject.
        if own_subjects:
            subjects = [_resolve(_phrase(s, chunk_of), title) for s in own_subjects]
        elif is_modifier:
            subjects = [sent_subject]
        else:
            continue

        for s_txt in subjects:
            for rel, o in targets:
                o_txt = _phrase(o, chunk_of)
                if _ok(s_txt) and _ok(o_txt) and s_txt.lower() != o_txt.lower():
                    triples.append(
                        Triple(s_txt, rel.strip(), o_txt, source_sentence=sent.text, source_title=title)
                    )
    return triples


def extract_triples(passages) -> list[Triple]:
    """Extract triples from a list of `groundedrag.schema.Passage` (one question's context)."""
    nlp = _nlp()
    triples: list[Triple] = []
    for p in passages:
        doc = nlp(p.text)
        for sent in doc.sents:
            triples.extend(_triples_from_sentence(sent, p.title))
    return triples


def make_extractor():
    """Return an extractor function `KGExample -> list[Triple]` for run_comparison."""
    return lambda ex: extract_triples(ex.passages)

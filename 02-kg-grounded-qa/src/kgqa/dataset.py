"""Load 2WikiMultiHop into `KGExample`s — passages + gold triples with provenance.

Reuses groundedrag's dataset download path (one source of truth for the file) but reads
the raw records directly, because this project needs three things the Move 1 adapter
doesn't surface: the question *type*, the *hop count* (number of gold evidence triples),
and **provenance** — the source sentence behind each gold triple. Provenance is what
makes per-hop grounding checkable.
"""

from __future__ import annotations

import json
import re

from groundedrag.benchmarks.twowiki import _resolve_path
from groundedrag.schema import Passage

from .schema import KGExample, Triple

_WORD = re.compile(r"[a-z0-9]+")


def _norm(s: str) -> str:
    return " ".join(_WORD.findall(s.lower()))


def _align_provenance(subject: str, support: list[tuple[str, str]]) -> tuple[str | None, str | None]:
    """Map a gold triple to its source sentence by matching the triple subject to a
    supporting-fact title. Returns (source_title, source_sentence).

    2Wiki titles carry disambiguators the triple subject drops ("Polish-Russian War" vs
    "Polish-Russian War (film)"), so the match is normalized substring + token overlap
    rather than exact equality.
    """
    nsub = _norm(subject)
    sub_toks = set(nsub.split())
    best, best_score = None, 0.0
    for title, sentence in support:
        ntitle = _norm(title)
        if not ntitle:
            continue
        if nsub and (nsub in ntitle or ntitle in nsub):
            return title, sentence  # clean containment match wins immediately
        overlap = len(sub_toks & set(ntitle.split())) / max(1, len(sub_toks))
        if overlap > best_score:
            best, best_score = (title, sentence), overlap
    if best and best_score >= 0.5:
        return best
    return None, None


def _record_to_example(rec: dict) -> KGExample:
    qid = str(rec["_id"])
    context = rec["context"]  # list of [title, [sentences]]

    passages = [
        Passage(passage_id=f"{qid}::p{i}", doc_id=qid, title=title, text=" ".join(sents).strip())
        for i, (title, sents) in enumerate(context)
    ]

    # Supporting sentences, addressed by (title, sentence index).
    ctx_by_title = {title: sents for title, sents in context}
    support: list[tuple[str, str]] = []
    for title, sent_idx in rec.get("supporting_facts", []):
        sents = ctx_by_title.get(title, [])
        if 0 <= sent_idx < len(sents):
            support.append((title, sents[sent_idx]))

    gold_triples = []
    for ev in rec.get("evidences", []):
        if len(ev) != 3:
            continue
        s, r, o = (str(x).strip() for x in ev)
        src_title, src_sent = _align_provenance(s, support)
        gold_triples.append(Triple(s, r, o, source_sentence=src_sent, source_title=src_title))

    return KGExample(
        qid=qid,
        question=rec["question"],
        answer=str(rec["answer"]),
        qtype=rec.get("type", "unknown"),
        n_hops=len([e for e in rec.get("evidences", []) if len(e) == 3]),
        passages=passages,
        gold_triples=gold_triples,
    )


def load_2wiki_kg(
    path_or_repo: str = "voidful/2WikiMultihopQA",
    split: str = "dev",
    limit: int | None = 150,
) -> list[KGExample]:
    path = _resolve_path(path_or_repo, split)
    with open(path, "r", encoding="utf-8") as fh:
        records = json.load(fh)
    if limit is not None:
        records = records[:limit]
    return [_record_to_example(rec) for rec in records]

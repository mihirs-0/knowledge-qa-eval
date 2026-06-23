"""Adapter: 2WikiMultiHopQA -> the groundedrag schema.

2WikiMultiHop is a multi-hop QA set where each question ships its own ~10 candidate
passages (2 gold + 8 distractors), so retrieval happens *within the provided context* —
no global Wikipedia index, and the whole thing runs on a laptop in minutes. Multi-hop is
the right stress test for grounding: the answer requires composing facts that never
co-occur in one passage, which is exactly where a generator can reach the right final
answer by confabulating an intermediate hop.

This adapter does three things:

1. Turns each record's titled paragraphs into `Passage` objects (one passage per
   paragraph) and marks the gold ones from `supporting_facts`.
2. Optionally builds **abstention probes**: copies of questions with their gold passages
   *removed*, leaving only distractors. The answer is no longer supported by the context,
   so the correct behaviour is to abstain. This is a legitimate missing-evidence test
   condition — categorically different from a rigged system — and it is what re-activates
   the hallucination-rate axis on a benchmark that otherwise has no unanswerable items.
3. Carries the gold **evidence triples** through untouched, so the same loaded dataset
   becomes the ground truth for the knowledge-graph project (Move 2).

Source: `voidful/2WikiMultihopQA` `dev.json`, which preserves the original schema
(`question`, `answer`, `context`, `supporting_facts`, `evidences`).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

from ..schema import Passage, QAExample

_SPLIT_FILE = {"dev": "dev.json", "validation": "dev.json", "train": "train.json", "test": "test.json"}


@dataclass
class MultiHopDataset:
    examples: list[QAExample]
    contexts_by_qid: dict[str, list[Passage]]
    # Gold evidence triples per *original* question id — the free ground truth for Move 2.
    triples_by_qid: dict[str, list[tuple[str, str, str]]] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.examples)


def _resolve_path(path_or_repo: str, split: str) -> str:
    """Return a local path to the split json, downloading from the Hub if needed."""
    if os.path.exists(path_or_repo):
        return path_or_repo
    from huggingface_hub import hf_hub_download

    fname = _SPLIT_FILE.get(split, "dev.json")
    return hf_hub_download(path_or_repo, fname, repo_type="dataset")


def _record_to_passages(qid: str, context: list) -> tuple[list[Passage], list[str], list[str]]:
    """Build passages from a record's context; return (passages, gold_titles, all_titles).

    `context` is a list of `[title, [sentence, ...]]`. One passage per paragraph; the
    gold set is resolved later from supporting_facts titles.
    """
    passages, titles = [], []
    for i, entry in enumerate(context):
        title, sentences = entry[0], entry[1]
        passages.append(
            Passage(
                passage_id=f"{qid}::p{i}",
                doc_id=qid,
                title=title,
                text=" ".join(sentences).strip(),
            )
        )
        titles.append(title)
    return passages, titles


def load_2wiki(
    path_or_repo: str = "voidful/2WikiMultihopQA",
    split: str = "dev",
    limit: int | None = 200,
    strip_gold_n: int = 30,
) -> MultiHopDataset:
    """Load and adapt 2WikiMultiHop.

    Args:
        path_or_repo: a local json path, or a Hub dataset id to download `dev.json` from.
        split: which split file to read.
        limit: number of answerable questions to take (deterministic prefix, for repro).
        strip_gold_n: how many of those to also emit as gold-stripped abstention probes.
    """
    path = _resolve_path(path_or_repo, split)
    with open(path, "r", encoding="utf-8") as fh:
        records = json.load(fh)
    if limit is not None:
        records = records[:limit]

    examples: list[QAExample] = []
    contexts_by_qid: dict[str, list[Passage]] = {}
    triples_by_qid: dict[str, list[tuple[str, str, str]]] = {}
    gold_ids_by_qid: dict[str, list[str]] = {}

    for rec in records:
        qid = str(rec["_id"])
        passages, titles = _record_to_passages(qid, rec["context"])
        gold_titles = {sf[0] for sf in rec.get("supporting_facts", [])}
        gold_ids = [p.passage_id for p, t in zip(passages, titles) if t in gold_titles]

        examples.append(
            QAExample(
                qid=qid,
                question=rec["question"],
                answers=[str(rec["answer"])],
                gold_passage_ids=gold_ids,
                is_answerable=True,
            )
        )
        contexts_by_qid[qid] = passages
        gold_ids_by_qid[qid] = gold_ids
        triples_by_qid[qid] = [tuple(e) for e in rec.get("evidences", []) if len(e) == 3]

    # Abstention probes: same question, gold passages removed -> unanswerable-given-context.
    for rec in records[:strip_gold_n]:
        qid = str(rec["_id"])
        gold_set = set(gold_ids_by_qid[qid])
        distractors = [p for p in contexts_by_qid[qid] if p.passage_id not in gold_set]
        probe_qid = f"{qid}::nogold"
        examples.append(
            QAExample(
                qid=probe_qid,
                question=rec["question"],
                answers=[str(rec["answer"])],  # kept for reference only; scoring ignores it
                gold_passage_ids=[],           # nothing in context supports it now
                is_answerable=False,           # correct behaviour is to abstain
            )
        )
        contexts_by_qid[probe_qid] = distractors

    return MultiHopDataset(examples, contexts_by_qid, triples_by_qid)

"""The experiment: graph-grounded vs text-only RAG on the same questions.

Runs each configured system over the same `KGExample`s with a **shared generator**, scores
answers with Move 1's metrics, and slices the results **by hop count** — because the
hypothesis under test is not "graph wins" but "graph's advantage depends on hops." The
result is the comparison table, whichever way it falls.

Systems:
- `text`            — Move 1's dense-retrieval + rerank RAG over the raw passages.
- `graph_gold`      — graph built from 2Wiki's gold triples (the ceiling: does graph
                      grounding help when extraction is perfect?).
- `graph_extracted` — graph built from triples extracted from the passages (the real
                      number; the gap to `graph_gold` is the extraction tax).
"""

from __future__ import annotations

import sys
import time
from statistics import mean

from groundedrag.config import Config
from groundedrag.eval.metrics import score_answer
from groundedrag.schema import QAExample

from ..answer.pipeline import GraphGroundedQA, HybridQA, TextRAG
from .path_faithfulness import path_faithfulness


def _score(answer, qa: QAExample) -> dict:
    acc = score_answer(answer, qa)
    return {
        "contains_gold": acc["contains_gold"],
        "exact_match": acc["exact_match"],
        "f1": round(acc["f1"], 4),
        "abstained": answer.abstained,
        "answer": answer.text,
    }


def _agg(values):
    vals = [v for v in values if v is not None]
    return round(mean(vals), 4) if vals else None


def run_comparison(examples, config: Config, systems=("text", "graph_gold"), extractor=None,
                   progress: bool = True) -> dict:
    from groundedrag.generate.generator import Seq2SeqGenerator

    generator = Seq2SeqGenerator(config.generator)          # shared across all systems
    needs_text = "text" in systems or "hybrid" in systems
    text_rag = TextRAG(config, generator) if needs_text else None
    graph_qa = GraphGroundedQA(generator) if any(s.startswith("graph") for s in systems) else None
    hybrid = HybridQA(generator, text_rag) if "hybrid" in systems else None

    per_item, t0 = [], time.time()
    for i, ex in enumerate(examples, start=1):
        qa = QAExample(ex.qid, ex.question, [ex.answer], is_answerable=True)
        row = {"qid": ex.qid, "question": ex.question, "qtype": ex.qtype,
               "n_hops": ex.n_hops, "gold": ex.answer}

        if "text" in systems:
            row["text"] = _score(text_rag.answer(ex.question, ex.passages), qa)

        if "graph_gold" in systems:
            ans, sub = graph_qa.answer(ex.question, ex.gold_triples)
            sc = _score(ans, qa)
            sc["path"] = path_faithfulness(ex.question, ex.answer, sub)
            sc["n_triples_used"] = len(sub)
            row["graph_gold"] = sc

        if "graph_extracted" in systems:
            triples = extractor(ex) if extractor else []
            ans, sub = graph_qa.answer(ex.question, triples)
            sc = _score(ans, qa)
            sc["path"] = path_faithfulness(ex.question, ex.answer, sub)
            sc["n_triples_total"] = len(triples)
            sc["n_triples_used"] = len(sub)
            row["graph_extracted"] = sc

        if "hybrid" in systems:
            triples = extractor(ex) if extractor else []
            ans, sub = hybrid.answer(ex.question, ex.passages, triples)
            sc = _score(ans, qa)
            sc["path"] = path_faithfulness(ex.question, ex.answer, sub)
            row["hybrid"] = sc

        per_item.append(row)
        if progress and (i % 10 == 0 or i == len(examples)):
            print(f"  [{i}/{len(examples)}] {i/(time.time()-t0+1e-9):.1f} q/s", file=sys.stderr, flush=True)

    return {"systems": list(systems), "per_item": per_item, **_aggregate(per_item, systems)}


def _aggregate(per_item, systems) -> dict:
    def acc(rows, sys_):
        return _agg([r[sys_]["contains_gold"] for r in rows if sys_ in r])

    by_system = {s: {
        "contains_gold": acc(per_item, s),
        "exact_match": _agg([r[s]["exact_match"] for r in per_item if s in r]),
        "f1": _agg([r[s]["f1"] for r in per_item if s in r]),
    } for s in systems}

    # Path faithfulness for any system that carries a subgraph (graph_* and hybrid).
    for s in systems:
        rows = [r for r in per_item if s in r and "path" in r[s]]
        if rows:
            by_system[s]["path_faithful"] = _agg([1.0 if r[s]["path"]["path_faithful"] else 0.0 for r in rows])
            by_system[s]["answer_in_graph"] = _agg([1.0 if r[s]["path"]["answer_in_graph"] else 0.0 for r in rows])

    hop_buckets = sorted({r["n_hops"] for r in per_item})
    by_hops = {
        h: {s: acc([r for r in per_item if r["n_hops"] == h], s) for s in systems}
        for h in hop_buckets
    }
    qtypes = sorted({r["qtype"] for r in per_item})
    by_type = {
        qt: {s: acc([r for r in per_item if r["qtype"] == qt], s) for s in systems}
        for qt in qtypes
    }
    counts_by_hops = {h: sum(1 for r in per_item if r["n_hops"] == h) for h in hop_buckets}

    return {"by_system": by_system, "by_hops": by_hops, "by_type": by_type,
            "counts_by_hops": counts_by_hops, "n_examples": len(per_item)}

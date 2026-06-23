"""Run the graph-vs-text comparison on 2WikiMultiHop.

    python -m kgqa.cli --limit 120 --systems text,graph_gold,graph_extracted \
        --generator-model google/flan-t5-large --out results/comparison.json

Prints the headline comparison (overall, by hop count, by question type) and writes the
full per-item results to JSON.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from groundedrag.config import Config

from . import load_2wiki_kg
from .eval.compare import run_comparison


def _fmt(x):
    return "—" if x is None else f"{x * 100:.1f}%"


def _table(title, rows, systems):
    out = [f"\n### {title}", "", "| " + " | ".join(["bucket", *systems]) + " |",
           "|" + "---|" * (len(systems) + 1)]
    for label, vals in rows:
        out.append("| " + " | ".join([str(label), *[_fmt(vals.get(s)) for s in systems]]) + " |")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="kgqa", description=__doc__)
    ap.add_argument("--limit", type=int, default=120)
    ap.add_argument("--systems", default="text,graph_gold,graph_extracted")
    ap.add_argument("--generator-model", default="google/flan-t5-large")
    ap.add_argument("--hops", type=int, default=3, help="k-hop subgraph expansion radius.")
    ap.add_argument("--dataset", default="voidful/2WikiMultihopQA")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    systems = tuple(s.strip() for s in args.systems.split(",") if s.strip())
    cfg = Config()
    cfg.backend = "neural"
    cfg.generator.model = args.generator_model

    extractor = None
    if "graph_extracted" in systems:
        from .extract.spacy_ie import make_extractor

        extractor = make_extractor()

    print(f"[kgqa] loading 2Wiki (limit={args.limit}) ...", file=sys.stderr)
    examples = load_2wiki_kg(args.dataset, limit=args.limit)
    print(f"[kgqa] {len(examples)} questions; systems={systems}; running ...", file=sys.stderr)

    res = run_comparison(examples, cfg, systems=systems, extractor=extractor)

    # Headline tables.
    print(f"\n# Graph-grounded vs text-only RAG — 2WikiMultiHop (n={res['n_examples']})")
    print(_table("Overall (answer accuracy = contains-gold)",
                 [("contains-gold", {s: res["by_system"][s]["contains_gold"] for s in systems}),
                  ("exact-match", {s: res["by_system"][s]["exact_match"] for s in systems})],
                 systems))
    graph_systems = [s for s in systems if s.startswith("graph")]
    if graph_systems:
        print(_table("Graph grounding quality",
                     [("answer-in-graph", {s: res["by_system"][s].get("answer_in_graph") for s in graph_systems}),
                      ("path-faithful", {s: res["by_system"][s].get("path_faithful") for s in graph_systems})],
                     graph_systems))
    print(_table("By hop count", [(f"{h}-hop (n={res['counts_by_hops'][h]})", res["by_hops"][h])
                                  for h in sorted(res["by_hops"])], systems))
    print(_table("By question type", [(qt, res["by_type"][qt]) for qt in sorted(res["by_type"])], systems))

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        meta = {"dataset": args.dataset, "limit": args.limit, "systems": list(systems),
                "generator_model": args.generator_model, "hops": args.hops}
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump({"meta": meta, **res}, fh, indent=2, ensure_ascii=False)
        print(f"\n[saved] {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Command-line entry point.

    python -m groundedrag.cli ask "Who developed the theory of general relativity?"
    python -m groundedrag.cli eval        --config config/default.yaml --out runs/report.json
    python -m groundedrag.cli casestudy    --config config/default.yaml

`ask` answers a single question and shows its grounding. `eval` runs the full harness and
prints the quality report. `casestudy` is the headline: it runs a properly grounded
system and a controlled confabulating system over the same data and shows the metric
where they tie (correctness) next to the metrics where they do not (grounding, citation,
hallucination).
"""

from __future__ import annotations

import argparse
import os
import sys

import json

from .config import Config
from .dataio import load_corpus, load_qa
from .eval.baselines import ConfabulatingGenerator
from .eval.harness import EvalHarness
from .eval.report import format_comparison, format_report, save_json
from .pipeline import QAPipeline


def _load_config(path: str | None) -> Config:
    return Config.load(path)


def _cmd_ask(args) -> int:
    cfg = _load_config(args.config)
    corpus = load_corpus(args.corpus or cfg.corpus_path)
    pipe = QAPipeline(cfg).index(corpus)
    answer = pipe.answer(args.question)

    print(f"\nQ: {args.question}")
    print(f"A: {answer.text}")
    print(f"   abstained={answer.abstained}  backend={answer.meta.get('backend')}")
    if answer.citations:
        print("   citations:")
        for c in answer.citations:
            print(f"     {c.marker} -> {c.passage_id}")
    print("   evidence considered:")
    for rp in answer.contexts:
        print(f"     [{(rp.rank or 0) + 1}] ({rp.passage.title}) score={rp.score:.3f}")
        print(f"         {rp.passage.text[:120]}...")
    return 0


def _cmd_eval(args) -> int:
    cfg = _load_config(args.config)
    corpus = load_corpus(args.corpus or cfg.corpus_path)
    qa = load_qa(args.qa or cfg.qa_path)
    report = EvalHarness(cfg).run(corpus, qa)
    print(format_report(report, title=f"Grounded RAG QA — {cfg.backend} backend"))
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        save_json(report, args.out)
        print(f"\n[saved] {args.out}")
    return 0


def _cmd_casestudy(args) -> int:
    cfg = _load_config(args.config)
    corpus = load_corpus(args.corpus or cfg.corpus_path)
    qa = load_qa(args.qa or cfg.qa_path)

    # System A: the real grounded pipeline (default generator for the backend).
    grounded = EvalHarness(cfg).run(corpus, qa)

    # System B: identical retrieval + reranking, but a generator that answers correctly
    # while padding with unsupported detail and citing decoratively. Its "memory" is the
    # gold answers — i.e. it *knows* the answers, modelling a strong closed-book model.
    memory = {ex.question: (ex.answers[0] if ex.answers else "") for ex in qa if ex.is_answerable}
    confab_gen = ConfabulatingGenerator(
        memory=memory,
        # Padding made of tokens that appear nowhere in the corpus, so the elaboration is
        # provably unsupported and the harness must score it down.
        elaboration="a detail popularised by a twentieth-century almanac",
    )
    confab_pipe = QAPipeline(cfg, generator=confab_gen)
    confabulating = EvalHarness(cfg, pipeline=confab_pipe).run(corpus, qa)

    print(format_report(grounded, title="System A — grounded RAG"))
    print("\n" + "=" * 70 + "\n")
    print(format_report(confabulating, title="System B — confident but ungrounded"))
    print("\n" + "=" * 70 + "\n")
    print(format_comparison(grounded, confabulating, "Grounded RAG", "Confident/ungrounded"))
    return 0


def _cmd_bench(args) -> int:
    from .benchmarks import PerQuestionHarness, find_headline_cases, load_2wiki, summarize_case

    cfg = _load_config(args.config)
    if args.backend:
        cfg.backend = args.backend
    if args.generator_model:
        cfg.generator.model = args.generator_model
    if args.reasoning:
        cfg.generator.expose_reasoning = True
    if args.abstain_threshold is not None:
        cfg.generator.abstain_threshold = args.abstain_threshold
    if args.faithfulness_threshold is not None:
        cfg.eval.faithfulness_threshold = args.faithfulness_threshold

    print(f"[bench] loading 2Wiki (limit={args.limit}, strip_gold={args.strip_gold}) ...", file=sys.stderr)
    ds = load_2wiki(args.dataset, split=args.split, limit=args.limit, strip_gold_n=args.strip_gold)
    print(f"[bench] {len(ds.examples)} examples; backend={cfg.backend}; running ...", file=sys.stderr)

    report = PerQuestionHarness(cfg).run(ds)
    print(format_report(report, title=f"2WikiMultiHop — {cfg.backend} backend"))

    cases = find_headline_cases(report)
    print("\n" + "=" * 70)
    print(f"\nHEADLINE HUNT — {len(cases)} case(s): accuracy passes, grounding fails\n")
    for c in cases[: args.max_cases]:
        print(summarize_case(c))
        print("-" * 60)

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        out = {
            "meta": {
                "dataset": args.dataset, "split": args.split,
                "limit": args.limit, "strip_gold_n": args.strip_gold,
                "backend": cfg.backend,
                "generator_model": cfg.generator.model,
                "embedding_model": cfg.retriever.embedding_model,
                "reranker_model": cfg.reranker.model,
                "nli_model": cfg.eval.nli_model,
                "abstain_threshold": cfg.generator.abstain_threshold,
                "faithfulness_threshold": cfg.eval.faithfulness_threshold,
            },
            "report": report.to_dict(),
            # Candidates, NOT confirmed findings: on compositional multi-hop, single-step
            # NLI under-verifies grounding, so most of these are blind-spot artifacts.
            # See docs/BENCHMARK_2WIKI.md.
            "headline_note": "candidates to inspect; on multi-hop, single-step NLI "
                             "under-verifies grounding, so most are blind-spot artifacts",
            "headline_candidates": cases[: max(args.max_cases, 10)],
        }
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2, ensure_ascii=False)
        print(f"\n[saved] {args.out}", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    # Shared options live on a parent parser so they are accepted *after* the subcommand
    # (e.g. `groundedrag eval --config ...`), which is the natural place to type them.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default="config/default.yaml")
    common.add_argument("--corpus", default=None, help="Override corpus path.")
    common.add_argument("--qa", default=None, help="Override QA set path.")

    parser = argparse.ArgumentParser(prog="groundedrag", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_ask = sub.add_parser("ask", parents=[common], help="Answer a single question.")
    p_ask.add_argument("question")
    p_ask.set_defaults(func=_cmd_ask)

    p_eval = sub.add_parser("eval", parents=[common], help="Run the full quality harness.")
    p_eval.add_argument("--out", default=None, help="Write the JSON report here.")
    p_eval.set_defaults(func=_cmd_eval)

    p_cs = sub.add_parser("casestudy", parents=[common],
                          help="Run the grounded-vs-ungrounded comparison.")
    p_cs.set_defaults(func=_cmd_casestudy)

    p_bench = sub.add_parser("bench", parents=[common],
                             help="Run a multi-hop benchmark (2WikiMultiHop) end to end.")
    p_bench.add_argument("--dataset", default="voidful/2WikiMultihopQA",
                         help="Local json path or HF dataset id.")
    p_bench.add_argument("--split", default="dev")
    p_bench.add_argument("--limit", type=int, default=200, help="Answerable questions to evaluate.")
    p_bench.add_argument("--strip-gold", type=int, default=30,
                         help="Gold-stripped abstention probes to add.")
    p_bench.add_argument("--backend", default=None, choices=["lexical", "neural"],
                         help="Override config backend.")
    p_bench.add_argument("--generator-model", default=None,
                         help="Override the generator model (e.g. google/flan-t5-large).")
    p_bench.add_argument("--reasoning", action="store_true",
                         help="Ask the generator to expose its chain of facts.")
    p_bench.add_argument("--abstain-threshold", type=float, default=None)
    p_bench.add_argument("--faithfulness-threshold", type=float, default=None)
    p_bench.add_argument("--max-cases", type=int, default=10)
    p_bench.add_argument("--out", default=None, help="Write the results JSON here.")
    p_bench.set_defaults(func=_cmd_bench)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

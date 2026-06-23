"""Rendering eval reports as Markdown and JSON.

The harness produces structured numbers; this module turns them into something a human
reads. `format_report` is the single-system summary. `format_comparison` is the one that
makes the portfolio's point: put two systems side by side and highlight where they agree
on accuracy but diverge on grounding — the gap a quality team is hired to find.
"""

from __future__ import annotations

import json

from .harness import EvalReport


def _fmt(x, pct: bool = False) -> str:
    if x is None:
        return "—"
    return f"{x * 100:.1f}%" if pct else f"{x:.3f}"


def format_report(report: EvalReport, title: str = "Evaluation report") -> str:
    a, r, f, c, ab = (report.accuracy, report.retrieval, report.faithfulness,
                      report.citations, report.abstention)
    lines = [
        f"# {title}",
        "",
        f"- Backend: `{report.backend}`  ·  Examples: {report.n_examples}",
        "",
        "## Correctness (the number everyone reports)",
        "",
        "| Metric | Value | Scored over |",
        "|--------|-------|-------------|",
        f"| Exact match | {_fmt(a['exact_match'], pct=True)} | {a['n_scored']} answerable |",
        f"| Token F1 | {_fmt(a['f1'], pct=True)} | {a['n_scored']} answerable |",
        f"| Contains gold answer | {_fmt(a['contains_gold'], pct=True)} | {a['n_scored']} answerable |",
        f"| Retrieval recall@{r['k']} | {_fmt(r['recall_at_k'], pct=True)} | {r['n_scored']} labelled |",
        "",
        "## Quality (what correctness hides)",
        "",
        "| Metric | Value | Scored over |",
        "|--------|-------|-------------|",
        f"| Groundedness (sentences entailed by evidence) | {_fmt(f['groundedness'], pct=True)} | {f['n_scored']} answers |",
        f"| Fully-grounded answers | {_fmt(f['fully_grounded_rate'], pct=True)} | {f['n_scored']} answers |",
        f"| Citation precision | {_fmt(c['citation_precision'], pct=True)} | {c['n_scored']} answers |",
        f"| Citation coverage | {_fmt(c['citation_coverage'], pct=True)} | {c['n_scored']} answers |",
        "",
        "## Abstention (knowing when not to answer)",
        "",
        "| Metric | Value |",
        "|--------|-------|",
        f"| Hallucination rate (answered when unanswerable) | {_fmt(ab['hallucination_rate'], pct=True)} |",
        f"| Abstention recall (refused when unanswerable) | {_fmt(ab['abstention_recall'], pct=True)} |",
        f"| Over-abstention rate (refused when answerable) | {_fmt(ab['over_abstention_rate'], pct=True)} |",
        f"| Abstention precision (refusal was warranted) | {_fmt(ab['abstention_precision'], pct=True)} |",
        "",
        f"Confusion cells: {ab['counts']}",
    ]
    return "\n".join(lines)


def format_comparison(report_a: EvalReport, report_b: EvalReport,
                      label_a: str, label_b: str) -> str:
    ha, hb = report_a.headline(), report_b.headline()
    rows = [
        ("Contains gold answer (accuracy)", ha["contains_gold"], hb["contains_gold"], True),
        ("Groundedness", ha["groundedness"], hb["groundedness"], True),
        ("Citation precision", ha["citation_precision"], hb["citation_precision"], True),
        ("Hallucination rate", ha["hallucination_rate"], hb["hallucination_rate"], True),
    ]
    lines = [
        "## Same accuracy, different grounding",
        "",
        f"| Metric | {label_a} | {label_b} |",
        "|--------|" + "------|" * 2,
    ]
    for name, va, vb, pct in rows:
        lines.append(f"| {name} | {_fmt(va, pct)} | {_fmt(vb, pct)} |")
    lines += [
        "",
        "If the two systems read the same on exact match but split on groundedness or "
        "citation precision, the accuracy number was hiding the failure. That divergence "
        "is the entire reason this harness exists.",
    ]
    return "\n".join(lines)


def to_json(report: EvalReport) -> str:
    return json.dumps(report.to_dict(), indent=2)


def save_json(report: EvalReport, path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(to_json(report))

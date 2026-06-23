# Results

Every number here is produced by running the harness in this repo on the lexical backend
over the 10-question sample benchmark (`data/sample/`). Reproduce all of it with:

```bash
make eval         # the single-system report below
make casestudy    # the grounded-vs-ungrounded comparison
```

The sample set is small and curated by design — its job is to make the *evaluation*
reproducible and the headline phenomenon demonstrable, not to be a leaderboard. See
[SCALING.md](SCALING.md) for what changes at 10M passages.

---

## Single-system report — grounded RAG

| Axis | Metric | Value | Scored over |
|------|--------|:---:|---|
| Correctness | Exact match | 0.0% | 6 answerable |
| Correctness | Token F1 | 25.8% | 6 answerable |
| Correctness | **Contains gold answer** | **100.0%** | 6 answerable |
| Correctness | Retrieval recall@10 | 100.0% | 6 labelled |
| Quality | **Groundedness** | **100.0%** | 6 answers |
| Quality | Fully-grounded answers | 100.0% | 6 answers |
| Quality | **Citation precision** | **100.0%** | 6 answers |
| Quality | Citation coverage | 100.0% | 6 answers |
| Abstention | **Hallucination rate** | **0.0%** | 4 unanswerable |
| Abstention | Abstention recall | 100.0% | 4 unanswerable |
| Abstention | Over-abstention rate | 0.0% | 6 answerable |

Confusion cells: `answered=6, over_abstention=0, correct_refusal=4, hallucination=0`.

### Read the EM = 0% honestly

Exact match is **0%** while contains-gold is **100%**. That is not a failure — it is the
metric mismatch the methodology warns about. The extractive generator returns the full
supporting *sentence* ("Claude Shannon founded information theory in his 1948 paper…"),
not the short span "Claude Shannon", so it never string-equals the short gold answer.
EM is simply the wrong correctness view for sentence-level answers; contains-gold and F1
are the right ones. Reporting EM alone would make a perfectly correct, fully-grounded
system look broken — which is itself a small demonstration of the project's thesis.

---

## The headline: same accuracy, different grounding

Two systems, identical retrieval and reranking, generators swapped. System B *knows* the
right answers but pads them with unsupported detail and never abstains.

| Metric | System A — grounded RAG | System B — confident/ungrounded |
|--------|:---:|:---:|
| **Answer correctness** (contains gold) | **100%** | **100%** |
| Groundedness | 100% | 0% |
| Citation precision | 100% | 0% |
| Hallucination rate (unanswerable Qs) | 0% | 100% |

**They tie on the metric everyone reports and diverge completely on trustworthiness.** An
accuracy-only evaluation would have rated System B a perfectly good QA system. It is a
confabulator that happens to know the answers — and the moment it faces a question it
hasn't memorized (the four unanswerable probes), it hallucinates 100% of the time while
the grounded system refuses 100% of the time.

This is the whole argument for a Knowledge Quality function in one table.

---

## Per-item drill-down (why aggregates aren't enough)

The harness keeps per-item detail because the interesting findings live there. Two real
records from `runs/eval_report.json`:

A grounded, correctly-cited answer:

```json
{
  "question": "Who founded information theory?",
  "answer": "Claude Shannon founded information theory in his 1948 paper
             A Mathematical Theory of Communication [1].",
  "exact_match": 0.0, "contains_gold": 1.0,
  "groundedness": 1.0, "citation_precision": 1.0, "citation_coverage": 1.0,
  "abstention_cell": "answered"
}
```

A correct refusal on a question the corpus cannot support:

```json
{
  "question": "What is the capital city of Australia?",
  "answer": "I don't know.", "abstained": true,
  "abstention_cell": "correct_refusal"
}
```

The first shows EM and contains-gold disagreeing on a correct answer; the second shows
abstention scored as a *success*, not a missing answer. Neither is visible in a single
accuracy number.

---

## What I'd do next (and why it isn't faked here)

- **Risk–coverage curve.** Sweep `faithfulness_threshold` / `abstain_threshold` and plot
  quality against answer rate. The per-item output already contains everything needed; I
  left the sweep out rather than ship a curve from 10 toy questions, which would be
  meaningless.
- **Neural backend numbers on a real benchmark — done (Move 1).** The `neural` backend
  (FLAN-T5-large + dense retrieval + cross-encoder rerank + NLI) now runs against
  **2WikiMultiHopQA**: 41.3% answer accuracy, and a clean missing-evidence finding —
  the model hallucinates an answer on **36.7%** of gold-stripped probes, reciting facts
  from memory instead of abstaining. It also surfaced a real *metric* limitation (NLI
  under-verifies compositional multi-hop grounding). Full write-up + reproduce command:
  [**BENCHMARK_2WIKI.md**](BENCHMARK_2WIKI.md). Runs behind a flag; this repo's
  five-second demo is unchanged.
- **Inter-annotator / LLM-judge agreement** on the faithfulness labels, to calibrate the
  entailment threshold against human grounding judgements.

Each of these is a scale or compute step, not a missing capability — stated here so the
boundary between "built and measured" and "designed and next" is explicit.

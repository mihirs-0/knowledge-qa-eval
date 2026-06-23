# Evaluation methodology

This is the heart of the project. The pipeline is competent and conventional; the
evaluation is the part that reflects how I actually think about knowledge systems. The
governing idea is one I carried in from prior model-evaluation work:

> **A metric is only as good as the failure it can see. Optimize the metric that
> measures what you actually care about — not the one that's easy to count.**

For knowledge Q&A, the easy-to-count metric is answer accuracy (exact match / F1). It is
necessary but it is *blind to grounding*. The rest of this document defines the metrics
that aren't.

---

## The four axes

Every answer is scored on four axes. One is classic; three exist to catch what the
classic one misses.

### 1. Correctness — `metrics.py`

Standard, SQuAD-style, and reported because you must:

- **Exact match (EM):** normalized prediction equals a normalized gold answer.
- **Token F1:** best token-overlap F1 against any gold alias.
- **Contains-gold:** does the gold answer string appear in the prediction at all? The
  loosest view, and the one the case study leans on (below).
- **Retrieval recall@k:** did a gold passage make the top-k? Excludes unlabelled items
  rather than scoring them as misses.

Why three correctness views instead of one: they can **disagree**, and the disagreement
is informative. A long-form extractive answer ("Albert Einstein developed the theory of
general relativity…") scores **EM = 0** against the short gold "Albert Einstein" while
scoring **contains-gold = 100%**. Reporting only EM would make a perfectly correct system
look broken. Picking the right correctness view for the answer format *is* an evaluation
skill, and the harness exposes all three so the choice is explicit.

### 2. Faithfulness / grounding — `faithfulness.py`

**Definition:** an answer is faithful if every claim it makes is **entailed by the
evidence the system retrieved**. This is distinct from correctness — a claim can be true
in the world yet unsupported by the retrieved passages, and that is a grounding failure
even when the answer matches the gold.

- **Unit of judgement: the sentence.** Each answer sentence (citation markers stripped)
  is scored for entailment against the concatenated retrieved evidence.
- **Grounded** iff the entailment score clears `faithfulness_threshold` (default 0.5).
- **Groundedness** = fraction of an answer's sentences that are grounded.
- **Fully-grounded** = all of them. (A strict, all-or-nothing flag, because one
  ungrounded sentence in an otherwise-grounded answer is still a fabrication.)

Two interchangeable entailment scorers behind one interface:

| Scorer | What it computes | When |
|--------|------------------|------|
| `LexicalEntailment` | fraction of the claim's content terms present in the evidence | lexical backend (no downloads) |
| `NLIEntailment` | P(entailment) from an NLI cross-encoder | neural backend (what you'd ship) |

The lexical scorer is crude but **monotonic with grounding** and reproducible anywhere,
which is what makes the case study runnable without a GPU. The NLI scorer is the real
one; it resolves the entailment class by label name so it works across NLI heads.

### 3. Citation accuracy — `citations.py`

A citation is a promise: *this passage supports this claim*. The harness checks the
promise **independently of the generator's own bookkeeping** — it re-runs entailment
between the cited passage and the citing sentence. Two different failures, reported
separately because they are different problems:

- **Citation precision:** of the citations made, how many point at a passage that
  genuinely supports the claim? Low precision = citation hallucination (it cites things
  that don't back it up).
- **Citation coverage:** of the answer's claim-bearing sentences, how many carry any
  citation at all? Low coverage = unattributed assertions, even if what *is* cited is
  correct.

A system can ace answer accuracy and fail either of these. That is the whole point.

### 4. Abstention — `abstention.py`

For a knowledge system, a confident wrong answer to an unanswerable question is worse
than a refusal. So "I don't know" is first-class and gets its own confusion matrix,
crossing *answerable?* with *abstained?*:

|                       | abstained = yes        | abstained = no          |
|-----------------------|------------------------|-------------------------|
| **answerable = yes**  | over-abstention (FN)   | answered                |
| **answerable = no**   | correct refusal (TN)   | **hallucination (FP)**  |

The dangerous cell is bottom-right. Headline metrics:

- **Hallucination rate** = answered / unanswerable. Lower is safer.
- **Abstention recall** = correct refusals / unanswerable. Higher is better.
- **Over-abstention rate** = refused / answerable. The counterweight — a system can't win
  by refusing everything.
- **Abstention precision** = correct refusals / all refusals. Was a refusal warranted?

---

## The headline case study: how plain accuracy hides a grounding failure

A detector you cannot show catching a known failure is just a number generator. So the
harness is validated against a **controlled ungrounded baseline**
(`eval/baselines.py`), and that validation *is* the portfolio's headline result.

**Setup.** Two systems run over the same questions with identical retrieval and
reranking — only the generator differs:

- **System A — grounded RAG:** answers with the supporting sentence and cites it; abstains
  when evidence is insufficient.
- **System B — confident but ungrounded:** *knows* the correct answers (its memory is
  seeded with them, modelling a strong closed-book model), but pads each answer with a
  confident clause built from tokens that appear in **no** passage, cites the top passage
  decoratively, and never abstains.

**Result** (computed by the harness; reproduce with `make casestudy`):

| Metric | System A | System B |
|--------|:---:|:---:|
| Answer correctness (contains gold) | 100% | 100% |
| Groundedness | 100% | 0% |
| Citation precision | 100% | 0% |
| Hallucination rate | 0% | 100% |

The two systems are **indistinguishable on answer correctness** and **opposite on
trustworthiness**. An accuracy-only evaluation would have shipped System B. The quality
harness is what separates them — which is exactly what a Knowledge Quality team is for.

This is a direct extension of the evaluation-frame thesis from my prior work: when a
metric collapses (or two systems that should differ score identically), the failure is
usually the *frame*, not the model. Here the frame is "accuracy = quality", and it is
wrong in a way only the grounding metrics expose.

---

## Thresholds and their honesty

Two thresholds drive the judgements, both in `config/default.yaml`:

- `generator.abstain_threshold` (0.30): evidence-coverage below which the extractive
  generator refuses.
- `eval.faithfulness_threshold` (0.50): entailment probability above which a sentence
  counts as grounded.

These are knobs, and a real deployment would tune them against a labelled dev set and
report a **risk–coverage curve** (quality as a function of how often the system answers).
The harness already produces the per-item data needed to plot one; sweeping the threshold
is the natural next step and is noted as such in [RESULTS.md](RESULTS.md).

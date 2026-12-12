# One-call memory and the December chapter tests

A separate reader normally extracts terms from each chapter before the writer
translates it. The one-call writer translates the chapter and reports newly
used terms in the same response. Those reports can inform later chapters. The
change lowered the **estimated per-chapter generation run rate by 54.7%**
while the observed exact-string inconsistency was 16.45% with two calls and
16.29% with one.

Recompute the numbers with Python 3.11 or later. The verifier needs only the
standard library and the included counts.

```sh
python -I experiments/memory_study_2026_12/efficiency/verify.py
```

## Names-only memory across two blocks

Both comparisons used DeepSeek Flash without a supplied translator glossary.
The two-call variant read 20 earlier chapters before each scored block and
supplied only relevant names to the writer. These are the prespecified strict
secondary measurements. The original primary measurement merged longer
phrases and was later withdrawn.

| Chapter sample | Paired terms | Independent translation | Two-call names-only memory | Relative reduction (95% interval) |
| --- | ---: | ---: | ---: | ---: |
| 58 of 60 chapters from three novels | 234 | 23.54% | 10.40% | 55.82% (45.99–65.16%) |
| 40 chapters from two of the same novels | 160 | 29.24% | 16.45% | 43.74% (34.14–52.78%) |

The first study excluded two chapters that failed to produce output in one of
the tested setups. The second used new scored blocks and reused earlier material
for the lead-in. All 40 scored chapters were delivered in both memory variants.
The rates above restrict each comparison to terms with at least two valid
readings in each arm. For the first study, the archived 10.52% memory rate
included two extra terms eligible only in that arm.

## What the one-call change bought

| Metric in the second study | Two calls | One call |
| --- | ---: | ---: |
| Normal model calls per scored chapter | 2 | 1 |
| Estimated generation run rate per chapter | $0.004797 | $0.002175 |
| Estimated total generation including lead-in | $0.299627 | $0.173970 |
| Inconsistency among 160 paired terms | 16.45% | 16.29% |
| Tracked appearances receiving a memory line | 709/787 (90.1%) | 631/787 (80.2%) |
| Preferences from one blinded model judge | 22/40 | 18/40 |

A retrospective comparison of the two outer columns of the saved study
found **29.24% → 16.29%** inconsistency (44.27% lower) across 160 paired
terms when moving from the plain chapter-alone writer to one-call memory.
The original baseline saw only the chapter. The [current CLI](../../../docs/MEMORY_RUN.md)
asks for the same report in both modes, so it compares a different pair of
prompts. The prespecified one-call comparison below uses the two-call reader
as its baseline.

The paired consistency difference was **−0.16 percentage points**
(95% interval −2.40 to +1.95). The observed scores were close on this metric.
Memory line delivery declined, and the preference tally is one model's
judgment. This comparison does not establish equivalent overall translation
quality. It tested the basic writer-reported setup. Aligned checking and
prior-use examples are later options.

### Cost basis

Each estimate multiplies the archived input and output token counts by the
study's same off-peak rates, $0.15 and $0.60 per million tokens respectively.
This uses the no-cache list price from the study and includes retries.
Evaluation calls are excluded.

The two-call run rate adds mean extraction cost across 80 chapters (including
lead-in) to mean translation cost across 40 scored chapters. The one-call run
rate averages the combined work across 80 chapters. For a full-job comparison
including all lead-in work, sum the generation receipts per setup. On that
basis the estimated total was **41.9% lower**. The experiment had 124 model
attempts in the two-call condition, including four additional extraction
attempts, and 80 in the one-call condition. The two-call path only extracted
memory during lead-in. The one-call path translated those chapters too.

### What the counts contain

Each array groups anonymous terms by novel. Term rows contain valid readings
and modal-reading counts for each setup in order. The first study stores
independent translation followed by two-call memory. The second adds one-call
memory. A term's inconsistency is the fraction of valid readings that differ
from its most common normalized English rendering. The calculation weights
terms equally within each novel and gives novels equal weight. Intervals
resample paired terms within each fixed novel 4,000 times. They describe these
chapters and their model-extracted readings. The counts omit all text,
identifying labels and paths. The metric includes harmless wording variants.

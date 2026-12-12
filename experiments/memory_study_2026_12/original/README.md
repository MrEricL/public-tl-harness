# Recompute the two November results

Run from the repository root with Python 3.11 or later.

```sh
python experiments/memory_study_2026_12/original/verify.py
```

The verifier needs only the standard library and the integer counts in
`november.json`. The data includes three anonymous novel groups per test.
Each row contains four counts in order. They are valid English renderings and
the most frequent rendering's count for chapter-only translation, followed by
the same two counts for translation with story memory. Eligibility, delivery
and extraction coverage are accounted for separately.

| November test | Chapter alone | Story memory | Relative reduction | Paired terms |
|---|---:|---:|---:|---:|
| Stage 1 | 22.17% | 9.03% | 59.27% | 120 |
| Stage 2 | 24.66% | 11.36% | 53.94% | 119 |

Both tests assigned 60 chapters from the same three Chinese novels, using
different chapter blocks. There was no glossary supplied to either setup.
The model was DeepSeek Flash. The scorer uses the original normalized
exact-string rule. For each term with at least two valid readings, the rate
is the fraction that differs from the most frequent reading. The scorer
averages terms within each novel and gives novels equal weight. Stage 1
reported the levels on terms eligible in both setups. Stage 2 reported
each setup's own level and a separate paired difference on terms eligible
in both setups. Pairing uses term units. The two setups can have different
numbers of valid chapter readings for a term.

Stage 1 delivered all 60 chapters in both setups. Each had 661 valid readings
and one omitted reading out of 662 source opportunities. Stage 2 delivered
59 chapter-only translations and all 60 memory translations. Chapter-only
had 608 valid, one omitted and 11 unavailable readings out of 620 source
opportunities. Memory had 619 valid and one omitted reading. The 11
unavailable readings belonged to the failed chapter. Omitted and unavailable
readings are excluded from rates. One Stage 2 term is eligible only in the
memory setup.

The verifier resamples paired terms within each fixed novel 4,000 times.
Stage 1 reproduces the original 95% relative reduction interval of 47.77%
to 70.54% and paired difference interval of −16.85 to −9.69 percentage
points. Stage 2's deterministic replay yields a paired difference interval
of −17.59 to −8.83 percentage points. The published interval was −17.64 to
−8.86. The original Stage 2 scorer iterated over a Python set of term keys.
The export uses a stable order, which changes finite bootstrap draws even
with the same seed.

The counts came from the original cached extractor responses. The verifier
reproduces the arithmetic. Whether a reading matches its original source
mention and whether the wording is appropriate require additional
evaluation. Exact string differences can include acceptable spelling,
plural or wording variants, and repeated wording can be incorrect.
The intervals describe these assigned chapters and three novels under the
original procedure. They do not establish general translation quality or
a performance guarantee for new books or models.

## December replay of next appearances

Each novel also has a `returns` record. It counts how often a term kept its previous English in both setups, only with memory, only when translated alone, or in neither. A pair is unavailable if any reading at either appearance is missing. The `near` group covers chapter distances 1–3. The `distant` group starts at distance 4, as in chapters 1 and 5. Counts reset between blocks. With 120 first appearances per block, 662 and 620 source observations yield 542 and 500 possible returns respectively.

The verifier totals these categories and checks the denominator. It cannot recover chapter order from the anonymous counts. This exploratory analysis weights each return equally. The two original estimates above instead weight each eligible term equally within a novel.

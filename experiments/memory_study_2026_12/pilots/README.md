# Memory and whole-history pilots

I ran the same development passages with different context strategies.
A supplied name list lowered exact-string inconsistency for all four
writers shown below. Whole-history prompts used 16.2× as many input
tokens as a writer-generated list. Cache reuse narrowed the estimated
cost gap on these runs.

```sh
python -I experiments/memory_study_2026_12/pilots/verify.py
```

The replay uses Python 3.11+ and [anonymous counts](counts.json). It works
offline without installing the package. The outputs came from live model
runs. The replay recomputes scores and cost estimates using saved counts.

## Terminology on matched readings

The scored sample was 15 development chapters, five consecutive chapters
from each of three novels. A separate reading step supplied names for the
list comparison and could include names introduced in the current chapter.
The writer-generated list could draw on decisions from earlier chapters.
DeepSeek Flash and Claude Haiku 5.5 separately extracted one rendering of
each tracked expression per chapter. The inventory includes character
names, places, techniques and ordinary terms.

| Writer and comparison | DeepSeek reader | Haiku reader |
| --- | ---: | ---: |
| GPT-6 Astra, chapter alone → supplied list | 19.36% → 10.03% | 21.13% → 10.43% |
| Opus 5.5, chapter alone → supplied list | 24.56% → 11.94% | 25.95% → 13.00% |
| Sonnet 5.5, chapter alone → supplied list | 23.15% → 10.14% | 23.35% → 11.09% |
| Fable 5.2, chapter alone → supplied list | 18.38% → 9.51% | 19.45% → 10.43% |
| Opus 5.5, supplied list → continuous file agent | 12.50% → 9.86% | 13.15% → 11.75% |
| DeepSeek Flash, supplied list → full history | 9.35% → 9.39% | 12.25% → 11.96% |
| DeepSeek Flash, writer-generated list → full history | 10.60% → 9.67% | 13.33% → 12.10% |

Each row uses the readings that the same reader could extract in both
setups. For each term with at least two common readings, the inconsistency
rate is the fraction whose normalized string differs from its most frequent
rendering. The verifier averages over terms within each novel, then gives
novels equal weight. The input supplies only the common reading count and
each setup's modal count for each anonymous term. Each comparison can
include different valid readings. Treat the rows as paired development
results. They do not establish quality equivalence, a model ranking, or
performance on new books.

The continuous Opus file agent wrote a glossary in each of three 25-chapter
sessions. The sessions retained their conversation history and never read
the glossary back. A separate experiment on one reused novel started a new
session per chapter and carried forward only the notes file. In that setup
the agent read the file and unbounded notes grew from 3,163 to 57,676
characters over 25 chapters.

## Full-history input and cost

The cost comparison includes all 75 chapters generated per DeepSeek setup.
The full-history runs used every earlier source chapter and their own
earlier translations. Scored requests had 20–24 preceding chapters in view.
Neither setup's writing cost includes the scoring calls.

| Usage | Writer-generated list | Full history |
| --- | ---: | ---: |
| Input tokens | 202,792 | 3,293,908 |
| Input served from cache | 8.8% | 87.7% |
| Output tokens | 158,423 | 148,640 |
| Estimated charge with observed cache reuse | $0.123 | $0.159 |
| Repriced without cache discounts | $0.125 | $0.583 |

The runs took place at different times in off-peak periods. The verifier
applies the study's rates of $0.15 per million uncached input tokens, $0.003
for cached input and $0.60 for output. The full-history row includes one
retry. How much cached work survives when a long book loses its oldest
chapters remains open. The timing and token totals describe these runs.

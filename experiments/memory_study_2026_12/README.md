# Explore the translation experiments

From the root of a checkout, use Python 3.11 or newer. No API key, dependency installation or network connection is needed for the first two commands.

```sh
python -m experiments.memory_study_2026_12.report
python -m experiments.memory_study_2026_12.report --json
```

The first command creates `runs/translation-results.html` or a numbered copy if that file already exists. Open the printed file URL in a browser. Choose a term by its English name to compare both uses side by side. Turn on “No memory” and “Revised instruction” to see the other two prompts, or filter for the eight remaining failures. Case 3 is a bookstore. Case 1 is a photo studio that shows how the new prompt can still fail. For a different destination, pass `--html runs/another-report.html`. The command refuses to replace an existing file.

The second command prints a machine-readable summary. All rates in the JSON are fractions unless the key indicates a different unit. The generated HTML includes only aggregate study results and the 40 authored test pairs with their 320 translations. It never reads your translation folders.

## Check a result from the command line

| Question | Offline command | Evidence |
|---|---|---|
| How often did terms change? | `python -I experiments/memory_study_2026_12/original/verify.py` | [Two held-out chapter blocks and a subsequent retention analysis](original/README.md) |
| How much did combining calls save? | `python -I experiments/memory_study_2026_12/efficiency/verify.py` | [Anonymous term counts, token totals, prices and delivery](efficiency/README.md) |
| Did the writer use a name for an ordinary word? | `python -I experiments/memory_study_2026_12/senses/verify.py --case 3` | [All test translations and a deterministic scorer](senses/README.md) |
| What about a stronger model or sending earlier chapters? | `python -I experiments/memory_study_2026_12/pilots/verify.py` | [Paired development readings from two readers](pilots/README.md) |

The first two bundles permit independent arithmetic checks. They cannot validate private source alignments or evaluate literary quality. The [reported figures](reported.json) for prompt size and repair trials come from the [study summary](../../docs/RESULTS.md). The report labels these separately because the repository omits their individual trial records.

## Trace an execution

After `python -m pip install -e .`, run the examples below from the same directory. Each uses scripted responses and exercises real package code offline.

| Command | What to watch |
|---|---|
| `python -m experiments.memory_study_2026_12.demo` | [One saved name and a rejected report](demo/README.md) |
| `python -m experiments.memory_study_2026_12.recovery` | [Checkpoint continuation, retry, exhausted budget and cache misses](recovery/README.md) |
| `python -m experiments.memory_study_2026_12.correction` | [A forward correction that also changes a later name](correction/README.md) |

For actual translation use the [writer CLI](../../docs/MEMORY_RUN.md). It requires explicit permission for live calls and a spending limit.

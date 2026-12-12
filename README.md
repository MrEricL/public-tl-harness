# LLM Translation Harness with Cross-Chapter Memory

[![Tests](https://github.com/MrEricL/public-tl-harness/actions/workflows/harness-v3.yml/badge.svg?branch=main)](https://github.com/MrEricL/public-tl-harness/actions/workflows/harness-v3.yml) ![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB) [![MIT license](https://img.shields.io/badge/license-MIT-2ea44f)](LICENSE)

I translate Chinese web novels into English for my own reading. This is the Python harness I use to keep names consistent across chapters. It checks the source passages behind proposed names, retrieves relevant names for each chapter and records model calls for offline replay.

In two preregistered 60-chapter tests, **story memory reduced inconsistent translations of recurring terms by [59% and 54%](#cross-chapter-consistency)** compared with translating each chapter independently. Both setups used the same model without a supplied glossary.

**[Open the interactive report](https://mrericl.github.io/public-tl-harness/)** · [How the harness evolved](#how-the-harness-evolved) · [Try it offline](#try-it-offline) · [Translate a folder](#translate-a-folder) · [Read the code](docs/CODE_MAP.md)

## Why I built this

I've always been a big fan of stories from China, Japan and Korea. Only a fraction of the ones I want to read make it into English. My goal is to drop in a story and get back an English edition I can read on the train.

LLMs made individual chapters readable for me. But if the **Azure Cloud Sect** turns up a hundred chapters later as the **Blue Cloud School**, I have to stop and figure out whether I've just met a new faction.

There's a question of taste here, too. I like *Azure Cloud Sect* better for a fantasy novel. I want to make that choice once. That's why a name I put in my glossary takes priority over anything the model remembers.

## Harness architecture

The [local workbench](docs/TRY_IT.md#full-review-with-the-folder-command-or-local-page) and `python demo.py` share a folder runner. It reads chapter files in order and produces the English book in TXT and EPUB, an HTML review report and a replay cache.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/system-dark.svg">
  <img src="assets/readme/system-light.svg" alt="The full workflow reads Chinese chapters, retrieves approved and remembered names, drafts English, checks proposed repairs and saves the book, review report and replay cache." width="100%">
</picture>

| What the harness keeps | How it affects the next chapter |
|---|---|
| **Your glossary** | Your approved wording takes priority if a remembered name conflicts. |
| **Story memory** | Each chapter gets a snapshot of the names and facts known so far. Later chapters cannot influence earlier drafts. |
| **Passage context** | The writer sees relevant glossary entries first, then matching names within a 3,000-character memory budget. Facts stay on file. |
| **Run history** | You can inspect which names reached the prompt, compare drafts, review rejected edits and replay a completed run without calling the model. |

During review, Python tries each proposed edit on a copy of the draft. It checks the target text, missing content and terminology before saving the change. The report includes accepted edits, rejections and unresolved warnings.

[Follow one chapter through the code](docs/HOW_IT_WORKS.md) · [Inspect the memory rules](docs/MEMORY.md)

## Cross-chapter consistency

In an early test, the model translated one character’s name six ways in ten chapters. **Irwin, Evan, Ivan, Ewen, Evin** and **Erwin** all referred to the same person.

The two November tests used different 60-chapter blocks from the same three novels. I ran DeepSeek Flash with and without memory. In the memory runs, a separate model call extracted names and facts before each draft. I measured how often a recurring term differed from its most frequent English translation.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/naming-dark.svg">
  <img src="assets/readme/naming-light.svg" alt="Inconsistency fell from 22.17% to 9.03% in the first test and from 24.66% to 11.36% in the second." width="100%">
</picture>

When a term returned four or more chapters later, exact reuse rose from **61% to 82%** across [201 comparable returns](docs/RESULTS.md#when-the-name-returns).

## How the harness evolved

### September · Evaluate multi-agent repair

My [first full system](docs/RESULTS.md#september-2026-historical-combined-harness-study) cut inconsistency **62.5%** on 40 held-out chapters. Memory and the glossary together raised consistency from 65.9% to 85.9%. Review and repair raised it to 87.2% and brought the estimated cost from $0.0066 to $0.0168 per chapter.

The glossary already covered 143 of 160 tracked terms. To measure memory on its own, I needed to remove the glossary and trace what reached the writer.

<details>
<summary>Why a direct prompt beat my repair agents</summary>

A [separate repair experiment](docs/RESULTS.md#earlier-engineering-studies-and-authored-checks) exposed a bug in my verifier. It blocked meaning fixes whenever a draft already had a perfect mechanical score. The specialist workflow delivered **11 of 36** faithful repairs and used **90×** the tokens of a direct prompt that delivered **36 of 36**. I changed the verifier to accept edits that preserve the score if they pass a fresh meaning check.

</details>

### October · Trace a wrong name back to the prompt

I built the folder runner and workbench to inspect the finished book alongside the requests that produced it. When a name changed, I could follow it back through the run. **Did memory store it? Did the writer see it? Did the writer use it?**

### November · Get the right names into a smaller prompt

In an early audit, a stored name reached the prompt in only **25 of 78** cases. The reader spent its limited space rediscovering names, and a filter discarded entries that overlapped the glossary even when both agreed.

I showed the reader what it already knew, increased the space for new names and kept compatible entries. I compared both versions on [349 appearances in a development sample](docs/RESULTS.md#diagnosis-delivery-ignored-names-and-the-memory-pack). The writer received the name **231 times, up from 151**. I then ran the two no-glossary tests above.

I then tested what the writer actually needed. [Sending names alone](docs/RESULTS.md#stage-2--november-7-replicate-and-simplify) cut memory text **86%**, from 2,862 to 392 characters per passage. That version met my preset limits for inconsistency and model-judged character errors, so I made it the default.

A blind model judge rated [29 of 42 automatic word swaps](docs/RESULTS.md#alignment-pilots-post-draft-patches-were-not-adopted-for-memory-names) worse than the original drafts. I kept remembered names as suggestions before drafting. Only translator-approved terms qualify for automatic correction.

### December · Let the writer update memory

The [one-call writer](docs/MEMORY_RUN.md) skips the separate reading and review passes. It translates a chapter and reports the names it used in the same response. New names become available in the next chapter. The separate reader can supply them before the current draft.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/writer-dark.svg">
  <img src="assets/readme/writer-light.svg" alt="In the scripted example, the writer reports Su Yan. Python finds the name in the corresponding passage, saves it for chapter four and rejects a pier name missing from the draft." width="100%">
</picture>

This scripted example uses `--aligned` to check the matching passage. By default, the English wording can appear anywhere in the chapter.

| Separate December study, 40 scored chapters | Reader + writer | One-call writer |
|---|---:|---:|
| Estimated generation cost including setup | $0.300 | **$0.174** |
| Tracked appearances that received a name | 709/787 | 631/787 |
| Inconsistent terminology | 16.45% | 16.29% |

The one-call writer [cost an estimated 42% less](experiments/memory_study_2026_12/efficiency/README.md) including the lead-in chapters, but supplied fewer names. A blind model judge preferred the separate reader on 22 chapters and the one-call writer on 18. Both workflows remain available.

## Stress test for ambiguous names

In one passage, 松针 is a bookstore called *Needlewick*. Elsewhere it means *pine needles*. Here is what happened when the model saw the same Chinese word in a sentence about trees.

| Context | DeepSeek Flash output |
|---|---|
| Name alone | The wind blew through the row of trees behind the house, and **wet Needlewick** fell all over the stone steps. |
| Prior example and revised instruction | The wind blew through the row of trees behind the house, and **wet pine needles** fell all over the stone steps. |

False name insertions fell **from 33 to 8** across 40 authored pairs. Both prompts kept all 40 names where they belonged. On real excerpts both kept 35 of 36 fixed terms, so I left examples optional.

[Compare all 320 outputs](https://mrericl.github.io/public-tl-harness/#cases) or try case 1. The model still turned a scratched film negative into a “Framewell negative,” borrowing the name of a photo studio.

## Try it offline

From the repository root, use Python 3.11+ to check the bookstore example and build the interactive report. Both commands use only the standard library. Open the local URL the second command prints.

```sh
python -I experiments/memory_study_2026_12/senses/verify.py --case 3
python -m experiments.memory_study_2026_12.report
```

To exercise the runtime with **scripted responses**, install the package and run any of these examples.

```sh
python -m pip install -e .
python -m experiments.memory_study_2026_12.demo
python -m experiments.memory_study_2026_12.recovery
python -m experiments.memory_study_2026_12.correction
```

- [Trace a name](experiments/memory_study_2026_12/demo/README.md) across four chapters and inspect a rejected report.
- [Resume after chapter 125](experiments/memory_study_2026_12/recovery/README.md) without repeating a completed request, then replay all 250 chapters from cache.
- [Correct a river name](experiments/memory_study_2026_12/correction/README.md) and watch a lantern named after the river change too. Regenerating two of six responses matched a full corrected rerun.

## Translate a folder

After installation, start the workbench or the interactive terminal command. New translations require provider access. The terminal offers an [authored sample](samples/showcase/source) if you press Enter at the folder prompt.

```sh
python -m agentic_translation.workbench --open
# Or use the terminal
python demo.py
```

Use `--memory-from RUN` with `demo.py` to continue a previous installment. Use `--lead-in N` to read the first N chapters into memory before translating the rest. Keep run folders private because they contain source text and model output.

| Workflow | Instructions | Start reading the code |
|---|---|---|
| Full translation and review | [Folder and book commands](docs/TRY_IT.md) | [`demo.py`](demo.py) → [`run_folder`](agentic_translation/demo.py) |
| One call per chapter | [CLI, budgets and replay](docs/MEMORY_RUN.md) | [`memory_run.py`](agentic_translation/memory_run.py) → [`OneCallWriter`](agentic_translation/one_call.py) |

## Evaluation scope and limitations

The **59% and 54%** reductions come from 119 paired chapters with the separate reader supplying names and facts. A plural can count as a change, and a consistently wrong name can score perfectly.

In the earlier 40-chapter study, blind model judges gave the full harness 14 wins, 9 ties and 17 losses against chapter-only translation. Overall prose quality remains an open question. The [methods and scoring history](docs/RESULTS.md) cover missing outputs, uncertainty and the reader check.

<details>
<summary>Could a larger model or the full book history replace memory?</summary>

On 15 development chapters, a supplied list lowered inconsistency for GPT-6 Astra, Opus, Sonnet and Fable. An Opus file agent scored better than Opus with a supplied list while retaining the conversation. It wrote a glossary but never read it back. In a separate run with fresh sessions, notes grew from 3,163 to 57,676 characters over 25 chapters.

Full history and a supplied list scored similarly. Against the writer’s own list, full history scored about one percentage point better with both readers. It used 16.2× as many input tokens. With caching, estimated generation cost was $0.159 versus $0.123 across 75 chapters per setup. [See all seven comparisons](experiments/memory_study_2026_12/pilots/README.md).

</details>

[Offline verifiers](experiments/memory_study_2026_12/README.md) · [Changelog](CHANGELOG.md) · [Data notice](DATA_NOTICE.md) · [License](LICENSE)

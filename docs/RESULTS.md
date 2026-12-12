# Results and methods

Two 60-chapter tests with DeepSeek Flash measured exact-string inconsistency without a translator glossary. The original result was 22.17% → 9.03% in Stage 1 and 24.66% → 11.36% in Stage 2. Story memory completed 120 chapters. Chapter-only translation completed 119, leaving 119 matched pairs across three novels. The [November counts](../experiments/memory_study_2026_12/original/README.md) reproduce the two relative reductions. The [September bundle](../experiments/heldout_evidence/README.md) covers a different experiment with a glossary.

```sh
python experiments/memory_study_2026_12/original/verify.py
python experiments/heldout_evidence/verify.py
```

Both scripts check arithmetic on saved counts. The counts cannot verify what the private texts said, the extraction model’s judgments or the literary quality of the result. [Open the offline results report](../experiments/memory_study_2026_12/README.md) to inspect the authored examples.

## Reducing the cost of memory

The November studies changed what went into the prompt. The December tests also changed **who wrote the memory**. In the earlier setup a separate model call read the chapter before translation. In the alternative the writer reported names alongside the draft. The next chapter was the first that could use those choices.

| December comparison | Separate reader | Writer reports |
|---|---:|---:|
| Estimated generation rate per chapter | $0.004797 | $0.002175 |
| Estimated generation total with lead-in | $0.299627 | $0.173970 |
| Exact-string inconsistency, 160 paired terms | 16.45% | 16.29% |
| Supplied a name line when a tracked term appeared | 709/787 | 631/787 |
| Chapters preferred by one blind model judge | 22/40 | 18/40 |

The 54.7% rate reduction uses mean reading cost plus mean writing cost versus the mean combined call. The combined writer also had to translate the 40 lead-in chapters to learn their names. Including all that work, the estimated saving was **41.9%**. Both calculations use the same study list prices without cache discounts and exclude scoring. The paired difference was −0.16 points [−2.40, +1.95]. Fewer tracked mentions received context, and the two close scores cannot establish equivalent prose quality.

In two later chapter blocks with names-only input and 20 chapters of lead-in, the separate reader reduced inconsistency by **55.82%** (58 of 60 chapters retained) and **43.74%** (40 of 40) against translating independently. These were prespecified secondary strict scores. The primary rule merged phrases and subsequently failed the reader check. See [the token counts, anonymous term counts and verifier](../experiments/memory_study_2026_12/efficiency/README.md).

## Whole history and frontier writers

[The development comparisons](../experiments/memory_study_2026_12/pilots/README.md) cover GPT-6 Astra, Opus, Sonnet, Fable, an Opus file agent and DeepSeek Flash. Both readers measured less inconsistency when each of the four frontier writers had a supplied list. The Opus agent created glossary files in three continuous sessions and never read them back. The conversations still contained all preceding chapters.

For DeepSeek, one reader measured 9.35% inconsistency with a supplied list versus 9.39% with full history on matched readings. A different comparison priced full history against **writer-generated** memory. Sending history used 3.29 million input tokens versus 203 thousand. At observed cache rates the two generation estimates were $0.159 and $0.123, versus $0.583 and $0.125 without cache discounts. The price totals cover 75 generated chapters per setup. Only 15 development chapters were scored. None of these pilots establishes book-length equivalence.

## Testing ambiguous terms

The [40-pair stress test](../experiments/memory_study_2026_12/senses/README.md) isolates a retrieval error. A memorized spelling sometimes appears in a sentence about something else. A plain term line passed both uses on 7/40 pairs. A revised instruction with an earlier source example passed 32/40. Both preserved the supplied name in all 40 named uses. The bundle includes every candidate translation, so readers can inspect mistakes directly.

**Natural passages.** I sampled 24 recurring glossary expressions per novel from three familiar books. For each, the writer translated a later excerpt under each condition, using the glossary wording as the reference. Two GPT readers independently saw only the earlier and current Chinese. They agreed that 36 of 72 expressions were fixed names or labels in both contexts. Both guided setups matched the reference in the same 35/36 cases, versus 22/36 without help. Two separate masked GPT reviews of the 72 pairs preferred the example-based version 5 to 3 and 4 to 3, with 64 and 65 ties respectively. The remaining 36 expressions include 28 variable uses, four different uses and four disagreements. These are model judgments on short excerpts.

**Complete chapters.** On 18 chapters in three chronological blocks, the writer repeated many stored names in its report when earlier examples replaced plain terminology lines. Explicitly listing already saved keys reduced those duplicate reports from 104 to six on the same material. I then tested on 12 subsequent chapters, four per book. Four had appeared in an earlier study. This was a diagnostic on separate blocks within this comparison. Each setup shared the first translation per book and generated its own subsequent chapters with its own memory. Both completed all 12 chapters. The nine later requests per setup used 30,773 input tokens with plain lines and 38,423 with examples. They produced 13 and eight duplicate reports respectively.

Of 97 returning terms for which both memories had stored the same English, the corresponding passage contained that English 93 times with plain lines and 92 with examples. Nine returns had different stored targets and 12 versus six were known only on one side. The one discordant match illustrates a limitation. Both translations used “senior sister” for the intended phrase. The baseline received credit for “Master” elsewhere in the same passage because the source key was embedded in a longer expression. I retained the original score. These checks do not support a general improvement in prose quality or whole-book consistency.

## When the name returns

Suppose a term appears in chapter 1, disappears for three chapters, then returns in chapter 5. Does the English in chapter 5 match chapter 1? I checked the original cached readings within each of the six novel blocks. Each appearance is compared only with the immediately preceding source-bearing chapter for that term. The measure uses original normalized strings, with no additional exceptions for plurals or longer phrases.

| Chapter distance | Comparable returns | Kept wording, chapter alone | Kept wording, memory | Gained / lost | Unpaired |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 1,017 | 644 (63.3%) | 850 (83.6%) | 243 / 37 | 25 |
| Four or more, Stage 1 | 99 | 57 | 80 | 25 / 2 | 0 |
| Four or more, Stage 2 | 102 | 65 | 84 | 23 / 4 | 5 |
| Four or more, pooled | 201 | 122 (60.7%) | 164 (81.6%) | 48 / 6 | 5 |

This is an exploratory December replay of existing output. Each return gets one vote, so frequently mentioned terms have more weight. The four-or-more rows are a subset of all returns. If any of the four readings is unavailable the comparison is unpaired. A missing appearance never joins its neighbors into an artificial longer gap. The same name can contribute several correlated returns. The test cannot tell whether a reader wanted an edit or whether the original choice was correct.

## December reader check

**The broader 68% estimate is withdrawn.** It came from a November 10 reanalysis of the same translations on a different term sample. The rule merged a longer English phrase whenever it contained the usual name. A new modifier can distinguish two ranks, objects or titles even when a reader recognizes the shared words.

One English reader answered 35 of 38 comparisons. The rule required decisions on all 24 proposed merges and allowed at most two disagreements. The reader accepted 12 of 12 spelling, spacing or plural pairs. Of 12 longer phrases, the reader accepted two, rejected eight and left two unanswered. Finishing the unanswered items could not change that decision. The reader discussed some examples with an assistant during the check, so this is a diagnostic and cannot establish independent human agreement.

The review page had separate defects. Three of 76 displayed phrases matched inside another word and five were outside the aligned source segment. These counts can overlap. All 24 displays for the longer-phrase group had whole-word matches in the aligned segments. Even those matches cannot prove the extractor selected the right concept.

## Glossary replay

In a retrospective check on the stored Stage 1 translations, I located the first passage containing each source term in each chapter. I checked for the glossary phrase as a case-insensitive whole phrase in the corresponding English passage. The denominator includes all 662 opportunities across 120 recurring terms in 60 chapters, including cases where the assigned line never reached the prompt.

| Context | Term in withheld half | Term in available half |
| --- | ---: | ---: |
| Glossary only | 441/662 (66.6%) | 617/662 (93.2%) |
| Glossary and story memory | 452/662 (68.3%) | 620/662 (93.7%) |

With memory, 168 absent phrases became present and none went the other way. The two glossary halves also changed other entries. The comparison cannot isolate the effect of one line. The requested line actually reached 636 of 662 passages in the available condition. A phrase can be present by coincidence, and a good plural can fail the test. These counts measure wording reuse. They do not measure translation accuracy or show a 25-point gain from memory.

## How to read the measures

A rendering is one chapter's English for a recurring source name or term.
Inconsistency is disagreement with that name's most common rendering in the
same setup. A consistently wrong or unwanted name can score well. Extraction
records one rendering per term per chapter, rather than checking every mention.

In November, each term's inconsistency rate is averaged within its novel,
then the three novels receive equal weight. Paired differences use names with
valid renderings in both setups. Missing or invalid extractions are excluded;
no output is counted as a successful rendering. Intervals are paired bootstrap
intervals over names within the fixed novels, not evidence of broad
population-level generalization from three independent works. September's
headline instead weights valid term–chapter observations.

## Stage 1 — November 2: isolate memory's contribution

**Design:** 60 unseen chapters, 20 consecutive chapters from each of three
novels, following five source-only lead-in chapters. The 120 frozen term units
are glossary families. Each family is hidden in one of two complementary
splits and supplied in the other. Supplied glossary names become available
only after their source introduction. The writer is DeepSeek Flash at
temperature 0, with one generation per assigned setup.

| Comparison | Inconsistency without memory | With memory | Relative reduction, 95% interval | Paired change, 95% interval |
| --- | ---: | ---: | ---: | ---: |
| No supplied glossary | 22.2% | 9.0% | 59% [48%, 71%] | −13.1 points [−16.9, −9.7] |
| Half glossary hidden, scored on hidden names | 22.7% | 8.9% | 61% [47%, 73%] | −13.8 points [−18.1, −9.5] |

Both primary comparisons use all 120 term units. Their better/same/worse
counts are 44/74/2 without a glossary and 44/71/5 on hidden glossary names.
The adjusted 97.5% intervals are respectively [−17.4, −9.2] and
[−18.7, −9.0] points; both confirmatory results survive the planned
multiple-comparison adjustment.

**Recent English history:** providing the previous five chapters' English
produced 14.2% inconsistency, against 9.2% for memory on the same 116 paired
units. Memory was better by 5.0 points [2.4, 7.8], outside the registered
±3-point equivalence margin. The history arm's format failure ended one
novel's chain in one split. A dated amendment completed the glossary-only
and glossary-plus-memory split without rerunning successful history outputs.
Its missing history coverage remains visible in the smaller denominator.

**Other checks:** repeating the no-memory setup moved its score by 1.3 points,
compared with an approximately 13-point memory effect. Supplied glossary
names matched exactly 89.8% of the time with memory and 88.5% without.
These exact matches measure compliance with supplied choices, not correctness.

**Resources:** the memory comparison cost about $0.0085 per chapter versus
$0.0017 without memory. Recent English history cost about $0.0068 per chapter.
The whole study cost $2.08 across 1,310 calls, including scoring work. Prices
and timings describe those runs and settings; they are not current promises.

**Limits:** one writer, three fixed novels, an LLM rendering extractor whose
human validation is pending, and an unrun meaning-error guardrail. Stage 1
used names and facts in its memory pack. Its hidden-glossary result has not
been replicated with the current names-only default and supplied glossary.

## Diagnosis: delivery, ignored names, and the memory pack

A retrospective analysis found that memory's name reached the prompt in only
25 of 78 checked occurrences in the earlier study. The runtime changed to
provide known names during extraction, increase term slots, and preserve
compatible compounds when they overlap a supplied glossary entry.

A development pilot increased delivery from 151/349 to 231/349 occurrences
(43.3% to 66.2%). No-glossary consistency was 78.0% for chapter-only generation,
83.0% with old memory, and 87.5% with the revised memory. These development
results motivated Stage 1; they are not another held-out confirmation.

A later audit used saved snapshots and rendering records without new model
calls. Of 51 residual inconsistent hidden-name renderings:

| Observed cause | Count |
| --- | ---: |
| Writer received memory's name and used another | 25 |
| Memory had not learned the name | 13 |
| Memory knew a longer or shorter source variant | 7 |
| Writer followed memory, but most chapters used another name | 6 |

In 23 of the 25 ignored-line cases, memory's name was the term's majority
rendering. This is evidence about self-consistency, not semantic correctness.
A proposed extra header covered none of the relevant missing-line occurrences,
so it was dropped. An offline name-adjudication pass remains planned.

Facts occupied 81–88% of memory's prompt characters. When the budget filled,
retained facts were typically older than omitted facts. A 15-chapter
development pilot reduced memory payload from about 2,449 to 217 characters
with a names-only pack, without an observed increase in its naming or judged
character-error checks. Stage 2 tested that simplification on fresh chapters.

## Stage 2 — November 7: replicate and simplify

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/readme/pack-dark.svg">
  <img src="../assets/readme/pack-light.svg" alt="With a 20-chapter lead-in, sending only names cut context from 2,862 to 392 characters per passage. The judge counted eight character errors versus ten with facts." width="100%">
</picture>

**Design:** 60 fresh chapters from the same three novels, 20 per novel,
with no writer glossary. A fixed inventory contains 120 names. Three memory
conditions compare a five-chapter lead-in, a 20-chapter lead-in, and the
same 20-chapter memory with facts omitted from the injected pack. Facts are
still extracted and stored. Each-chapter-alone generation provides the
comparison; the names-only condition reuses the longer-lead-in condition's
memory and baseline outputs.

| Question and paired comparison | Inconsistency | Paired difference, 95% interval | Better / same / worse names | Decision |
| --- | ---: | ---: | ---: | --- |
| Replication: each chapter alone → names and facts, five-chapter lead-in | 24.7% → 11.4% | −13.2 points [−17.6, −8.9] | 54 / 56 / 9 (119 units) | Improvement rule holds; 54% fewer |
| Pack: names and facts → names only, both with 20-chapter lead-in | 11.3% → 9.8% | −1.4 points [−3.1, −0.01] | 10 / 102 / 4 (116 units) | Noninferiority rule holds |
| Lead-in: five → 20 chapters, names and facts | 11.4% → 11.3% | −0.1 points [−2.5, +2.4] | — | Improvement rule fails |

The pack rule required the upper interval bound to be below +1.5 points and
no more than three additional judged character errors. It passed: one blind
GPT-6 Luna judge found ten errors with names and facts and eight with names
only on the 59 matched chapters. Its categories cover pronouns, titles/ranks,
relationships/forms of address, and actions attributed to the wrong character.
These limited counts do not establish equivalent overall translation quality.
The registered test was noninferiority; the small observed consistency gain
is not claimed as a confirmatory superiority result.

| Corrected secondary measure | Five-chapter lead-in, names and facts | 20-chapter lead-in, names and facts | 20-chapter lead-in, names only |
| --- | ---: | ---: | ---: |
| Memory characters per passage | 2,870 | 2,862 | 392 |
| Name occurrences receiving memory's line | 87.7% | 93.2% | 93.2% |
| Judged chapters | Not judged | 60 | 59 |
| Judged character errors on matched chapters | — | 10 | 8 |
| Estimated memory-run cost per chapter | $0.0058 | $0.0072 | $0.0063 |

Names-only reduces memory's injected text by 86.3%, not total prompt size or
cost. The longer lead-in improves delivery but does not meet the registered
consistency-improvement rule, so it remains optional. Stage 2 cost $1.22 in
DeepSeek calls, including rendering extraction; the 119 judge calls used a
subscription and are outside that API total.

**Missing outputs and amendments:** one chapter-only output failed in the
short-lead-in run; one memory output failed in the names-only run. Neither
was retried for a favorable score. Replication therefore pairs 119 names and
the pack comparison 116; character-error exposure is matched at 59 chapters.
Configuration and budget setup were corrected before scored calls. Before
scoring, a recorded scorer amendment corrected an empty-comparison guard,
a bootstrap percentile index, and the cost denominator without changing the
measures or thresholds.

**Post-scoring correction:** the first delivery/pack calculation read context
for a different setup, producing impossible zero delivery. It was replaced
with the memory-only writer's actual supplied lines and associated facts.
The corrected values appear above, together with character errors restricted
to matched chapters. The registered pass/fail decisions did not use the
incorrect delivery/pack measure and were unaffected. Separate LLM extraction
passes over identical baseline text also produced slightly different counts;
that extractor noise is retained rather than silently reconciled.

**Current-runtime boundary:** names-only is now the demo and book default.
The reviewer also receives that context, although Stage 2 tested the writer.
Its effect on review quality remains untested. Stage 2 is a replication on
new chapter blocks, not on new novels or a second writer model.

## November 10 reanalysis with the withdrawn scoring rule

**Why:** the consistency measure above reads one English rendering per name
per chapter and compares exact strings. An audit of the saved renderings
found two common sources of variation, a plural, hyphen or spacing difference ("ghoul" and
"ghouls"), and the name inside a longer phrase where the Chinese is a longer
compound ("ghoul king" for 食尸鬼王 when the name is 食尸鬼).

**The broader rule** for one name in one setup, each rendering is split
into words, with possessive endings dropped. Two words are the same if one
is the other's regular plural. Renderings with the same letters are the
same however they are spaced or hyphenated. The usual name is the most
common word sequence. A rendering is the same name if it is the usual name
or contains it as whole words in order. Anything else, including a shorter
form, is a name change. Rates are averaged over names within a novel and
then over novels, as before.

**Design:** no chapter was translated again. Stages 1 and 2 had scored at
most 40 glossary names per novel out of those that recur. The test drew up
to 40 more per novel from names never scored and unrelated to a scored name:
108 on Stage 1's 60 chapters and 112 on Stage 2's. Fifty names are in both
blocks; they are scored on different chapters and counted once per block. The rule, the name lists
and the pass/fail rules were frozen before any call, after a blind review
of the plan and code. The same extractor read the saved translations (418
completed calls).

| Chapters, fresh names | Original count, chapter alone → memory | Withdrawn rule, chapter alone → memory |
| --- | --- | --- |
| Stage 1's 60 (108 names) | 26.7% → 14.2%, 47% fewer [35%, 58%] | 18.1% → 7.3%, 60% fewer [45%, 74%] |
| Stage 2's 60 (112 names) | 29.4% → 12.5%, 57% fewer [45%, 68%] | 20.7% → 5.0%, 76% fewer [62%, 89%] |
| Both together | 52% fewer [44%, 60%] | 68% fewer [58%, 78%] |

| Question under the withdrawn rule | Paired difference, 95% interval | Rule set in advance | Decision |
| --- | ---: | --- | --- |
| Does memory cut name changes on Stage 1's chapters? | −10.8 points [−14.6, −7.2] | upper end below 0 | Holds |
| And on Stage 2's chapters? | −15.7 points [−20.2, −11.5] | upper end below 0 | Holds |
| Does a 20-chapter lead-in beat 5? | −0.6 points [−3.0, +1.9] | upper end below 0 | Fails |
| Is the names-only pack still no worse? | −1.5 points [−3.2, +0.1] | upper end below +1.5 points | Holds |
| Does a separate judge model agree with the merges? | 0 of 65 plural or spacing pairs called different; 3 of 51 longer-phrase pairs | at most 10% of each kind called different, at least 90% answered | Holds |

**What the original count calls inconsistent, by kind** (renderings of fresh
names; the four columns on the right split up "Counted inconsistent"):

| Setup | Renderings | Counted inconsistent | Plural, hyphen or space | Longer phrase | Shorter form | Different name |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage 1, each chapter alone | 502 | 140 | 28 | 19 | 0 | 94 |
| Stage 1, memory | 502 | 72 | 23 | 7 | 2 | 40 |
| Stage 2, each chapter alone | 485 | 134 | 28 | 15 | 2 | 89 |
| Stage 2, memory, 5-chapter lead-in | 500 | 63 | 25 | 10 | 1 | 27 |
| Stage 2, memory, 20-chapter lead-in | 499 | 67 | 24 | 13 | 0 | 30 |
| Stage 2, memory, 20-chapter lead-in, names only | 486 | 55 | 24 | 11 | 3 | 17 |

The kinds are measured from the name's usual form, which isn't always its
most common exact string, so in the first row they add up to 141.

**The blind check:** GPT-6 Luna read 351 distinct pairs of a name's usual
rendering and another rendering. It saw the Chinese name, both renderings in
a shuffled order and the Chinese around the name, and wasn't told which
setup a rendering came from or how the withdrawn rule had classified the pair.
Its instructions stated the count's two definitions (grammar alone isn't a
change of name, and neither are extra words for a longer Chinese compound),
so the check shows how the count applies them, not whether a reader would
share them. Sixteen pairs appear twice in the table, once for each
rendering taken as the usual one, which makes 367 rows.

| The withdrawn rule treated the pair as | Pairs | Judge: same name | Judge: different name | Unsure |
| --- | ---: | ---: | ---: | ---: |
| Plural, hyphen or space (merged) | 65 | 65 | 0 | 0 |
| Longer phrase (merged) | 51 | 48 | 3 | 0 |
| Shorter form (kept as a change) | 8 | 6 | 2 | 0 |
| Different name (kept as a change) | 243 | 118 | 124 | 1 |

The model accepted most merges, but the [reader check](#december-reader-check) failed the prespecified threshold. We published the broader estimate before that check was complete and have withdrawn it. The table remains here to document the scoring change.

On the same 220 term-by-block units, the original rule gave 28.04% → 13.46% (14.58 percentage points). The broad rule gave 19.39% → 6.13% (13.26 points). Its larger relative reduction came with a smaller absolute difference. Fifty terms appeared in both blocks. Neither analysis tests new chapters. Within-chapter changes can escape both measures.

**Amendment and cost:** the first extraction run stopped itself after 37
calls on provider refusals, before any rendering was read; extraction then
sent three calls at a time, and finished after the account was topped up.
The measure, names and thresholds didn't change. The test cost $0.26 in
DeepSeek calls; the judge ran on a subscription.

## Alignment pilots: post-draft patches were not adopted for memory names

Four registered development pilots tested forcing missing names into saved
drafts, then diagnosed whether damage came from the name or the edit method.
The initial memory-name alignment raised name following from 88.5% to 91.3%
but lowered consistency from 87.6% to 84.9%. A follow-up also judged many
translator-name patches worse, so the initial inference that memory's names
were themselves wrong was withdrawn.

With the alternative names treated as equal, one blind judge rated 29/42
word-swap patches worse, eight better, and five the same. Whole-sentence
rewrites were less often judged worse (21/45), but only seven were better,
and they fixed fewer targeted names: 40/126 versus 53/126. The sentence-rewrite
proposal failed both adoption checks. Drafts were reused, the pilots were
small, and human confirmation of the judge is pending.

The alignment pass now targets the translator's supplied names rather than
automatically enforcing memory names. This narrows its scope; it does not
establish that the remaining word-swap method is harmless. The next proposed
adherence test changes the writer's input before the draft.

## September 2026: historical combined-harness study

**Design:** 40 chapters, ten from each of four novels unused in development,
after five source-only lead-in chapters. Every setup uses DeepSeek Flash at
temperature 0, thinking disabled. A 160-term recurring inventory and the
comparison were fixed before held-out generation. The context setup combines
memory with a series glossary; the full setup adds alignment and review and
repair routed by Jev, a small classifier that scores each passage's risk and
sends only risky passages to full review. There is no glossary-only
comparison.

| Measure | Each chapter alone | Memory + glossary | Full harness | Review everything |
| --- | ---: | ---: | ---: | ---: |
| Modal / valid renderings | 561 / 851 | 734 / 854 | 744 / 853 | 744 / 854 |
| Consistency | 65.9% | 85.9% | 87.2% | 87.1% |
| Attempted observations minus valid extractions | 6 | 3 | 4 | 3 |
| Terms rendered multiple ways, out of 160 | 116 | 61 | 62 | 63 |

Inconsistency falls from 290/851 to 109/853: **62.5% fewer**. All four works
improve, by 15.3–27.4 percentage points. The work-cluster bootstrap interval
for the paired per-term gain is 16.7–25.1 points; four works are too few for
strong population-level inference.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/readme/terms-dark.svg">
  <img alt="Of 160 recurring names and terms: without the harness 44 kept one English name, 44 had two and 72 had three or more; with the harness 98 kept one, 46 had two and 16 had three or more. 39 terms went from three or more names to one." src="../assets/readme/terms-light.svg" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/readme/novels-dark.svg">
  <img alt="Each chapter alone, then memory and glossary, then review and repair. novel A: 67.3%, 83.6%, 82.5%; novel B: 63.2%, 89.3%, 90.6%; novel C: 68.4%, 87.3%, 88.6%; novel D: 64.6%, 83.1%, 86.8%; all four together: 65.9%, 85.9%, 87.2%. Memory and the glossary did most of the work in every novel; review and repair added 1.3 points, within noise." src="../assets/readme/novels-light.svg" width="100%">
</picture>

Memory plus the glossary accounts for about 94% of the observation-weighted
gain. A later origin analysis places 181/183 extra consistent occurrences
among supplied-glossary terms. This is retrospective attribution; without a
glossary-only control, it does not isolate a causal glossary effect. Review
and repair adds +1.1 points per term [−0.8, +2.3]. Of 72 terms rendered at
least three ways by chapter-only generation, 39 use one rendering in the full
harness. The public bundle recomputes those transition counts.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/readme/drift-dark.svg">
  <img alt="Average number of different English translations per tracked term so far, by chapter. Without the harness it reaches 2.49 by chapter 10; the three harness setups reach 1.52–1.56. Descriptive counts from automated extraction." src="../assets/readme/drift-light.svg" width="100%">
</picture>

### Quality, glossary adherence, cost, and coverage

| Blind comparison | Wins | Ties | Losses |
| --- | ---: | ---: | ---: |
| Memory + glossary vs chapter only | 14 | 8 | 18 |
| Full harness vs chapter only | 14 | 9 | 17 |
| Full vs its unrepaired draft, GPT-6 Luna only | 16 | 16 | 8 |

Complete two-order votes from both judge families exist for 34/40 full-versus-chapter-only
 pairs and 33/40 context-versus-chapter-only pairs. Remaining
pairs use one complete family vote; all assigned chapters stay in the counts.
The judge families are Claude Sonnet 5 and GPT-6 Luna. Judges did not see the
glossary. Across repeated presentation orders, 143/220 verdicts agreed.
Overall quality superiority was not established, and the net-preference
interval is wide (−42.5% to +20.0%).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/readme/judges-dark.svg">
  <img alt="Full harness vs. each chapter alone: first-named version preferred 14, tie 9, second-named version preferred 17; Repaired vs. unrepaired draft: first-named version preferred 16, tie 16, second-named version preferred 8. Judges did not prefer the full harness over translating each chapter alone; one judge preferred repaired drafts over the same drafts without repair." src="../assets/readme/judges-light.svg" width="100%">
</picture>

For the 143 terms with glossary references, reported exact adherence was
37.0% for chapter only, 84.4% for context, and 86.0% for the full harness.
The plan specified permissive overlap; a later audit promoted the already
computed exact-match measure. Integer match numerators are absent from the
public bundle, so these percentages are documentary rather than verifier-certified
 results. Adherence measures compliance with chosen vocabulary.

Historical estimated API cost per chapter was $0.0021 for chapter only,
$0.0066 for context, $0.0168 for routed full repair, and $0.0152 for reviewing
every passage. These use dated off-peak rates and exclude judging. All setups
delivered 40 chapters, but full repair carried warnings on 31, and review-everything
 on 37. Warnings indicate unresolved checks rather than confirmed
errors. Jev spotted flawed passages well (AUROC 0.80 overall, 0.74 on web
novels, about $0.0002 a call), but its routing thresholds didn't carry over: it
routed 62% of held-out passages versus 38% in development, so it cost more than
reviewing everything. No Jev cost or general quality advantage was
established. The whole September study, development included, cost $2.41 in
API charges, with judging run on subscription tools.

## Earlier engineering studies and authored checks

- **Repair trials.** Seven configurations each attempted the same 12 authored passages three times, giving 252 trials. Direct DeepSeek delivered 36/36 faithful repairs in 16,684 tokens. The original specialists delivered 11/36 using 1,498,379 tokens including cached input. Faithful delivery required faithful text, clear mechanical checks and no unresolved hold. The specialists produced 16 faithful drafts and made 17 valid holds. They rejected meaning fixes when the mechanical score was already perfect. The revised policy admits edits without a score regression and requires a fresh fidelity review.
- **Two separate follow-ups.** The September automatic path corrected ten targeted errors but needlessly rewrote one clean control. An October live challenge passed all ten planted checks and left two clean controls unchanged. Neither reran the original seven-way comparison.
- **Harness lab:** on the same six chapter drafts and guarded tools, a
  DeepSeek loop kept no edits, Claude Code kept nine, and Codex kept 16.
  Models and judges differed. The result describes behavior, not a ranking;
  that historical CLI/MCP surface is outside the current supported runtime.
- **Five-chapter benchmark:** repair cleared 68 deterministic rule findings;
  blind preference was seven for baseline, five for harness, and eight ties.
  The retired benchmark is a historical mechanical-QA result.
- **Authored memory fixture:** glossary-only and memory term-window checks
  tied at 34/34 in development and 13/13 in confirmation. Human fact ratings
  remain pending. This demonstrates mechanics, not an incremental quality gain.
- **Naming preferences:** same-series approved examples improved agreement
  with recorded choices by ten points on 60 fresh terms; cross-novel transfer
  was +2.1 points with uncertainty including zero. A separate 120-query test
  found 67/120 matches versus 50/120 with guidance alone. Batching those
  queries reduced input tokens by 86.8%, under that comparison's registered
  agreement margin. These are preference and efficiency results, not chapter
  correctness. In the later taste experiments (November 3), when three models
  named a term blind and agreed, it was my glossary's name 88% of the time
  (101 of 115 terms). That exploratory work remains human-unvalidated.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/readme/repair-trials-dark.svg">
  <img alt="252 live repair trials, 36 per setup. The first harness delivered 11 faithful repairs using 1,498,379 tokens; a direct DeepSeek prompt delivered 36 using 16,684. Other setups: Single-agent harness 15 using 488,190, Claude Code · Sonnet 5 30 using 78,226, Codex · GPT-5.6 Luna 34 using 383,084, Codex · GPT-5.6 Terra 36 using 454,303." src="../assets/readme/repair-trials-light.svg" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/readme/highlights-dark.svg">
  <img alt="10 of 10 planted meaning errors fixed in a live run (2 of 2 clean passages left unchanged); 16 to 8 judgments favoring the repaired draft (one judge model; 16 ties in 40 chapters); 0.80 AUROC for spotting flawed passages (Jev) (0.74 on web novels; about $0.0002 a call); 86% of glossary terms used exactly (up from 37%; the baseline had no glossary); $2.41 API cost of the whole web-novel study (development included; judges on subscriptions)." src="../assets/readme/highlights-light.svg" width="100%">
</picture>

## Remaining validation

Human validation of rendering extraction, the Stage 1 meaning-error guardrail, a blind
naming self-test, and a human check of the alignment judge remain pending. Recorded calls and exact source quotations support traceability;
they do not independently establish semantic truth or literary quality.

[How it works](HOW_IT_WORKS.md) · [Memory](MEMORY.md) ·
[Try it](TRY_IT.md) · [Data notice](../DATA_NOTICE.md)

# Replaying a corrected name

An editor changes **Green River** to **Azure River** after chapter two. Chapter
three mentions the river and introduces a lantern named after it. Chapter five
mentions only the lantern. The prototype recomputes both requests and reuses
the four unchanged responses.

```sh
python -m experiments.memory_study_2026_12.correction
```

The demo starts with six authored Chinese passages and a scripted translator.
It records the requests produced by the real `OneCallWriter`, then rebuilds
`StoryMemoryTape` in chapter order with the correction. The correction enters
the tape at the end of chapter two and cites the first source mention. The
original chapter still says Green River.

| Chapter | Corrected pass | Why |
| --- | --- | --- |
| 1–2 | Reuse | Their requests precede the correction. |
| 3 | Generate | The prompt supplies Azure River. The writer reports the derived name Azure Beacon. |
| 4 | Reuse | The passage needs neither name. |
| 5 | Generate | The prompt supplies Azure Beacon. The passage only mentions the lantern. |
| 6 | Reuse | The passage needs neither name. |

The script compares each complete request with its saved counterpart,
including the prompt, output schema and token limit. A changed name report
updates the tape before the next request is constructed. For this fixture,
the corrected pass generated **2 responses and reused 4**, compared with **6
generations** in a full corrected pass. The two corrected passes matched on
every chapter's delivered translation and terminology decisions.

This is a controlled offline example. The translator and both original and
corrected decisions are authored, so the counts measure skipped scripted
generations for this fixture. A live run would depend on which requests
change, how the model follows the supplied names and whether its settings
match the saved requests. The prototype scans all six chapters, holds saved
responses in memory and uses chapter-level requests with plain name lines. It
models a forward correction at a chapter boundary.

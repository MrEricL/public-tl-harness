# Translate a folder with writer-reported memory

The writer generates English and reports new names together. Python checks each
reported source and English form against the chapter. The memory strategy saves
accepted terms and supplies the relevant ones when they recur. Use the independent
strategy to run the same writer and report format with an empty memory every time.

## Try an offline example

Install the package from the repository root and run the authored example.

```sh
python -m pip install -e .
python -m experiments.memory_study_2026_12.demo
```

The four-chapter example uses scripted translations so you can see exactly what
the runtime accepts, rejects and passes to the next chapter. This demonstrates
the mechanism. The [live evaluations](../experiments/memory_study_2026_12/original/README.md)
measure outcomes on separate runs.

## Translate your own files

Put UTF-8 `.txt` files in a directory with sortable names such as `001.txt` and
`002.txt`. The command reads direct child files in filename order and skips
symlinks. Run with `DEEPSEEK_API_KEY` in the environment. Live calls require
`--live` and an explicit USD budget. Each output directory must be new.

```sh
python -m agentic_translation.memory_run --source my-chapters \
  --out runs/writer --strategy writer --live --budget-usd 0.20

python -m agentic_translation.memory_run --source my-chapters \
  --out runs/independent --strategy independent --live --budget-usd 0.20
```

Plans call the model once per chapter. Bounded retries can increase actual attempts.
Use `--aligned` to require the source term and whole English phrase in the same
aligned passage. Use `--examples` to enable alignment and add bounded prior
examples when space remains. Both checks can reject valid inflections. The default
memory budget is 3,000 characters per source passage. It applies to selected
memory only, separate from input text, output length and the total model context.

The writer does not know a reported name until its chapter is complete. This
entry point handles the writer strategy and its independent control. The existing
book runner provides the separate source-extraction and glossary workflows.

## Replay a run

Repeat the source and generation settings from the original run. Point
`--replay` at its output directory and choose a new destination. Replay rebuilds
chapter output and memory state from the response cache. It uses no credentials.
A missing or mismatched response stops the run.

```sh
python -m agentic_translation.memory_run --source my-chapters \
  --out runs/replayed --strategy writer --replay runs/writer
```

## Read the output

- `report.json` lists assigned and delivered chapters, provider attempts, cache
  hits and run-level spending estimates. Unknown usage retains its budget
  reservation and is reported separately. Pricing uses the provider rate card
  in the harness and can differ from billing.
- `chapters/` holds English text and JSON records of the terms supplied, accepted
  and rejected for each chapter. For a new name the first proposal that passes
  validation wins. Later proposals for that key appear as `duplicate_in_chapter`.
  A key stored in an earlier chapter appears as `already_recorded`.
  Each record also includes warnings and provider receipts.
- `story_memory/` holds validated terminology and snapshots in writer mode.
  Keep the generation cache and original inputs if you want to replay.
- A chapter failure stops scheduling. The report marks any later chapters as
  unscheduled and the command exits with a failure. Keep run directories private
  when using private input. Prompts, cache entries and drafts can contain the text.

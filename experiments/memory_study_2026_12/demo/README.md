# Four chapters with writer-reported memory

From the repository root, use Python 3.11 or newer.

```sh
python -m pip install -e .
python -m experiments.memory_study_2026_12.demo
python -m experiments.memory_study_2026_12.demo --check
```

The demo runs offline after installation. Each chapter gets one scripted
response with English prose and a list of reported names. For each pair, the
harness checks that the Chinese name appears in the source and the English
name appears in the draft before adding it to memory. The prompt for chapter four gets the saved
name **Su Yan** when **苏砚** recurs. The harness rejects **Starfall Pier**
because the English draft actually said **Falling Star Ferry**.

The demo opts into checking the aligned passage. The word “porters” cannot establish the term “port.” A report of “stone step” with only “stone steps” in the draft remains available for review. Neither entry is stored automatically.

The prose and name reports are authored. The runtime handles segment parsing,
name validation, storage and prompt construction. These checks establish
that the two strings occur in the texts. They cannot establish whether
the model paired them correctly or whether the output follows a name in its
prompt. The example demonstrates the implementation and provides no live
translation quality or cost measurements.

## Runtime dependencies

The demo uses the normal package dependencies from `pyproject.toml`.
It imports `autonomous_provider` for segment-text parsing, `segmentation`
for chapter splitting, `one_call` for checked name reports and prompt
construction, and `story_memory` for storing names in memory across chapters.

# Checkpoint and replay benchmark

Run from the repository root on Python 3.11 or newer after installing the package.

```sh
python -m experiments.memory_study_2026_12.recovery
python -m experiments.memory_study_2026_12.recovery --json
```

The benchmark sends 250 short authored chapters through the one-call writer, the persistent story memory, and the budgeted provider adapter. A scripted SDK client returns authored completions with the production segment headers. The run uses a temporary directory and requires no credentials or network.

| Scenario | Observed outcome |
|---|---|
| Stop at a chapter boundary | The runner discards the active writer and tape after chapter 125. It reopens the hash-checked memory snapshots and finishes the remaining chapters. Zero completed requests repeat at the transport boundary. |
| Truncated provider response | Chapter 126 completes on the adapter’s single format retry. The full workload records 251 scripted attempts for 250 chapters. |
| Invalid and conflicting name reports | The writer rejects three reports. One is malformed, one proposes a new rendering for a stored name, and one names something absent from the source. The choice recorded in chapter 1 reaches the restarted writer’s prompt and is still present in the chapter 250 prompt. |
| Cache-only replay | The runtime reconstructs all 250 drafts from saved responses. It makes zero transport attempts and adds zero budget reservations. A separate cache-miss case stops before transport. |
| Exhausted budget | The provider adapter refuses the next request when the ledger has committed the full budget. |

The fixture controls where the stop occurs and drives the remaining chapters through the runtime. This exercises checkpoint continuation at a completed chapter boundary. It does not test process termination during writes or measure translation quality, provider uptime, cost, or latency. The CLI exits with a nonzero status if the observed behavior differs from these checks.

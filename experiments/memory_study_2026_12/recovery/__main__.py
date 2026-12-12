"""Exercise checkpoints, replay, and provider failures on an authored serial workload."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from types import TracebackType
from unittest.mock import patch

from openai.types.chat import ChatCompletion

from agentic_translation.autonomous_provider import BudgetedGenerator
from agentic_translation.costing import BudgetExceeded
from agentic_translation.one_call import OneCallWriter
from agentic_translation.providers_llm import LLMProviderUnavailable
from agentic_translation.segmentation import segment_source
from agentic_translation.story_memory import StoryMemoryTape, saved_chapter_ids

NAME = "阿葵"
ACCEPTED = "A-Kui"
CONFLICT = "Keeper Kui"
POLICY = "source-memory-v2"


class BenchmarkFailure(RuntimeError):
    """The runtime did not meet an asserted recovery behavior."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise BenchmarkFailure(message)


class ScriptedProvider:
    """An OpenAI-compatible client double returning only authored completions."""

    def __init__(self, retry_chapter: int, last_chapter: int) -> None:
        self.retry_chapter = retry_chapter
        self.last_chapter = last_chapter
        self.attempts: Counter[int] = Counter()
        self.completed: Counter[int] = Counter()

    def __call__(self, **kwargs) -> ScriptedProvider:
        return self

    def __enter__(self) -> ScriptedProvider:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None
    ) -> None:
        pass

    @property
    def chat(self) -> ScriptedProvider:
        return self

    @property
    def completions(self) -> ScriptedProvider:
        return self

    def create(self, *, messages: list[dict[str, str]], model: str, **kwargs) -> ChatCompletion:
        request = next(json.loads(line) for line in messages[1]["content"].splitlines() if line.startswith("{"))
        segment, = request["source_segments"]
        number = int(re.match(r"第(\d+)章", segment["source_text"])[1])
        self.attempts[number] += 1
        names = "NONE"
        prose = f"In chapter {number}, the lantern cast a shadow."
        if number == 1:
            prose = f"{ACCEPTED} left at dawn."
            names = f"{NAME} => {ACCEPTED}"
        elif number == self.retry_chapter:
            # This chapter attempts to overwrite a term previously saved to the tape.
            prose = f"{CONFLICT} crossed the bridge."
            names = f"not a name report\n{NAME} => {CONFLICT}\n月门 => Moon Gate"
        elif number == self.last_chapter:
            prose = f"{ACCEPTED} returned carrying a lantern."
        body = f"<<<SEGMENT:{segment['segment_id']}>>>\n{prose}"
        truncated = number == self.retry_chapter and self.attempts[number] == 1
        if not truncated:
            self.completed[number] += 1
            body += f"\n<<<SEGMENT:names>>>\n{names}"
        return ChatCompletion.model_validate({
            "id": f"scripted-{number}-{self.attempts[number]}",
            "object": "chat.completion",
            "created": 0,
            "model": model,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": body},
                "finish_reason": "length" if truncated else "stop",
            }],
            "usage": {"prompt_tokens": 80, "completion_tokens": 20, "total_tokens": 100},
        })


def config(root: Path, *, limit: float = 1.0) -> dict:
    return {
        "writer": {"model": "deepseek-flash", "call_timeout_seconds": 10},
        "budgets": {
            "ledger": str(root / "budget.json"),
            "max_experiment_usd": limit,
            "evaluation_reserve_usd": 0,
        },
    }


def run_chapters(writer: OneCallWriter, tape: StoryMemoryTape, sources: dict, chapter_ids: list[str]) -> None:
    previous = tape.snapshot_for_chapter(tape.chapter_ids[-1]) if tape.chapter_ids else None
    for chapter_id in chapter_ids:
        segments = sources[chapter_id]
        entries, terms = writer(chapter_id, segments, previous)
        previous = tape.add_chapter(chapter_id, segments, entries, terms)


def writer_for(generator: BudgetedGenerator, tape: StoryMemoryTape) -> OneCallWriter:
    return OneCallWriter(generator, tape, translation_limit=256, require_aligned_terms=True)


def run_benchmark(root: Path, *, chapter_count: int = 250) -> dict:
    if chapter_count < 4:
        raise ValueError("Use at least four chapters to exercise separate retry and return chapters.")
    prefix_length = chapter_count // 2
    retry_chapter = prefix_length + 1
    chapter_ids = [f"chapter-{number:04}" for number in range(1, chapter_count + 1)]
    sources = {}
    for number, chapter_id in enumerate(chapter_ids, start=1):
        text = f"第{number}章。灯笼投下了影子。"
        if number == 1 or number == retry_chapter or number == chapter_count:
            text = f"第{number}章。{NAME}提着一盏灯笼过桥。"
        sources[chapter_id] = segment_source("authored-recovery", chapter_id, text)

    transport = ScriptedProvider(retry_chapter, chapter_count)
    with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "scripted-offline-key"}), patch("openai.OpenAI", transport):
        memory_dir = root / "memory"
        tape = StoryMemoryTape(run_dir=memory_dir, policy_version=POLICY)
        initial = writer_for(BudgetedGenerator(root, config(root)), tape)
        run_chapters(initial, tape, sources, chapter_ids[:prefix_length])
        drafts = {cid: result.translation for cid, result in initial.results.items()}
        completed_before_stop = transport.completed.copy()
        del initial, tape

        # Continue with new runtime objects and the saved snapshot chain only.
        persisted = saved_chapter_ids(memory_dir)
        require(persisted == chapter_ids[:prefix_length], "The saved checkpoint prefix is incomplete.")
        tape = StoryMemoryTape.load(memory_dir, sources, policy_version=POLICY)
        generator = BudgetedGenerator(root, config(root))
        continued = writer_for(generator, tape)
        run_chapters(continued, tape, sources, chapter_ids[len(persisted):])
        drafts.update((cid, result.translation) for cid, result in continued.results.items())

        repeated = sum(transport.attempts[chapter] - count for chapter, count in completed_before_stop.items())
        require(repeated == 0 and all(count == 1 for count in transport.completed.values()),
                "Continuation made a second transport attempt for a completed chapter.")
        require(len(drafts) == len(transport.completed) == chapter_count
                and saved_chapter_ids(memory_dir) == chapter_ids, "The workload did not complete all chapters.")
        retry = continued.results[chapter_ids[retry_chapter - 1]]
        require([record["status"] for record in retry.receipts] == ["failed", "completed"]
                and retry.receipts[0]["finish_reason"] == "length",
                "The truncated response did not recover in one recorded retry.")
        expected_name = f"TERM {NAME} -> {ACCEPTED}"
        drops = {item["reason"] for item in retry.dropped}
        require(not retry.kept and drops == {"malformed", "already_recorded", "not_in_source"},
                "One or more invalid reports passed the update gate.")
        last = continued.results[chapter_ids[-1]]
        require(expected_name in retry.context_lines.values() and expected_name in last.context_lines.values(),
                "The accepted name from chapter 1 was missing from the resumed prompts.")
        require(not any(context for cid, result in continued.results.items()
                        if cid not in {retry.chapter_id, last.chapter_id}
                        for context in result.context_lines.values()),
                "A chapter without the name received unrelated context.")

        before_replay = transport.attempts.copy()
        ledger_calls = len(generator.ledger.snapshot()["calls"])
        require(ledger_calls == sum(before_replay.values()) == chapter_count + 1,
                "The ledger did not account for exactly one transport attempt per chapter plus one retry.")
        replaying = BudgetedGenerator(root, config(root), replay=True)
        replay_tape = StoryMemoryTape(policy_version=POLICY)
        replay_writer = writer_for(replaying, replay_tape)
        run_chapters(replay_writer, replay_tape, sources, chapter_ids)
        replay_drafts = {cid: result.translation for cid, result in replay_writer.results.items()}
        cache_hits = sum(receipt["cache_hit"] for receipt in replaying.receipts)
        require(drafts == replay_drafts and cache_hits == chapter_count
                and len(replaying.ledger.snapshot()["calls"]) == ledger_calls,
                "Replay changed the drafts or added ledger reservations.")

        empty = root / "cache-miss"
        missing = BudgetedGenerator(empty, config(empty), replay=True)
        try:
            writer_for(missing, StoryMemoryTape())(chapter_ids[0], sources[chapter_ids[0]], None)
        except LLMProviderUnavailable as exc:
            require(str(exc) == "No matching natural-generation replay entry", "Unexpected replay rejection.")
        else:
            raise BenchmarkFailure("A cache miss incorrectly delivered a chapter.")
        limited = root / "exhausted"
        blocked = BudgetedGenerator(limited, config(limited))
        blocked.ledger.reserve("prior-work", 1.0)
        blocked.ledger.settle("prior-work", 1.0, usage_complete=True)
        try:
            writer_for(blocked, StoryMemoryTape())(chapter_ids[0], sources[chapter_ids[0]], None)
        except BudgetExceeded:
            pass
        else:
            raise BenchmarkFailure("The exhausted budget allowed another request.")
        require(transport.attempts == before_replay
                and not missing.ledger.snapshot()["calls"]
                and set(blocked.ledger.snapshot()["calls"]) == {"prior-work"},
                "Replay, a cache miss or budget exhaustion triggered unwanted work.")

    return {
        "chapters": len(drafts),
        "checkpoint_chapters": len(persisted),
        "scripted_attempts": sum(transport.attempts.values()),
        "format_retries": len(retry.receipts) - 1,
        "repeated_completed_attempts": repeated,
        "rejected_name_reports": len(retry.dropped),
        "saved_name_origin_distance_chapters": chapter_count - 1,
        "replay_cache_hits": cache_hits,
        "replay_transport_attempts": sum(transport.attempts.values()) - sum(before_replay.values()),
        "cache_miss_blocked": True,
        "budget_exhaustion_blocked": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chapters", type=int, default=250, help="Number of authored chapters to replay.")
    parser.add_argument("--json", action="store_true", help="Emit the results as JSON.")
    args = parser.parse_args()
    if args.chapters < 4:
        parser.error("--chapters must be at least 4")
    try:
        with TemporaryDirectory(prefix="translation-recovery-") as directory:
            metrics = run_benchmark(Path(directory), chapter_count=args.chapters)
    except BenchmarkFailure as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(metrics, indent=2))
    else:
        print(f"PASS. {metrics['chapters']} authored chapters in {metrics['scripted_attempts']} scripted attempts.")
        print(f"Resumed after chapter {metrics['checkpoint_chapters']} with "
              f"{metrics['repeated_completed_attempts']} repeated completed requests.")
        print(f"Replayed {metrics['replay_cache_hits']} cached chapters with "
              f"{metrics['replay_transport_attempts']} provider attempts.")
        print(f"Recovered from {metrics['format_retries']} truncation and rejected {metrics['rejected_name_reports']} invalid reports.")
        print("The last request included the stored name. Both a cache miss and a spent budget prevented a network call.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

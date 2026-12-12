"""Translate a folder with the same writer, with or without prior name memory."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import asdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
import sys

from .autonomous_provider import BudgetedGenerator, write_json
from .costing import BudgetExceeded
from .one_call import OneCallWriter
from .providers_llm import LLMProviderUnavailable
from .segmentation import segment_source
from .story_memory import StoryMemoryTape

_MODELS = ("deepseek-flash", "deepseek-v4-flash", "deepseek-v4-pro")


def _positive_integer(value: str) -> int:
    try:
        result = int(value)
    except ValueError:
        result = 0
    if result <= 0:
        raise argparse.ArgumentTypeError("Use a positive integer.")
    return result


def _positive_usd(value: str) -> Decimal:
    try:
        amount = Decimal(value)
    except InvalidOperation:
        raise argparse.ArgumentTypeError("Use a positive USD amount.") from None
    if not amount.is_finite() or amount <= 0:
        raise argparse.ArgumentTypeError("Use a positive USD amount.")
    return amount


def _translate(args: argparse.Namespace) -> int:
    path = args.source
    if not path.is_dir():
        raise ValueError(f"Source directory does not exist: {path}")
    files = sorted(p for p in path.glob("*.txt") if p.is_file() and not p.is_symlink())
    if not files:
        raise ValueError("Supply at least one UTF-8 .txt chapter.")
    # Finish input validation before creating artifacts or scheduling calls.
    chapters = []
    for number, file in enumerate(files, start=1):
        chapter_id = f"chapter-{number:04d}"
        segments = segment_source("book", chapter_id, file.read_text(encoding="utf-8-sig"))
        chapters.append((chapter_id, file.name, segments))
    if args.replay and not (args.replay / "generation_cache").is_dir():
        raise ValueError("Replay requires a previous run with a generation_cache directory.")
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    (out / "chapters").mkdir()
    generator = BudgetedGenerator(
        args.replay or out,
        {
            "writer": {"model": args.model},
            "budgets": {
                "ledger": str(out / "spend.json"),
                "max_experiment_usd": str(args.budget_usd or Decimal(0)),
                "evaluation_reserve_usd": "0",
            },
        },
        replay=bool(args.replay),
    )
    tape = StoryMemoryTape(run_dir=out)
    writer = OneCallWriter(
        generator,
        tape,
        translation_limit=args.max_output_tokens,
        max_context_chars=args.memory_chars,
        require_aligned_terms=args.aligned,
        include_term_examples=args.examples,
    )
    report = {
        "mode": "replay" if args.replay else "live",
        "strategy": args.strategy,
        "model": args.model,
        "max_output_tokens": args.max_output_tokens,
        "memory_chars_per_segment": args.memory_chars,
        "aligned_terms": writer.require_aligned_terms,
        "prior_examples": args.examples,
        "assigned": len(chapters),
        "chapters": [],
    }
    snapshot = None
    exit_code = 0
    for index, (chapter_id, filename, segments) in enumerate(chapters):
        chapter = {"id": chapter_id, "source": filename}
        try:
            entries, terms = writer(chapter_id, segments, snapshot)
            result = writer.results.pop(chapter_id)
            if args.strategy == "writer":
                snapshot = tape.add_chapter(chapter_id, segments, entries, terms)
            (out / "chapters" / f"{chapter_id}.txt").write_text(result.translation + "\n", encoding="utf-8")
            write_json(out / "chapters" / f"{chapter_id}.json", asdict(result))
            chapter["status"] = "delivered"
        except (OSError, LLMProviderUnavailable, BudgetExceeded, ValueError) as exc:
            chapter.update(status="failed", error=str(exc))
            exit_code = 1
        except KeyboardInterrupt:
            chapter.update(status="interrupted", error="Interrupted")
            exit_code = 130
        report["chapters"].append(chapter)
        if exit_code:
            # Later chapters could depend on the failed chapter's state. Preserve
            # the completed prefix and account for the unscheduled suffix.
            report["chapters"].extend(
                {"id": later_id, "source": later_name, "status": "unscheduled"}
                for later_id, later_name, _ in chapters[index + 1:]
            )
            print(f"{chapter_id}: {chapter['error']}", file=sys.stderr)
            break

    ledger = generator.ledger.snapshot()
    attempts = len(ledger["calls"])
    cache_hits = sum(receipt.get("cache_hit") is True for receipt in generator.receipts)
    report.update(
        delivered=sum(chapter["status"] == "delivered" for chapter in report["chapters"]),
        provider_attempts=attempts,
        cache_hits=cache_hits,
        estimated_actual_usd=ledger["estimated_actual_usd"],
        budget_committed_usd=ledger["budget_committed_usd"],
        unknown_usage_calls=ledger["unknown_usage_calls"],
    )
    write_json(out / "report.json", report)
    print(f"{report['delivered']}/{report['assigned']} chapters delivered. "
          f"{attempts} provider attempts, {cache_hits} cache hits. Report: {out / 'report.json'}")
    return exit_code


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Folder of UTF-8 .txt files in filename order")
    parser.add_argument("--out", required=True, type=Path, help="New directory for translations, memory, and receipts")
    parser.add_argument("--strategy", choices=("writer", "independent"), default="writer",
                        help="Carry verified names forward or run the same writer on each chapter independently")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--live", action="store_true", help="Allow DeepSeek requests with an explicit budget")
    mode.add_argument("--replay", type=Path, metavar="PREVIOUS_RUN", help="Read a previous live run's cache")
    parser.add_argument("--budget-usd", type=_positive_usd, help="Spend ceiling for live requests")
    parser.add_argument("--model", choices=_MODELS, default=_MODELS[0])
    parser.add_argument("--max-output-tokens", type=_positive_integer, default=8192)
    parser.add_argument("--memory-chars", type=_positive_integer, default=3000)
    parser.add_argument("--aligned", action="store_true", help="Require both forms in an aligned source and draft segment")
    parser.add_argument("--examples", action="store_true", help="Attach bounded prior source examples and enable alignment")
    args = parser.parse_args(argv)
    if args.live != (args.budget_usd is not None):
        parser.error("--budget-usd is required for --live and unavailable for --replay")
    try:
        return _translate(args)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())

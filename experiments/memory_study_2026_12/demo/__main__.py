"""Run four authored chapters through the writer-reported name memory."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from typing import Any, Sequence

from agentic_translation.autonomous_provider import parse_segment_text
from agentic_translation.one_call import OneCallResult, OneCallWriter
from agentic_translation.segmentation import segment_source
from agentic_translation.story_memory import StoryMemoryTape


@dataclass(frozen=True)
class Chapter:
    source: str
    translation: str
    reported_names: str = "NONE"


CHAPTERS = (
    Chapter(
        "船夫苏砚把一封信藏在空灯笼里。",
        "The boatman Su Yan hid a letter inside an empty lantern.",
        "苏砚 => Su Yan",
    ),
    Chapter(
        "天亮前，退潮露出了渡口下的石阶。码头上只剩搬运工。",
        "Before daybreak, the falling tide revealed the stone steps at the landing. Only porters remained.",
        "石阶 => stone step\n码头 => port",
    ),
    Chapter(
        "鱼贩在落星渡支起木桌，把第一条鱼留给邮差。",
        "At Falling Star Ferry, the fish seller set up a wooden table and saved the first fish for the mail carrier.",
        "落星渡 => Starfall Pier",
    ),
    Chapter(
        "苏砚到了落星渡，见木桌上只剩一盏灯笼。",
        "When Su Yan reached Falling Star Ferry, only a lantern remained on the wooden table.",
    ),
)


class ScriptedWriterResponse:
    """Supply authored response bodies at the model boundary."""

    def __init__(self) -> None:
        self.receipts: list[dict[str, str]] = []
        self.requests: list[dict[str, Any]] = []

    def call(self, operation: str, prompt: str, schema: dict, *, max_output_tokens: int) -> dict:
        if operation != "memory_one_call" or len(self.requests) >= len(CHAPTERS):
            raise RuntimeError(f"Unexpected model call in offline demo: {operation}")
        chapter = CHAPTERS[len(self.requests)]
        request = json.loads(prompt.splitlines()[-1])
        segment_id, = (segment["segment_id"] for segment in request["source_segments"])
        response = (
            f"<<<SEGMENT:{segment_id}>>>\n{chapter.translation}\n"
            f"<<<SEGMENT:names>>>\n{chapter.reported_names}"
        )
        payload = parse_segment_text(response, schema["x-segment-text-envelope"])
        self.requests.append(request)
        self.receipts.append({"operation": operation, "provider": "authored_offline"})
        return payload


def run_demo() -> tuple[list[OneCallResult], list[dict[str, Any]]]:
    tape = StoryMemoryTape()
    generator = ScriptedWriterResponse()
    writer = OneCallWriter(generator, tape, translation_limit=512, require_aligned_terms=True)
    snapshot = None
    for number, chapter in enumerate(CHAPTERS, start=1):
        chapter_id = f"chapter-{number}"
        segments = segment_source("ferry-demo", chapter_id, chapter.source)
        entries, terms = writer(chapter_id, segments, snapshot)
        snapshot = tape.add_chapter(chapter_id, segments, entries, terms)
    return list(writer.results.values()), generator.requests


def supplied_lines(request: dict[str, Any]) -> list[str]:
    return [
        line
        for segment_context in request.get("source_grounded_context_by_segment", {}).values()
        for line in segment_context.splitlines()
    ]


def check_demo(results: Sequence[OneCallResult], requests: Sequence[dict[str, Any]]) -> None:
    """Check acceptance, selective delivery, and rejection via the scripted run."""
    if len(results) != len(CHAPTERS) or len(requests) != len(CHAPTERS):
        raise RuntimeError("Expected one response and one request per chapter.")
    if ("苏砚", "Su Yan") not in results[0].kept:
        raise RuntimeError("The first chapter did not record Su Yan.")
    if {(v["target"], v["reason"]) for v in results[1].dropped} != {
        ("stone step", "possible_plural"), ("port", "not_in_aligned_segment")
    } or results[1].kept:
        raise RuntimeError("An embedded word or uncertain plural was treated as exact evidence.")
    if any(supplied_lines(request) for request in requests[:3]):
        raise RuntimeError("A name reached the prompt before an accepted name recurred.")
    if not any(
        item["source"] == "落星渡" and item["reason"] == "not_in_translation"
        for item in results[2].dropped
    ):
        raise RuntimeError("The third chapter did not reject the unsupported English rendering.")
    last_lines = supplied_lines(requests[-1])
    if "TERM 苏砚 -> Su Yan" not in last_lines:
        raise RuntimeError("The recurring name never reached the fourth chapter's prompt.")
    if any("落星渡" in line for line in last_lines):
        raise RuntimeError("A rejected name reached the fourth chapter's prompt.")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify the fixture and print a short result.")
    args = parser.parse_args(argv)
    results, requests = run_demo()
    check_demo(results, requests)
    if args.check:
        print("PASS. Four authored chapters, one scripted response each. Saved name reached the recurring chapter and the rejected name stayed out.")
        return 0

    print("Story memory across four chapters")
    print("The English drafts and reported names are authored. The harness checks the reports and builds the prompts.\n")
    for chapter, result, request in zip(CHAPTERS, results, requests, strict=True):
        print(result.chapter_id.replace("-", " ").capitalize())
        print(f"  Chinese          {chapter.source}")
        print(f"  English          {result.translation}")
        lines = supplied_lines(request)
        print(f"  Names in prompt  {', '.join(lines) if lines else 'None'}")
        for source, target in result.kept:
            print(f"  Saved            {source} → {target}")
        for item in result.dropped:
            label = "Check plural" if item["reason"] == "possible_plural" else "Rejected"
            print(f"  {label:16} {item['source']} → {item['target']} ({item['reason']})")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

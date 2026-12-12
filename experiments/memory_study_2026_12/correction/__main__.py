"""Recompute the chapter requests affected by an authored name correction."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from typing import Any, Sequence

from agentic_translation.autonomous_provider import parse_segment_text
from agentic_translation.one_call import OneCallWriter
from agentic_translation.segmentation import segment_source
from agentic_translation.story_memory import SourceEvidence, StoryMemoryTape, TerminologyCandidate


@dataclass(frozen=True)
class Chapter:
    source: str
    english: str
    reported_names: str = "NONE"


CHAPTERS = {
    "01": Chapter("邮差沿着青河走到渡口。", "The mail carrier followed the Green River down to the ferry.", "青河 => Green River"),
    "02": Chapter("日出前，塔楼的钟响了一声。", "Before sunrise, the tower bell rang once."),
    "03": Chapter(
        "青河上漂着照水灯。那盏灯以河得名。",
        "The {河色} Beacon floated on the {青河}. The lantern was named after the river.",
        "照水灯 => {河色} Beacon",
    ),
    "04": Chapter("雨下起来，邮差关上了木门。", "It started raining, and the mail carrier shut the wooden door."),
    "05": Chapter("守夜人擦亮了照水灯。", "The watchman polished the {照水灯}."),
    "06": Chapter("天亮时，山上只剩两间空屋。", "At daybreak, only two empty houses remained on the hill."),
}
CHAPTER_IDS_BY_SOURCE = {chapter.source: chapter_id for chapter_id, chapter in CHAPTERS.items()}
CORRECTION = TerminologyCandidate(
    source="青河",
    target="Azure River",
    source_evidence=(SourceEvidence("01", "s0001", "青河"),),
    adjudication_reason="source_correction",
    adjudication_detail="The editor approved Azure River as the name from chapter 03 onward.",
)


@dataclass
class ScriptedGenerator:
    """Reuse a saved response only when the full model request matches."""

    previous: dict[str, tuple[tuple, dict[str, Any]]] = field(default_factory=dict)
    saved: dict[str, tuple[tuple, dict[str, Any]]] = field(default_factory=dict)
    receipts: list[dict[str, str]] = field(default_factory=list)
    generated: list[str] = field(default_factory=list)
    reused: list[str] = field(default_factory=list)

    def call(self, operation: str, prompt: str, schema: dict, *, max_output_tokens: int) -> dict:
        request = json.loads(prompt.splitlines()[-1])
        segment, = request["source_segments"]
        chapter_id = CHAPTER_IDS_BY_SOURCE[segment["source_text"]]
        key = (operation, prompt, schema, max_output_tokens)
        cached = self.previous.get(chapter_id)
        if cached is not None and cached[0] == key:
            response = cached[1]
            self.reused.append(chapter_id)
            source = "replay"
        else:
            terms = {}
            for line in request.get("source_grounded_context_by_segment", {}).get(segment["segment_id"], "").splitlines():
                name, target = line.removeprefix("TERM ").split(" -> ", 1)
                terms[name] = target
            if "青河" in terms:
                terms["河色"] = terms["青河"].removesuffix(" River")
            chapter = CHAPTERS[chapter_id]
            response = parse_segment_text(
                f"<<<SEGMENT:{segment['segment_id']}>>>\n{chapter.english.format_map(terms)}\n"
                f"<<<SEGMENT:names>>>\n{chapter.reported_names.format_map(terms)}",
                schema["x-segment-text-envelope"],
            )
            self.generated.append(chapter_id)
            source = "script"
        self.saved[chapter_id] = (key, response)
        self.receipts.append({"operation": operation, "provider": source})
        return response


def run_pass(generator: ScriptedGenerator, *, correct: bool = False) -> tuple[OneCallWriter, StoryMemoryTape]:
    tape = StoryMemoryTape()
    writer = OneCallWriter(generator, tape, translation_limit=256, require_aligned_terms=True)
    snapshot = None
    for chapter_id, chapter in CHAPTERS.items():
        segments = segment_source("correction-demo", chapter_id, chapter.source)
        entries, terms = writer(chapter_id, segments, snapshot)
        if correct and chapter_id == "02":
            terms.append(CORRECTION)
        snapshot = tape.add_chapter(chapter_id, segments, entries, terms)
    return writer, tape


def compare() -> list[tuple[str, str, str, str]]:
    """Check selective replay against full replay and return the chapter trace."""
    original = ScriptedGenerator()
    before, _ = run_pass(original)
    selective = ScriptedGenerator(previous=original.saved)
    after, selective_tape = run_pass(selective, correct=True)
    fresh = ScriptedGenerator()
    reference, reference_tape = run_pass(fresh, correct=True)

    trace = []
    for chapter_id in CHAPTERS:
        actual = after.results[chapter_id]
        expected = reference.results[chapter_id]
        if (actual.translation, actual.kept) != (expected.translation, expected.kept):
            raise RuntimeError(f"Selective replay diverged from the full replay at chapter {chapter_id}")
        if selective_tape.snapshot_for_chapter(chapter_id).terminology != reference_tape.snapshot_for_chapter(chapter_id).terminology:
            raise RuntimeError(f"Terminology state diverged at chapter {chapter_id}")
        mode = "generated" if chapter_id in selective.generated else "reused"
        trace.append((chapter_id, mode, before.results[chapter_id].translation, actual.translation))

    if fresh.generated != list(CHAPTERS) or selective.generated != ["03", "05"] or selective.reused != ["01", "02", "04", "06"]:
        raise RuntimeError("Unexpected generated or reused chapters")
    return trace


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify selective replay and print a summary.")
    args = parser.parse_args(argv)
    trace = compare()

    if not args.check:
        print("An editor changes Green River to Azure River after chapter 02.\n")
        for chapter_id, mode, before, after in trace:
            print(f"{chapter_id}  {mode:9}  {after}")
            if before != after:
                print(f"    previously {before}")
        print()
    generated = sum(mode == "generated" for _, mode, _, _ in trace)
    print(f"PASS. Selective replay generated {generated} of {len(trace)} scripted responses and reused {len(trace) - generated}.")
    print("The full corrected replay matched every chapter's translation and terminology.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

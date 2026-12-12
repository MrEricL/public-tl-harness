"""Translate one chapter and request its new names in the same response.

Call OneCallWriter in story order with the previous memory snapshot. The
call returns checked terminology candidates and an empty list of story
facts. The caller adds accepted candidates to StoryMemoryTape and can read
the saved draft and decisions from writer.results[chapter_id].

The implementation uses segment-text-v1. The final <<<SEGMENT:names>>>
block reports the pairs. The offline four-chapter demo demonstrates the
opt-in aligned passage check with a scripted generator.
"""

from __future__ import annotations

import json
import re
import time
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from .segmentation import DraftSegment, SourceSegment, parse_draft_envelope, render_draft
from .story_memory import MemorySnapshot, SourceEvidence, TerminologyCandidate
from .unattended import (
    TERM_ADHERENCE_INSTRUCTION,
    TRANSLATION_INSTRUCTION,
    TRANSLATION_SCHEMA,
    _source_payload,
    clean_term_target,
)

# Same wording as the segment-text-v1 branch of agentic_translation.unattended._translate.
_OUTPUT_INSTRUCTION = (
    "For each source segment, write a header line exactly <<<SEGMENT:segment_id>>> using its real ID, "
    "then its complete English prose. Include each ID once in source order. Use no JSON or code fences. "
    "You may merge or split paragraphs within each segment."
)

NAMES_REPORT_INSTRUCTION = (
    "After the last segment, write one more header line exactly <<<SEGMENT:names>>> and under it list up "
    "to {cap} names and terms from this chapter that have no TERM line and are likely to recur: people, "
    "places, sects, techniques, ranks and items. One per line as 中文 => English, with the Chinese copied "
    "exactly from the source and the English exactly as you wrote it in your translation. Keep personal "
    "names in pinyin. When a new term contains a term that has a TERM line, build its English on that "
    "line's English. Write nothing else under that header; leave it empty if there are none. "
)
# names-report-v2 (December 5): the first version recorded fewer names than the
# reading call (it asked only for names "likely to recur") and wrote some
# titles and realms in pinyin, which then stayed in memory.
NAMES_REPORT_INSTRUCTION_V2 = (
    "After the last segment, write one more header line exactly <<<SEGMENT:names>>> and under it list up "
    "to {cap} names and terms from this chapter that have no TERM line: every person, place, sect, "
    "technique, rank, realm, title, item and other term special to this story. One per line as "
    "中文 => English, with the Chinese copied exactly from the source and the English exactly as you "
    "wrote it in your translation. Write personal names in pinyin; translate titles, ranks, realms, "
    "techniques and items by their meaning, not in pinyin. When a new term contains a term that has a "
    "TERM line, build its English on that line's English. Write nothing else under that header. "
)
NAMES_REPORT_INSTRUCTIONS = {"": NAMES_REPORT_INSTRUCTION, "names-report-v1": NAMES_REPORT_INSTRUCTION,
                             "names-report-v2": NAMES_REPORT_INSTRUCTION_V2}
# The segment-text-v1 transport (agentic_translation/autonomous_provider.py,
# parse_segment_text) rejects a header with no text under it ("Empty translated
# segment"), so true emptiness cannot reach us; this asks for a literal
# placeholder instead. NAMES_REPORT_INSTRUCTION above keeps the brief's exact
# wording; this sentence is appended separately so that wording stays intact.
_NAMES_EMPTY_FALLBACK_INSTRUCTION = (
    "The transport requires nonblank text under every header: if there is nothing to list, write the "
    "single word NONE under <<<SEGMENT:names>>> instead of leaving it blank. "
)
_NONE_SENTINEL_RE = re.compile(r"^\(?none\)?\.?$", re.IGNORECASE)

# Accepts "中文 => English", "中文 -> English", "中文 = English", "中文：English",
# with an optional leading bullet or number.
_NAME_LINE_RE = re.compile(
    r"^(?:[-*•]+\s*)?(?:\d+[.):]\s*)?(?P<source>.+?)\s*(?:=>|->|：|=)\s*(?P<target>.+?)\s*$"
)

DROP_REASONS = (
    "not_in_source", "not_in_translation", "already_recorded", "malformed", "over_cap",
    "not_in_aligned_segment", "possible_plural",
)


def aligned_term_segment(
    segments: Sequence[SourceSegment], drafts: Sequence[DraftSegment], source: str, target: str,
) -> str | None:
    """Find the first aligned passage with both reported forms.

    English must match as a complete phrase, ignoring case and allowing
    surrounding punctuation. This checks co-occurrence within a passage.
    """
    if not source.strip() or not target.strip():
        return None
    pattern = re.compile(rf"(?<!\w){re.escape(target)}(?!\w)", re.IGNORECASE)
    draft_by_id = {draft.segment_id: draft.translated_text for draft in drafts}
    for segment in segments:
        if source not in segment.text:
            continue
        text = draft_by_id.get(segment.segment_id, "")
        for match in pattern.finditer(text):
            start, end = match.span()
            # Python's word class excludes marks, such as a decomposed accent.
            if start and unicodedata.category(text[start - 1]).startswith("M"):
                continue
            if end < len(text) and unicodedata.category(text[end]).startswith("M"):
                continue
            return segment.segment_id
    return None


LINKED_TERM_INSTRUCTION = (
    "Keep established names exactly, even when unusual. A name is tied to what it names, not "
    "to a string of characters. Before using it, check the earlier example against the new context. "
    "If the same characters are simply an ordinary word here, translate that word normally. "
    "Translate the source passage only. "
)


def term_example(source: str, target: str, prior: str) -> str:
    """Attach a translation to the particular earlier use that established it."""
    return f'In “{" ".join(prior.split())}” the established name for {source} was {target}.'


def _excerpt(text: str, source: str) -> str:
    """Retain a verbatim window at the first mention, bounded by the sentence."""
    index = text.index(source)
    end = index + len(source)
    left = re.split(r"[。！？\n]", text[max(0, index - 48):index])[-1]
    right = re.split(r"(?<=[。！？\n])", text[end:end + 48], maxsplit=1)[0]
    return (left + source + right).strip()


def names_only_context(segments: Sequence[SourceSegment], snapshot: MemorySnapshot | None, *,
                       max_context_chars: int = 3000, include_term_examples: bool = False) -> dict[str, str]:
    """Per-segment TERM lines for ``snapshot``'s accepted/changed terminology.

    Pure function of ``segments`` and ``snapshot`` (no tape state read). Formats
    and orders lines exactly as ``StoryMemoryTape.context_for_segment(...,
    fact_policy="terms_only")`` would for a later chapter that shares this
    snapshot: active terms (last decision per Chinese source, in the order
    each first appeared) whose Chinese occurs in the segment's text, each as
    ``TERM <source> -> <target>``, kept within ``max_context_chars`` by the
    same over-budget-skip-and-continue rule the tape pack uses. A segment
    with no matching line gets "". Optional examples expand lines only when
    spare space remains after reserving every fitting term.
    """
    active: dict[str, str] = {}
    examples: dict[str, str] = {}
    for decision in (snapshot.terminology if snapshot is not None else ()):
        if decision.outcome in ("accepted", "changed"):
            active[decision.source] = decision.target
            if include_term_examples:
                examples.pop(decision.source, None)
                for evidence in decision.source_evidence:
                    quote = evidence.exact_excerpt
                    if decision.source in quote and quote.strip() != decision.source:
                        examples[decision.source] = _excerpt(quote, decision.source)
                        break
    result: dict[str, str] = {}
    for segment in segments:
        matching = [(source, target) for source, target in active.items() if source in segment.text]
        kept: list[str] = []
        expansions: list[tuple[int, str]] = []
        used = 0
        for source, target in matching:
            line = f"TERM {source} -> {target}"
            extra = len(line) + (1 if kept else 0)
            if used + extra > max_context_chars:
                continue
            if source in examples:
                expansions.append((len(kept), term_example(source, target, examples[source])))
            kept.append(line)
            used += extra
        # Preserve every fitting name before spending remaining space on evidence.
        for index, expanded in expansions:
            delta = len(expanded) - len(kept[index])
            if used + delta <= max_context_chars:
                kept[index] = expanded
                used += delta
        result[segment.segment_id] = "\n".join(kept)
    return result


def _split_payload(payload: Mapping[str, Any],
                   segments: Sequence[SourceSegment]) -> tuple[tuple[DraftSegment, ...], str, dict[str, Any] | None]:
    """Pull the pseudo "names" segment out before coverage-checking the rest."""
    raw = list(payload.get("segments", [])) if isinstance(payload, Mapping) else []
    names_item = next((item for item in raw if isinstance(item, Mapping) and item.get("segment_id") == "names"), None)
    if names_item is None:
        names_text: str = ""
        warning: dict[str, Any] | None = {
            "code": "one_call_names_missing",
            "message": "The writer's response had no <<<SEGMENT:names>>> section.",
        }
    else:
        value = names_item.get("translated_text")
        names_text, warning = (value if isinstance(value, str) else ""), None
    stripped = {"segments": [item for item in raw
                              if not (isinstance(item, Mapping) and item.get("segment_id") == "names")]}
    drafts = parse_draft_envelope(stripped, segments)
    return drafts, names_text, warning


def _call_writer(generator: Any, prompt: str, segments: Sequence[SourceSegment], limit: int):
    """One writer call, with the same single recovery attempt as ``_generate_covered``."""
    ids = [item.segment_id for item in segments]
    schema = {**TRANSLATION_SCHEMA, "x-segment-text-envelope": [*ids, "names"]}
    payload = generator.call("memory_one_call", prompt, schema, max_output_tokens=limit)
    try:
        return _split_payload(payload, segments)
    except ValueError as exc:
        generator.coverage_recovery_attempted = True
        recovery_prompt = (
            prompt + "\n\nYour previous segment output did not cover every source segment exactly once: "
            + str(exc) + "\nReturn complete corrected <<<SEGMENT:segment_id>>> sections, no JSON or "
            "fences. Include all required IDs, and still end with a corrected <<<SEGMENT:names>>> "
            "section. Keep translated text already correct. Previous parsed output:\n"
            + json.dumps(payload, ensure_ascii=False)
        )
        corrected = generator.call("memory_one_call", recovery_prompt, schema, max_output_tokens=limit)
        return _split_payload(corrected, segments)


@dataclass
class OneCallResult:
    """The saved draft, context, term decisions and receipts for one chapter."""
    chapter_id: str
    translation: str
    draft_segments: list[dict[str, str]]
    context_lines: dict[str, str]
    receipts: list[dict[str, Any]]
    kept: list[tuple[str, str]]
    dropped: list[dict[str, Any]]
    warnings: list[Any] = field(default_factory=list)
    status: str = "delivered"
    elapsed_seconds: float = 0.0


class OneCallWriter:
    """Translates a chapter and reports its new names in one call; keeps checked pairs.

    ``generator.call`` is used exactly once per chapter (plus at most one
    envelope-coverage recovery call), under the "memory_one_call" operation.
    Call once per chapter, in story order, for every chapter the memory loop
    visits (lead-in and scored): ``writer(chapter_id, segments,
    previous_snapshot)``.
    Set ``require_aligned_terms`` to require the reported forms to co-occur in
    the same passage. Optional include_term_examples also enables this check
    and records short source excerpts for future uses. Existing runs keep the
    chapter-wide checks by default.
    """

    def __init__(self, generator: Any, tape: Any, *, translation_limit: int,
                 clean: Any = None, term_cap: int = 24, max_context_chars: int = 3000,
                 instruction_version: str = "", require_aligned_terms: bool = False,
                 include_term_examples: bool = False):
        self.generator = generator
        self.tape = tape
        self.translation_limit = translation_limit
        self.clean = clean or clean_term_target
        self.term_cap = term_cap
        if instruction_version not in NAMES_REPORT_INSTRUCTIONS:
            raise ValueError(f"Unknown one-call names instruction: {instruction_version}")
        self.instruction_version = instruction_version
        self.include_term_examples = include_term_examples
        self.require_aligned_terms = require_aligned_terms or include_term_examples
        self.max_context_chars = max_context_chars
        self.results: dict[str, OneCallResult] = {}

    def __call__(self, chapter_id: str, segments: Sequence[SourceSegment],
                 previous_snapshot: MemorySnapshot | None) -> tuple[list[Any], list[TerminologyCandidate]]:
        segments = list(segments)
        context = names_only_context(segments, previous_snapshot, max_context_chars=self.max_context_chars,
                                     include_term_examples=self.include_term_examples)
        instruction = LINKED_TERM_INSTRUCTION if self.include_term_examples else TERM_ADHERENCE_INSTRUCTION
        any_lines = any(text for text in context.values())
        names_instruction = (NAMES_REPORT_INSTRUCTIONS[self.instruction_version].format(cap=self.term_cap)
                              + _NAMES_EMPTY_FALLBACK_INSTRUCTION)
        request: dict[str, Any] = {"source_segments": _source_payload(segments)}
        if any_lines:
            request["source_grounded_context_by_segment"] = context
            if self.include_term_examples and previous_snapshot:
                # Exclude the already stored keys from the names report even when the
                # translation evidence is a sentence instead of a TERM line.
                text = "".join(segment.text for segment in segments)
                request["already_recorded_sources"] = list(dict.fromkeys(
                    term.source for term in previous_snapshot.terminology
                    if term.outcome in ("accepted", "changed") and term.source in text
                ))
                names_instruction += (
                    "For the names report, every item in already_recorded_sources has already been saved. "
                    "Skip every one of those Chinese keys, including keys shown through earlier examples. "
                    "Report only NEW entries. "
                )
        prompt = (
            TRANSLATION_INSTRUCTION
            + (instruction if any_lines else "")
            + _OUTPUT_INSTRUCTION + " " + names_instruction + "\n"
            + json.dumps(request, ensure_ascii=False)
        )
        before = len(self.generator.receipts)
        started = time.perf_counter()
        drafts, names_text, missing_warning = _call_writer(self.generator, prompt, segments, self.translation_limit)
        elapsed = time.perf_counter() - started
        receipts = list(self.generator.receipts[before:])
        translation = render_draft(drafts, source_segments=segments)
        draft_dicts = [{"segment_id": item.segment_id, "translated_text": item.translated_text} for item in drafts]
        terms, dropped = self._parse_candidates(
            chapter_id, names_text, segments, drafts, translation, previous_snapshot,
        )
        warnings: list[Any] = [missing_warning] if missing_warning else []
        self.results[chapter_id] = OneCallResult(
            chapter_id=chapter_id, translation=translation, draft_segments=draft_dicts,
            context_lines=context, receipts=receipts, kept=[(term.source, term.target) for term in terms],
            dropped=dropped,
            warnings=warnings, status="delivered", elapsed_seconds=elapsed,
        )
        return [], terms

    def _parse_candidates(
        self, chapter_id: str, names_text: str, segments: Sequence[SourceSegment], drafts: Sequence[DraftSegment],
        translation: str, previous_snapshot: MemorySnapshot | None,
    ) -> tuple[list[TerminologyCandidate], list[dict[str, Any]]]:
        already: set[str] = set()
        for decision in (previous_snapshot.terminology if previous_snapshot is not None else ()):
            if decision.outcome in ("accepted", "changed"):
                already.add(decision.source)
        chapter_text = "".join(segment.text for segment in segments)
        translation_lower = translation.lower()
        kept: list[TerminologyCandidate] = []
        dropped: list[dict[str, Any]] = []
        accepted_here: set[str] = set()
        for raw_line in names_text.splitlines():
            line = raw_line.strip()
            if not line or _NONE_SENTINEL_RE.match(line):
                continue
            match = _NAME_LINE_RE.match(line)
            if not match:
                dropped.append({"source": line, "target": None, "reason": "malformed"})
                continue
            source = match.group("source").strip()
            target_raw = match.group("target").strip()
            if not source or not target_raw:
                dropped.append({"source": source or line, "target": target_raw or None, "reason": "malformed"})
                continue
            cleaned = self.clean(target_raw)
            if source in accepted_here:
                dropped.append({"source": source, "target": cleaned, "reason": "duplicate_in_chapter"})
                continue
            if source not in chapter_text:
                dropped.append({"source": source, "target": cleaned, "reason": "not_in_source"})
                continue
            # Report repeats consistently even when the new spelling is absent from the draft.
            if source in already:
                dropped.append({"source": source, "target": cleaned, "reason": "already_recorded"})
                continue
            if not cleaned:
                dropped.append({"source": source, "target": cleaned, "reason": "not_in_translation"})
                continue
            if self.require_aligned_terms:
                segment_id = aligned_term_segment(segments, drafts, source, cleaned)
                if segment_id is None:
                    reason = (
                        "not_in_aligned_segment" if cleaned.lower() in translation_lower else "not_in_translation"
                    )
                    # A final s may be an inflection or part of a proper name. Keep it for review.
                    if aligned_term_segment(segments, drafts, source, cleaned + "s") is not None:
                        reason = "possible_plural"
                    dropped.append({"source": source, "target": cleaned, "reason": reason})
                    continue
            elif cleaned.lower() not in translation_lower:
                dropped.append({"source": source, "target": cleaned, "reason": "not_in_translation"})
                continue
            else:
                segment_id = None
            if len(kept) >= self.term_cap:
                dropped.append({"source": source, "target": cleaned, "reason": "over_cap"})
                continue
            if segment_id is None:
                segment_id = next(segment.segment_id for segment in segments if source in segment.text)
            quote = source
            if self.include_term_examples:
                text = next(segment.text for segment in segments if segment.segment_id == segment_id)
                quote = _excerpt(text, source)
            # A bad first proposal must not suppress a later valid one.
            accepted_here.add(source)
            kept.append(TerminologyCandidate(
                source=source, target=cleaned,
                source_evidence=(SourceEvidence(chapter_id, segment_id, quote),),
                provisional=False,
            ))
        return kept, dropped

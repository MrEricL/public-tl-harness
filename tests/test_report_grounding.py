from __future__ import annotations

import json

import pytest

from agentic_translation.one_call import OneCallWriter, aligned_term_segment
from agentic_translation.segmentation import DraftSegment, segment_source
from agentic_translation.story_memory import StoryMemoryTape


class ScriptedWriter:
    def __init__(self, chapters):
        self.chapters = iter(chapters)
        self.requests = []
        self.receipts = []

    def call(self, operation, prompt, schema, *, max_output_tokens):
        assert operation == "memory_one_call"
        self.requests.append(json.loads(prompt.splitlines()[-1]))
        self.receipts.append({"operation": operation})
        translations, names = next(self.chapters)
        ids = schema["x-segment-text-envelope"]
        assert ids[-1] == "names"
        return {"segments": [
            {"segment_id": segment_id, "translated_text": text}
            for segment_id, text in zip(ids, [*translations, names], strict=True)
        ]}


def passages(chapter_id, *texts):
    return segment_source("invented-story", chapter_id, "\n".join(texts), target_chars=1, max_chars=80)


@pytest.mark.parametrize(("english", "phrase", "found"), [
    ("She reached the spirit’s den.", "spirit", True),
    ("He said: ‘Silver Gate!’", "silver gate", True),
    ("Ignore antispirit and spirituality.", "spirit", False),
    ("The word is élan.", "lan", False),
    ("The word is Cafe\u0301.", "Cafe", False),
    ("Try spirit_box next.", "spirit", False),
    ("She saw spirits.", "spirit", False),
    ("He saw a person.", "", False),
])
def test_aligned_term_requires_a_complete_english_phrase(english, phrase, found):
    segments = passages("chapter-1", "银门就在眼前。")
    segment_id = segments[0].segment_id
    draft = DraftSegment.from_text(segment_id, english)

    assert aligned_term_segment(segments, [draft], "银门", phrase) == (segment_id if found else None)


@pytest.mark.parametrize("require_aligned_terms", [False, True])
def test_writer_can_require_aligned_evidence_without_changing_legacy_checks(require_aligned_terms):
    chapter = "chapter-1"
    segments = passages(chapter, "真气消散了，他关了银门。", "湖边有人。")
    tape = StoryMemoryTape()
    generator = ScriptedWriter([([
        "Spirituality pervaded the closed entrance.",
        "Someone stood at the Silver Gate by the lake.",
    ], "真气 => spirit\n银门 => Silver Gate\n湖边 => Moonlit Shore")])
    options = {"require_aligned_terms": True} if require_aligned_terms else {}
    writer = OneCallWriter(generator, tape, translation_limit=512, **options)
    _, terms = writer(chapter, segments, None)
    result = writer.results[chapter]

    assert len(generator.receipts) == 1
    assert result.status == "delivered"
    if require_aligned_terms:
        assert terms == []
        assert result.kept == []
        assert {d["source"]: d["reason"] for d in result.dropped} == {
            "真气": "not_in_aligned_segment",
            "银门": "not_in_aligned_segment",
            "湖边": "not_in_translation",
        }
    else:
        assert result.kept == [("真气", "spirit"), ("银门", "Silver Gate")]
        assert all(term.source_evidence[0].segment_id == segments[0].segment_id for term in terms)


def test_writer_stores_the_matching_segment_and_supplies_the_verified_term_later():
    first = passages("chapter-1", "远望灯塔的人站在岸上。", "灯塔的火再次点燃。")
    second = passages("chapter-2", "灯塔和月亮照亮了小船。")
    tape = StoryMemoryTape()
    generator = ScriptedWriter([
        (["A watcher stood on shore.", "The Lantern Post's flame was lit again."], "灯塔 => Lantern Post"),
        (["The Lantern Post and the moon lit the boat."], "NONE"),
    ])
    writer = OneCallWriter(generator, tape, translation_limit=512, require_aligned_terms=True)

    entries, terms = writer("chapter-1", first, None)
    [term] = terms
    [evidence] = term.source_evidence
    assert evidence.segment_id == first[1].segment_id
    assert evidence.exact_excerpt == "灯塔"

    snapshot = tape.add_chapter("chapter-1", first, entries, terms)
    writer("chapter-2", second, snapshot)
    assert generator.requests[-1]["source_grounded_context_by_segment"] == {
        second[0].segment_id: "TERM 灯塔 -> Lantern Post",
    }


def test_attached_example_preserves_only_prior_evidence_and_excludes_known_names():
    first = passages("c1", "雨停了。松针书店今天关门。晚饭后他回家了。")
    second = passages("c2", "湿松针落在台阶上。")
    gen = ScriptedWriter([
        (["It stopped raining. Needlewick was closed today. He went home after dinner."],
         "松针 => Needlewick"),
        (["Wet pine needles fell on the steps."], "NONE"),
    ])
    tape = StoryMemoryTape()
    writer = OneCallWriter(gen, tape, translation_limit=512, include_term_examples=True)
    entries, terms = writer("c1", first, None)
    assert terms[0].source_evidence[0].exact_excerpt == "松针书店今天关门。"
    earlier = tape.add_chapter("c1", first, entries, terms)
    _, new = writer("c2", second, earlier)
    assert not new
    message = gen.requests[-1]
    assert message["already_recorded_sources"] == ["松针"]
    hint = message["source_grounded_context_by_segment"]["s0001"]
    assert "松针书店今天关门。" in hint and "Needlewick" in hint
    assert "湿松针" not in hint and "晚饭" not in hint
    assert writer.results["c2"].translation == "Wet pine needles fell on the steps."


def test_examples_cannot_displace_names_when_context_is_tight():
    from agentic_translation.one_call import names_only_context

    first = passages("c1", "春雨书屋在青桥旁。")
    gen = ScriptedWriter([(["Spring Rain Books is beside Bluebridge."],
                           "春雨 => Spring Rain Books\n青桥 => Bluebridge")])
    tape = StoryMemoryTape()
    writer = OneCallWriter(gen, tape, translation_limit=512, include_term_examples=True)
    entries, terms = writer("c1", first, None)
    earlier = tape.add_chapter("c1", first, entries, terms)
    second = passages("c2", "青桥附近的春雨。")
    names = names_only_context(second, earlier)["s0001"]
    packet = names_only_context(second, earlier, max_context_chars=len(names), include_term_examples=True)
    assert "Spring Rain Books" in packet["s0001"] and "Bluebridge" in packet["s0001"]
    assert len(packet["s0001"]) <= len(names)


def test_example_mode_cannot_store_a_name_from_a_different_segment():
    first = passages("c1", "春雨下了一夜。", "隔壁的店关门了。")
    gen = ScriptedWriter([(["It rained all night.", "Spring Rain Books next door closed."],
                           "春雨 => Spring Rain Books")])
    writer = OneCallWriter(gen, StoryMemoryTape(), translation_limit=512, include_term_examples=True)
    _, terms = writer("c1", first, None)
    assert not terms
    assert writer.results["c1"].dropped[0]["reason"] == "not_in_aligned_segment"


@pytest.mark.parametrize("aligned", [False, True])
def test_repeated_key_is_identified_even_when_new_spelling_is_missing(aligned):
    first = passages("c1", "银门开了。")
    second = passages("c2", "银门关了。")
    gen = ScriptedWriter([
        (["Silver Gate opened."], "银门 => Silver Gate"),
        (["Silver Gate closed."], "银门 => Argent Gate"),
    ])
    tape = StoryMemoryTape()
    writer = OneCallWriter(gen, tape, translation_limit=512, require_aligned_terms=aligned)
    entries, terms = writer("c1", first, None)
    snapshot = tape.add_chapter("c1", first, entries, terms)
    _, new_terms = writer("c2", second, snapshot)
    assert not new_terms
    assert writer.results["c2"].dropped == [
        {"source": "银门", "target": "Argent Gate", "reason": "already_recorded"}
    ]


@pytest.mark.parametrize("aligned", [False, True])
def test_first_valid_report_wins_and_later_duplicates_are_visible(aligned):
    segments = passages("c1", "银门开了。")
    gen = ScriptedWriter([
        (["Silver Gate opened."], "银门 => Missing Gate\n银门 => Silver Gate\n银门 => Silver"),
    ])
    writer = OneCallWriter(gen, StoryMemoryTape(), translation_limit=512, require_aligned_terms=aligned)
    _, terms = writer("c1", segments, None)
    assert [(term.source, term.target) for term in terms] == [("银门", "Silver Gate")]
    assert [(row["target"], row["reason"]) for row in writer.results["c1"].dropped] == [
        ("Missing Gate", "not_in_translation"),
        ("Silver", "duplicate_in_chapter"),
    ]

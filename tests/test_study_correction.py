from experiments.memory_study_2026_12.correction.__main__ import ScriptedGenerator, compare, run_pass


def test_correction_recalculates_the_direct_and_transitive_requests():
    trace = {chapter_id: (mode, before, after) for chapter_id, mode, before, after in compare()}
    assert trace["03"] == (
        "generated",
        "The Green Beacon floated on the Green River. The lantern was named after the river.",
        "The Azure Beacon floated on the Azure River. The lantern was named after the river.",
    )
    assert trace["05"] == (
        "generated",
        "The watchman polished the Green Beacon.",
        "The watchman polished the Azure Beacon.",
    )
    assert trace["04"] == (
        "reused",
        "It started raining, and the mail carrier shut the wooden door.",
        "It started raining, and the mail carrier shut the wooden door.",
    )


def test_transitive_request_supplies_only_the_recomputed_name():
    result, tape = run_pass(ScriptedGenerator(), correct=True)
    correction = tape.snapshot_for_chapter("02").terminology[-1]
    assert (correction.outcome, correction.target) == ("changed", "Azure River")
    assert result.results["03"].kept == [("照水灯", "Azure Beacon")]
    assert list(result.results["05"].context_lines.values()) == ["TERM 照水灯 -> Azure Beacon"]
    assert "Green River" in result.results["01"].translation

import pytest

from experiments.memory_study_2026_12.demo.__main__ import check_demo, run_demo


def test_offline_story_memory_demo():
    results, requests = run_demo()

    check_demo(results, requests)

    assert len(results) == 4
    assert "Su Yan" in results[-1].translation


def test_offline_story_memory_check_rejects_unsupported_prompt_name():
    results, requests = run_demo()
    context = requests[-1]["source_grounded_context_by_segment"]
    context["s0001"] += "\nTERM 落星渡 -> Starfall Pier"

    with pytest.raises(RuntimeError, match="rejected name reached"):
        check_demo(results, requests)


def test_sense_check_requires_both_uses_and_rejects_incomplete_answers():
    from experiments.memory_study_2026_12.senses.verify import outcome

    case = {"target": "Daystar", "run": {"fixed": "Daystar sailed.", "free": "Soft morning light."}}
    assert outcome(case, "run") == (True, False)
    case["run"]["free"] = "Daystar filled the room."
    assert outcome(case, "run") == (True, True)
    case["run"]["free"] = " "
    with pytest.raises(ValueError):
        outcome(case, "run")


def test_heldout_totals_are_supported_by_saved_translations():
    import json
    from pathlib import Path
    from experiments.memory_study_2026_12.senses.verify import summary

    path = Path(__file__).resolve().parents[1] / "experiments/memory_study_2026_12/senses/cases.json"
    scored, delta = summary(json.loads(path.read_text(encoding="utf-8")))
    assert scored["current"]["kept"] == scored["linked"]["kept"] == 40
    assert (scored["current"]["passed"], scored["linked"]["passed"]) == (7, 32)
    assert delta == {"gained": 25, "lost": 0}

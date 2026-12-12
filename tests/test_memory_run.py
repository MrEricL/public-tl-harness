import json
from pathlib import Path
from types import SimpleNamespace

import openai
import pytest

from agentic_translation import memory_run
from agentic_translation.segmentation import segment_source
from agentic_translation.story_memory import StoryMemoryTape


def _fail_network(*args, **kwargs):
    raise AssertionError("Unexpected provider connection")


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture
def source(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-credential")
    monkeypatch.setattr(openai, "OpenAI", _fail_network)
    path = tmp_path / "source"
    path.mkdir()
    for filename, text in (
        ("2.txt", "春港的店开门了。"),
        ("1.txt", "春港的船回来了。"),
        ("3.txt", "他们回家了。"),
    ):
        (path / filename).write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def run_scripted(monkeypatch):
    """Substitute the model response at the SDK boundary."""
    def use_responses(chapters):
        remaining = iter(chapters)
        payloads = []

        class ScriptedSDK:
            def __init__(self, **kwargs):
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.complete))

            def __enter__(self):
                return self

            def __exit__(self, *exc_info):
                return None

            def complete(self, *, messages, **kwargs):
                prompt = messages[1]["content"].split("\n\nRequired headers", 1)[0]
                payloads.append(json.loads(prompt.splitlines()[-1]))
                return SimpleNamespace(
                    model="deepseek-flash",
                    usage=SimpleNamespace(model_dump=lambda: {"prompt_tokens": 100, "completion_tokens": 25}),
                    choices=[
                        SimpleNamespace(
                            finish_reason="stop",
                            message=SimpleNamespace(content=next(remaining)),
                        )
                    ],
                    model_dump=lambda: {"provider": "scripted-fixture"},
                )

        monkeypatch.setattr(openai, "OpenAI", ScriptedSDK)
        return payloads
    return use_responses


def _response(prose, names="NONE"):
    return f"<<<SEGMENT:s0001>>>\n{prose}\n<<<SEGMENT:names>>>\n{names}"


def _run(source, out, *flags):
    return memory_run.main(["--source", str(source), "--out", str(out), *flags])


@pytest.mark.parametrize("strategy", ["writer", "independent"])
def test_folder_progress_and_real_cache_only_replay(strategy, source, run_scripted, tmp_path, monkeypatch):
    out = tmp_path / strategy
    args = ["--strategy", strategy, "--examples"]
    observed = run_scripted(
        [
            _response("The boat returned to Spring Harbor.", "春港 => Spring Harbor"),
            _response("The shop in Spring Harbor opened."),
            _response("They went home."),
        ]
    )

    assert _run(source, out, *args, "--live", "--budget-usd", "0.1") == 0
    assert "春港的船" in observed[0]["source_segments"][0]["source_text"]
    context = observed[1].get("source_grounded_context_by_segment", {}).get("s0001", "")
    if strategy == "writer":
        assert "Spring Harbor" in context
        assert "春港的船回来了" in context
        assert observed[1]["already_recorded_sources"] == ["春港"]
        sources = {
            f"chapter-{i:04d}": segment_source(
                "book", f"chapter-{i:04d}", (source / f"{i}.txt").read_text(encoding="utf-8")
            )
            for i in range(1, 4)
        }
        tape = StoryMemoryTape.load(out, sources, policy_version="source-memory-v1")
        assert tape.chapter_ids == ("chapter-0001", "chapter-0002", "chapter-0003")
    else:
        assert context == ""
        assert not (out / "story_memory").exists()
    assert "source_grounded_context_by_segment" not in observed[2]
    report = read(out / "report.json")
    assert report["delivered"] == report["assigned"] == report["provider_attempts"] == 3
    assert report["cache_hits"] == 0
    assert float(report["estimated_actual_usd"]) > 0

    monkeypatch.setattr(openai, "OpenAI", _fail_network)
    monkeypatch.delenv("DEEPSEEK_API_KEY")
    replay = tmp_path / "replayed"
    assert _run(source, replay, *args, "--replay", str(out)) == 0
    assert (replay / "chapters/chapter-0002.txt").read_text() == "The shop in Spring Harbor opened.\n"
    replay_chapter = read(replay / "chapters/chapter-0002.json")
    assert replay_chapter["receipts"][0]["cache_hit"] is True
    assert replay_chapter["context_lines"]["s0001"] == context
    replay_report = read(replay / "report.json")
    assert replay_report["provider_attempts"] == 0
    assert replay_report["cache_hits"] == 3
    assert replay_report["estimated_actual_usd"] == "0"


def test_malformed_chapter_stops_before_publishing_a_draft(source, run_scripted, tmp_path):
    out = tmp_path / "bad-format"
    observed = run_scripted([_response("The boat returned."), "no headers", "still no headers"])

    assert _run(source, out, "--live", "--budget-usd", "0.1") == 1
    report = read(out / "report.json")
    assert report["delivered"] == 1
    assert report["provider_attempts"] == len(observed) == 3
    assert [row["status"] for row in report["chapters"]] == ["delivered", "failed", "unscheduled"]
    assert not (out / "chapters/chapter-0002.txt").exists()
    assert not (out / "story_memory/snapshots/chapter-0002.json").exists()


def test_replay_miss_never_creates_a_network_client(source, tmp_path):
    previous = tmp_path / "previous"
    (previous / "generation_cache").mkdir(parents=True)
    replay = tmp_path / "replay"
    assert _run(source, replay, "--replay", str(previous)) == 1
    report = read(replay / "report.json")
    assert report["provider_attempts"] == report["delivered"] == 0
    assert "No matching natural-generation replay entry" in report["chapters"][0]["error"]


def test_budget_is_required_before_scheduling(source, tmp_path):
    out = tmp_path / "no-budget"
    with pytest.raises(SystemExit) as bad_args:
        _run(source, out, "--live")
    assert bad_args.value.code == 2
    assert not out.exists()

    assert _run(source, out, "--live", "--budget-usd", "0.000001") == 1
    report = read(out / "report.json")
    assert report["provider_attempts"] == report["delivered"] == 0
    assert "ceiling" in report["chapters"][0]["error"].casefold()

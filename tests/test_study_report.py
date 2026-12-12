"""The local viewer should show both positive and negative cases without executing model text."""

import json
import re
import sys

import pytest

from experiments.memory_study_2026_12 import report


def test_report_is_offline_and_keeps_the_failure_examples(tmp_path, monkeypatch):
    page = tmp_path / "results.html"
    monkeypatch.setattr(sys, "argv", ["report", "--html", str(page)])
    report.main()
    text = page.read_text(encoding="utf-8")
    payload = re.search(r'<script[^>]*id="data"[^>]*>(.*?)</script>', text, re.S)
    data = json.loads(payload[1])
    assert len(data["cases"]) == 40
    assert data["cases"][2]["target"] == "Needlewick"
    assert data["cases"][2]["passed"]
    assert not data["cases"][0]["passed"]
    assert sum(case["passed"] for case in data["cases"]) == data["scores"]["ambiguity"]["linked"]["passed"]
    assert not re.search(r'<(?:script|link|img)\b[^>]*(?:src|href)\s*=\s*["\x27]https?:', text, re.I)
    with pytest.raises(SystemExit):
        report.main()


def test_model_text_cannot_close_data_block():
    cases = report.read("senses/cases.json")
    marker = "</script><script>alert(1)</script>"
    cases[0]["linked"]["free"] = marker
    assert marker not in report.html({}, cases)


def test_json_summary_exposes_the_two_cost_bases_without_any_passages(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["report", "--json"])
    report.main()
    summary = json.loads(capsys.readouterr().out)
    assert "cases" not in summary
    cost = summary["efficiency"]["estimated_cost"]
    assert cost["rate_decrease"] > cost["total_decrease"] > 0
    assert summary["changes"] == {"gained": 25, "lost": 0}


def test_repeat_default_run_keeps_the_previous_report(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["report"])
    original = tmp_path / "runs" / "translation-results.html"
    original.parent.mkdir()
    original.write_text("saved annotations", encoding="utf-8")
    report.main()
    assert original.read_text(encoding="utf-8") == "saved annotations"
    result = original.with_name("translation-results-2.html")
    assert result.exists() and result.as_uri() in capsys.readouterr().out

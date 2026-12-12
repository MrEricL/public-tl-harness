from decimal import Decimal
import json
from pathlib import Path

import pytest

from experiments.memory_study_2026_12.efficiency.verify import verify


COUNTS = (
    Path(__file__).resolve().parents[1]
    / "experiments/memory_study_2026_12/efficiency/counts.json"
)


def read_counts():
    return json.loads(COUNTS.read_text(encoding="utf-8"))


def test_anonymous_counts_reproduce_names_only_and_one_call_comparisons():
    report = verify(read_counts())

    first = report["names_only_validation"]
    assert first["paired_terms"] == 234
    assert first["relative_decrease"] == pytest.approx(0.5582, abs=0.00005)
    second = report["names_only_confirmation"]
    assert second["paired_terms"] == 160
    assert second["relative_decrease"] == pytest.approx(0.4374, abs=0.00005)

    retrospective = report["chapter_alone_vs_one_call"]
    assert retrospective["paired_terms"] == 160
    assert retrospective["baseline"] == pytest.approx(0.2924, abs=0.00005)
    assert retrospective["treatment"] == pytest.approx(0.1629, abs=0.00005)

    one_call = report["one_call"]
    assert one_call["difference"] == pytest.approx(-0.0016, abs=0.00005)
    assert one_call["interval"] == pytest.approx((-0.0240, 0.0195), abs=0.00005)


def test_cost_reconstructs_rates_and_full_generation_totals():
    cost = verify(read_counts())["estimated_cost"]
    assert cost["two_call_rate"] == Decimal("0.004797")
    assert cost["one_call_rate"] == Decimal("0.002175")
    assert cost["two_call_total"].quantize(Decimal("0.000001")) == Decimal("0.299627")
    assert cost["one_call_total"].quantize(Decimal("0.000001")) == Decimal("0.173970")


def test_malformed_reading_is_rejected():
    data = read_counts()
    data["names_only_validation"]["groups"][0][0][:2] = [2, 3]
    with pytest.raises(ValueError, match="Invalid modal or valid count"):
        verify(data)

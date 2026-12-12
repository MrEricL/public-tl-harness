import json
from pathlib import Path

import pytest

from experiments.memory_study_2026_12.original.verify import verify


COUNTS = Path(__file__).resolve().parents[1] / "experiments/memory_study_2026_12/original/november.json"


def test_original_counts_reproduce_the_two_reductions():
    report = verify(json.loads(COUNTS.read_text(encoding="utf-8")))
    assert round(report["stage1"]["relative_cut"] * 100) == 59
    assert round(report["stage2"]["relative_cut"] * 100) == 54
    assert report["stage2"]["returns"]["distant"] == dict(
        paired=102, unpaired=5, kept_alone=65, kept_memory=84, gains=23, losses=4)
    assert report["stage1"]["paired_cut_interval"] == [0.4777, 0.7054]


def test_report_rejects_incompatible_coverage():
    data = json.loads(COUNTS.read_text(encoding="utf-8"))
    data["stage2"]["coverage"]["naive"]["valid"] += 1
    with pytest.raises(ValueError, match="Valid counts do not reconcile"):
        verify(data)

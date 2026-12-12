import json

import pytest

from experiments.memory_study_2026_12.pilots.verify import DATA, cost, score


@pytest.fixture
def data():
    return json.loads(DATA.read_text(encoding="utf-8"))


def test_pilot_export_replays_paired_history_and_frontier_readings(data):
    comparisons = data["comparisons"]
    history = comparisons["deepseek_history_vs_one_call"]["DeepSeek Flash"]
    assert score(history) == pytest.approx((0.1060, 0.0967, 344, 120), abs=0.0001)
    astra = comparisons["astra_list"]["Claude Haiku 5.5"]
    assert score(astra) == pytest.approx((0.2113, 0.1043, 337, 119), abs=0.0001)


def test_pilot_cache_estimate_replays_off_peak_rates(data):
    usage = data["deepseek_usage"]
    rates = usage["off_peak_microdollars_per_million_tokens"]
    assert cost(usage["arms"]["all_history"], rates) == pytest.approx((0.158762424, 0.5832702))
    assert cost(usage["arms"]["one_call"], rates) == pytest.approx((0.12283836, 0.1254726))


def test_pilot_verifier_rejects_impossible_modal_count(data):
    astra = data["comparisons"]["astra_list"]["DeepSeek Flash"]
    astra["novel_groups"][0][0] = [2, 3, 1]
    with pytest.raises(ValueError, match="modal count"):
        score(astra)

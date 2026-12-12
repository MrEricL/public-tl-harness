from experiments.memory_study_2026_12.recovery.__main__ import run_benchmark


def test_scripted_recovery_records_only_new_provider_attempts(tmp_path):
    result = run_benchmark(tmp_path, chapter_count=8)

    assert result["chapters"] == result["replay_cache_hits"] == 8
    assert result["checkpoint_chapters"] == 4
    assert result["scripted_attempts"] == 9
    assert result["format_retries"] == 1
    assert result["replay_transport_attempts"] == result["repeated_completed_attempts"] == 0

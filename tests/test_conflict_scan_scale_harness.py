from benchmarks.conflict_scan.scale import self_test


def test_conflict_scan_scale_self_test_finds_seeded_pairs():
    out = self_test()
    assert out["gold"] > 0
    assert out["gold_hit"] == out["gold"]
    assert out["recall"] == 1.0
    assert out["negative_false_positives"] == 0
    assert out["would_be_llm_calls"] == 0

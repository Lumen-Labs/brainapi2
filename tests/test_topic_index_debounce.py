import time

from src.core.saving.topic_index_debounce import (
    flush_topic_index_rebuild,
    reset_topic_index_debounce,
    schedule_topic_index_rebuild,
    topic_index_rebuild_count,
)


def test_twenty_document_burst_rebuilds_a_bounded_number_of_times(monkeypatch):
    monkeypatch.setenv("TOPIC_INDEX_QUIET_SECONDS", "0.05")
    monkeypatch.setenv("TOPIC_INDEX_MAX_DELAY_SECONDS", "0.2")
    brain_id = "topic-burst"
    reset_topic_index_debounce(brain_id)
    index = {"value": 0, "builds": 0}

    def rebuild(_brain_id):
        index["builds"] += 1
        index["value"] = index.get("pending", 0)
        return index["value"]

    for document in range(20):
        index["pending"] = document + 1
        schedule_topic_index_rebuild(brain_id, rebuild)
        time.sleep(0.005)

    time.sleep(0.12)
    flush_topic_index_rebuild(brain_id)
    assert topic_index_rebuild_count(brain_id) <= 3
    assert index["value"] == 20
    reset_topic_index_debounce(brain_id)


def test_flushed_index_matches_a_full_rebuild(monkeypatch):
    monkeypatch.setenv("TOPIC_INDEX_QUIET_SECONDS", "5")
    monkeypatch.setenv("TOPIC_INDEX_MAX_DELAY_SECONDS", "30")
    brain_id = "topic-final"
    reset_topic_index_debounce(brain_id)
    state = {"graph": ["a", "b"], "index": []}

    def rebuild(_brain_id):
        state["index"] = list(state["graph"])
        return len(state["index"])

    state["graph"] = ["a", "b", "c"]
    schedule_topic_index_rebuild(brain_id, rebuild)
    assert state["index"] == []
    flush_topic_index_rebuild(brain_id)
    full = list(state["graph"])
    assert state["index"] == full
    reset_topic_index_debounce(brain_id)

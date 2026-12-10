"""Regression cases for separate publication and valid-time axes."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.constants.data import TextChunk
from src.core.saving import ingest_effects
from src.core.saving.effective_dates import INGEST_REFERENCE
from src.core.saving.validity import chunk_is_valid_at, parse_instant
from src.workers.tasks import ingestion


@pytest.fixture
def ingest_revision(monkeypatch, capsys):
    monkeypatch.setenv("INGEST_EFFECTIVE_DATES_ENABLED", "1")
    monkeypatch.delenv("PROGRESSIVE_INGESTION_ENABLED", raising=False)
    monkeypatch.setattr(ingest_effects, "remember", Mock())
    monkeypatch.setattr(ingestion, "record_terminal", Mock())
    monkeypatch.setattr(ingestion, "_run_ingest_commit_hooks", Mock())
    chunks, tasks = [], {}

    def mark(ids, stamp, brain, *, superseded_by=None, valid_to=None):
        for chunk in chunks:
            if chunk.id in ids:
                chunk.metadata.update(
                    superseded_at=stamp, valid_to=valid_to, superseded_by=superseded_by,
                )

    monkeypatch.setattr(
        ingestion, "data_adapter",
        SimpleNamespace(
            get_text_chunks=lambda **_: (chunks, len(chunks)),
            mark_text_chunks_superseded=mark,
        ),
    )
    monkeypatch.setattr(
        ingestion, "cache_adapter",
        SimpleNamespace(
            get=lambda key, **_: tasks.get(key),
            get_task=lambda key, **_: tasks.get(f"task:{key}"),
            set=lambda key, value, **_: tasks.update({key: value}),
        ),
    )

    def save(payload, text, task_id):
        chunk = TextChunk(id=task_id, text=text, metadata=dict(payload.meta_keys))
        chunks.append(chunk)
        return chunk

    monkeypatch.setattr(ingestion, "_save_source", save)

    def run(text, *, published=None, received="2027-02-01T10:00:00Z", staged=False):
        task_id = str(len(tasks))
        args = {
            "data": {"data_type": "text", "text_data": text},
            "brain_id": "test-brain",
            "source_timestamp": published,
            "meta_keys": {"source_id": "test-policy"},
            "skip_enrichment": True,
            INGEST_REFERENCE: received,
        }
        result = ingestion._ingest_data(
            SimpleNamespace(request=SimpleNamespace(id=task_id)), args, staged=staged,
        )
        return json.loads(tasks[f"task:{task_id}"]), result

    return run, chunks, capsys


@pytest.mark.parametrize(
    ("text", "published", "date", "origin"),
    [
        (
            "Effective on March 1, 2027, the policy sets Tier 2.",
            "2027-02-01", "2027-03-01T00:00:00Z", "extracted",
        ),
        (
            "Corrected policy says Tier 2.",
            "2027-02-01", "2027-02-01T00:00:00Z", "source_timestamp",
        ),
        (
            "Corrected policy says Tier 2.",
            None, "2027-02-01T10:00:00Z", "ingest_fallback",
        ),
    ],
)
def test_newer_correction_can_move_effective_day_back(
    ingest_revision, text, published, date, origin,
):
    run, chunks, _ = ingest_revision
    run("Effective on May 1, 2027, the policy sets Tier 1.",
        published="2027-01-01", received="2027-01-01T10:00:00Z")
    status, _ = run(text, published=published)
    assert status["status"] == "completed"
    assert not status.get("revision_status")
    old, new = chunks
    assert old.metadata["valid_from"] == "2027-05-01T00:00:00Z"
    assert old.metadata["valid_to"] == old.metadata["superseded_at"] == date
    assert old.metadata["superseded_by"] == new.id
    assert new.metadata["valid_from"] == date
    assert new.metadata["valid_at_source"] == origin
    assert chunk_is_valid_at(new, parse_instant(date))
    assert not chunk_is_valid_at(old, parse_instant(date))
    assert not chunk_is_valid_at(old, parse_instant("2027-05-01"))


@pytest.mark.parametrize(
    ("published", "received", "expected"),
    [
        ("2026-12-01", "2027-02-01T10:00:00Z", "skipped_stale"),
        (None, "2026-12-01T10:00:00Z", "skipped_stale"),
        ("2027-01-01", "2027-01-01T10:00:00Z", "skipped_ambiguous"),
    ],
)
def test_skipped_different_revision_is_visible_and_does_not_change_source(
    ingest_revision, published, received, expected,
):
    run, chunks, capsys = ingest_revision
    run("Effective on May 1, 2027, the policy sets Tier 1.",
        published="2027-01-01", received="2027-01-01T10:00:00Z")
    status, staged_result = run("Effective on June 1, 2027, the policy sets Tier 2.",
                                published=published, received=received, staged=True)
    assert status["status"] == "completed"
    assert status["revision_status"] == staged_result == expected
    assert f"revision_status={expected}" in capsys.readouterr().out
    assert len(chunks) == 1
    assert "valid_to" not in chunks[0].metadata


def test_identical_replay_is_not_ambiguous(ingest_revision):
    run, chunks, _ = ingest_revision
    text = "Effective on May 1, 2027, the policy sets Tier 1."
    run(text)
    status, _ = run(text)
    assert status["status"] == "completed"
    assert not status.get("revision_status")
    assert len(chunks) == 1



def test_revisions_received_within_one_second_still_have_order(ingest_revision, monkeypatch):
    from src.core.saving import effective_dates

    run, chunks, _ = ingest_revision
    first = "2027-01-01T10:00:00.001000Z"
    second = "2027-01-01T10:00:00.002000Z"
    monkeypatch.setattr(effective_dates, "utc_now", lambda: parse_instant(first))
    first_args = effective_dates.with_ingest_reference({})
    assert first_args[INGEST_REFERENCE] == first
    monkeypatch.setattr(effective_dates, "utc_now", lambda: parse_instant(second))
    second_args = effective_dates.with_ingest_reference({})
    assert effective_dates.with_ingest_reference(first_args) == first_args
    assert second_args[INGEST_REFERENCE] == second
    run("Effective on May 1, 2027, the policy sets Tier 1.", received=first)
    status, _ = run("Corrected policy says Tier 2.", received=second)
    assert not status.get("revision_status")
    assert len(chunks) == 2
    assert chunks[0].metadata["valid_to"] == "2027-01-01T10:00:00Z"


@pytest.mark.parametrize("delayed_first", [False, True])
def test_undated_correction_preserves_latest_dated_order(ingest_revision, delayed_first):
    run, chunks, _ = ingest_revision
    run("Effective on May 1, 2027, the policy sets Tier 1.",
        published="2027-04-04", received="2027-04-05T00:00:00Z")

    def undated():
        state, _ = run("Corrected policy says Tier 2.", received="2027-04-06T00:00:00Z")
        assert not state.get("revision_status")

    def delayed():
        state, _ = run("Delayed policy says Tier 3.",
                       published="2027-04-03", received="2027-04-07T00:00:00Z")
        assert state["revision_status"] == "skipped_stale"

    operations = (delayed, undated) if delayed_first else (undated, delayed)
    for perform in operations:
        perform()
    assert len(chunks) == 2
    assert chunks[-1].text == "Corrected policy says Tier 2."
    assert chunks[-1].metadata["valid_at_source"] == "ingest_fallback"
    assert "source_timestamp" not in chunks[-1].metadata

    tied, _ = run("Conflicting policy at the earlier publication time.",
                  published="2027-04-04", received="2027-04-08T00:00:00Z")
    assert tied["revision_status"] == "skipped_ambiguous"
    newer, _ = run("Later dated policy says Tier 4.",
                   published="2027-04-05", received="2027-04-09T00:00:00Z")
    assert not newer.get("revision_status")
    assert chunks[-1].text == "Later dated policy says Tier 4."

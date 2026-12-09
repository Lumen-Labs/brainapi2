from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from src.core.saving.effective_dates import (
    INGEST_REFERENCE,
    EffectiveEvidence,
    apply_effective_stamp,
    stamp_dispatch,
)
from src.core.saving.validity import is_valid_at, parse_instant

INGEST = "2026-12-09T12:00:00Z"


def fact(tail, tip, *, description="", source_span=""):
    return SimpleNamespace(
        tail=SimpleNamespace(name=tail),
        tip=SimpleNamespace(name=tip),
        description=description,
        properties={"source_span": source_span},
    )


def stamp(text="", *, metadata=None, source=None, props=None):
    return apply_effective_stamp(
        props,
        source_timestamp=source,
        recorded_at=INGEST,
        extracted=EffectiveEvidence(text, metadata).for_passage(),
    )


@pytest.mark.parametrize(
    ("text", "date", "precision", "certain"),
    [
        ("The rule is effective on 2024-01-03.", "2024-01-03", "day", "2024-01-03"),
        ("The rule takes effect on March 2, 2024.", "2024-03-02", "day", "2024-03-02"),
        ("The rule applies from 2 March 2024.", "2024-03-02", "day", "2024-03-02"),
        ("The rule is effective in March 2024.", "2024-03", "month", "2024-04-01"),
        ("The rule is effective in 2024.", "2024", "year", "2025-01-01"),
        ("The rule is effective in December 2024.", "2024-12", "month", "2025-01-01"),
        ("Ava joined Lumen on 2024-05-04.", "2024-05-04", "day", "2024-05-04"),
        (
            "Effective date: 2024-05-04\nPolicy one.\nPolicy two.",
            "2024-05-04",
            "day",
            "2024-05-04",
        ),
    ],
)
def test_dates_and_certainty_bound(text, date, precision, certain):
    props = stamp(text)
    assert props["valid_at_source"] == "extracted"
    assert props["valid_at"] == date
    assert props["valid_at_precision"] == precision
    assert props["valid_from"][:10] == certain
    assert is_valid_at(props, parse_instant(certain))
    if precision != "day":
        assert not is_valid_at(
            props, parse_instant(date + ("-01" if precision == "month" else "-06-01"))
        )


@pytest.mark.parametrize(
    "text",
    [
        "Published on 2024-05-09; price is $40.",
        "This example takes effect on 2024-05-09.",
        "The rule is not effective on 2024-05-09.",
        "The proposal could take effect on 2024-05-09.",
        "This rule applies from 2024-06-31.",
        "The text references 2023.5 as the version.",
        "The rule is effective tomorrow.",
        "The rule is effective on 2024-05-01 or effective on 2025-06-01.",
    ],
)
def test_refuse_dates_without_safe_evidence(text):
    props = stamp(text)
    assert props["valid_at_source"] == "ingest_fallback"
    assert not is_valid_at(props, parse_instant("2026-12-09T11:59:59Z"))
    assert is_valid_at(props, parse_instant(INGEST))


def test_relative_calendar_and_conflicting_anchors():
    text = "Session date: 2024-03-01\nThe rate applies from yesterday."
    assert stamp(text)["valid_at"] == "2024-02-29"
    assert (
        stamp(
            "The rate is effective next month.",
            metadata={"document_date": "2024-12-22"},
        )["valid_at"]
        == "2025-01"
    )
    assert (
        stamp(text, metadata={"document_date": "2024-03-02"})["valid_at_source"]
        == "ingest_fallback"
    )


def test_choose_one_date_for_each_fact_and_not_a_whole_source():
    text = "Ava joined Lumen on 2024-02-29; Bo joined Mercury on 2025-03-01."
    evidence = EffectiveEvidence(text)
    assert evidence.for_passage() is None
    assert evidence.for_fact(fact("Ava", "Lumen")).value == "2024-02-29"
    assert evidence.for_fact(fact("Bo", "Mercury")).value == "2025-03-01"
    assert evidence.for_fact(fact("Ava", "Mercury")) is None
    assert (
        evidence.for_fact(
            fact("Unmapped", "Edge", source_span="Ava joined Lumen on 2024-02-29")
        ).value
        == "2024-02-29"
    )
    assert (
        evidence.for_fact(
            fact("Unmapped", "Edge", source_span="Ava joined Lumen on 1991-04-01")
        )
        is None
    )


def test_precedence_and_no_ingest_fallback_backdating():
    text = "Policy applies from 2024-05-01."
    props = stamp(
        text,
        props={"valid_at": "2021-08-03", "valid_from": "2022-10-01"},
        source="2023-02-04",
    )
    assert props["valid_at"] == "2021-08-03"
    assert props["valid_at_source"] == "explicit"
    assert props["recorded_at"] == INGEST
    assert stamp(text, source="2023-02-04")["valid_at"] == "2024-05-01"
    assert stamp(text, source="2023-02-04")["valid_at_source"] == "extracted"
    assert (
        stamp(text, props={"valid_from": "2021-08-03"}, source="2023-02-04")[
            "valid_at_source"
        ]
        == "explicit"
    )


@pytest.mark.parametrize(
    ("text", "day"),
    [
        ("Policy takes effect on May 1, 2027.", "2027-05-01"),
        ("Policy is effective on 5 May 2024.", "2024-05-05"),
        ("Policy is effective on may 1, 2027.", "2027-05-01"),
        ("As of May 1, 2027, Policy A applies.", "2027-05-01"),
        ("Effective date: May 1, 2027\nPolicy A applies.", "2027-05-01"),
        (
            "Notice published May 5, 2026, but the rule takes effect on July 2, 2026.",
            "2026-07-02",
        ),
    ],
)
def test_unambiguous_calendar_has_priority_over_source_timestamp(text, day):
    props = stamp(text, source="2026-01-01")
    assert props["valid_at"] == day
    assert props["valid_at_source"] == "extracted"
    assert props["valid_at_precision"] == "day"


@pytest.mark.parametrize(
    "text",
    [
        "The policy may take effect on May 1, 2027.",
        "May this policy take effect on may 1, 2027?",
        "Ava joined Lumen on 5 May 2024.",
        "Published as of May 1, 2027.",
        "Policy is effective in May 2027.",
        "Policy is effective on May 1, 2027 or May 2, 2027.",
        "Policy is effective on May 1, 2027 or on May 2, 2027.",
        "Policy is effective on May 1, 2027 and May 2, 2027.",
        "Policy is effective on May 1, 2027 or effective on June 1, 2027.",
        "Policy is effective tomorrow.",
    ],
)
def test_uncertain_coarse_or_weak_dates_do_not_override_source_timestamp(text):
    props = stamp(text, source="2026-01-01")
    assert props["valid_at"] == "2026-01-01"
    assert props["valid_at_source"] == "source_timestamp"


def test_same_day_fact_prefers_strong_evidence_regardless_of_clause_order():
    text = "Ava joined Lumen on May 1, 2027; Ava and Lumen agreement takes effect on May 1, 2027."
    match = EffectiveEvidence(text).for_fact(fact("Ava", "Lumen"))
    stamped = apply_effective_stamp(
        None, extracted=match, source_timestamp="2027-01-01", recorded_at=INGEST
    )
    assert stamped["valid_at_source"] == "extracted"
    assert stamped["valid_at"] == "2027-05-01"


def test_revision_uses_proven_effective_day_only_when_enabled(monkeypatch):
    from src.workers.tasks.ingestion import _source_revision_time

    text = "Policy is effective on May 1, 2027."
    source = "2026-01-01"
    props = stamp(text, source=source)
    monkeypatch.delenv("INGEST_EFFECTIVE_DATES_ENABLED", raising=False)
    assert _source_revision_time(source, props) == source
    monkeypatch.setenv("INGEST_EFFECTIVE_DATES_ENABLED", "1")
    assert _source_revision_time(source, props) == "2027-05-01T00:00:00Z"
    assert (
        _source_revision_time(
            source, stamp("Policy is effective in May 2027.", source=source)
        )
        == source
    )


def test_dispatch_preserves_internal_reference_and_flag_default(monkeypatch):
    from src.workers.tasks.ingestion import _effective_ingest_started_at

    monkeypatch.delenv("INGEST_EFFECTIVE_DATES_ENABLED", raising=False)
    message = {"payload": {"text": "No date"}}
    assert stamp_dispatch(message) == message
    monkeypatch.setenv("INGEST_EFFECTIVE_DATES_ENABLED", "1")
    with patch(
        "src.core.saving.effective_dates.utc_now", return_value=parse_instant(INGEST)
    ):
        first = stamp_dispatch(message)
    assert first["payload"][INGEST_REFERENCE] == INGEST
    assert stamp_dispatch(first) == first
    assert _effective_ingest_started_at(first["payload"], {}, 0) == INGEST
    assert (
        _effective_ingest_started_at(first["payload"], {INGEST_REFERENCE: 777}, 7)
        == INGEST
    )


def test_progressive_dispatch_payload_reuses_import_reference_across_new_task_ids(
    monkeypatch,
):
    from src.core.saving.ingest_manifest import _dispatch_sections_locked
    from src.workers.tasks import ingestion

    monkeypatch.setenv("INGEST_EFFECTIVE_DATES_ENABLED", "1")
    root, sections = MagicMock(), MagicMock()
    root.find_one.return_value = {
        "group_tracking": "report",
        "skip_enrichment": True,
        "created_at": INGEST,
    }
    sections.count_documents.return_value = 0
    row = {
        "_id": "same-section",
        "title": "Title",
        "url": "https://example.test",
        "text": "No date",
    }
    sections.find_one_and_update.side_effect = [
        {**row, "task_id": "initial"},
        {**row, "task_id": "retry"},
    ]
    with (
        patch("src.core.saving.ingest_manifest.collection", return_value=root),
        patch(
            "src.core.saving.ingest_manifest.sections_collection", return_value=sections
        ),
        patch.object(ingestion.ingest_data, "apply_async") as queue,
    ):
        for _ in range(2):
            assert _dispatch_sections_locked("brain", "import", ["same-section"]) == [
                "same-section"
            ]
    assert [call.kwargs["task_id"] for call in queue.call_args_list] == [
        "initial",
        "retry",
    ]
    assert [
        call.kwargs["args"][0][INGEST_REFERENCE] for call in queue.call_args_list
    ] == [INGEST, INGEST]

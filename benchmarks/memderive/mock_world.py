from __future__ import annotations

from typing import Any

MOCK_SUITE_VERSION = "mock-offline-v1"
MOCK_WORLD_ID = "mock_ops_w0"


def mock_world() -> dict[str, Any]:
    events = [
        {
            "id": "e1",
            "t": "2026-01-10T00:00:00Z",
            "text": "Gazetteer: Ashford is a city in Valoria.",
        },
        {
            "id": "e2",
            "t": "2026-01-12T00:00:00Z",
            "text": "Gazetteer: Norrick is a city in Valoria.",
        },
        {
            "id": "e3",
            "t": "2026-01-15T00:00:00Z",
            "text": "Gazetteer: Pellharbor is a city in Meridia.",
        },
        {
            "id": "e4",
            "t": "2026-01-20T00:00:00Z",
            "text": "HR record: Mira is based in Ashford.",
        },
        {
            "id": "e5",
            "t": "2026-02-01T00:00:00Z",
            "text": "Booking: Pellharbor Inn reserved for Trip-Cedar.",
        },
        {
            "id": "e6",
            "t": "2026-03-01T00:00:00Z",
            "text": "Booking: Norrick Lodge reserved for Trip-Maple.",
        },
        {
            "id": "e7",
            "t": "2026-04-01T00:00:00Z",
            "text": (
                "Mira's 2026 travel record lists Trip-Cedar and Trip-Maple "
                "and no other trips."
            ),
        },
        {
            "id": "e8",
            "t": "2026-07-01T00:00:00Z",
            "text": (
                "Norrick reservation for Trip-Maple canceled. "
                "Pellharbor Quay booked instead."
            ),
        },
        {
            "id": "e9",
            "t": "2026-07-15T00:00:00Z",
            "text": "Notice: Mira's recorded 2026 foreign-trip count is 2.",
        },
        {
            "id": "e10",
            "t": "2026-08-01T00:00:00Z",
            "text": "Chat: Mira is abroad more than at her desk this summer.",
        },
    ]

    support_count = ["e1", "e2", "e3", "e4", "e5", "e6", "e7", "e8"]
    queries = [
        {
            "id": "q_foreign_count",
            "question": (
                "How many of Mira's 2026 business trips go outside her home country?"
            ),
            "as_of": "2026-08-15T00:00:00Z",
            "gold_label": "answerable",
            "gold_answer": 2,
            "gold_type": "number",
            "support": support_count,
            "witnesses": [support_count],
            "family": "set_quantitative",
        },
        {
            "id": "q_maple_dest",
            "question": "Which city is booked for Trip-Maple?",
            "as_of": "2026-08-15T00:00:00Z",
            "gold_label": "answerable",
            "gold_answer": "Pellharbor",
            "gold_type": "entity",
            "aliases": ["Pellharbor Quay"],
            "support": ["e6", "e8"],
            "witnesses": [["e8"]],
            "family": "temporal",
        },
        {
            "id": "q_zog_trips",
            "question": "How many of Mira's 2026 trips go to Zog?",
            "as_of": "2026-08-15T00:00:00Z",
            "gold_label": "justified-zero",
            "gold_answer": 0,
            "gold_type": "number",
            "support": ["e7"],
            "witnesses": [["e7"]],
            "family": "closure",
        },
        {
            "id": "q_unknown_early",
            "question": (
                "How many of Mira's 2026 business trips go outside her home country?"
            ),
            "as_of": "2026-02-15T00:00:00Z",
            "gold_label": "unknown",
            "gold_answer": None,
            "gold_type": "unknown",
            "support": [],
            "witnesses": [],
            "family": "closure",
        },
    ]

    checkpoints = [
        {
            "id": "p40",
            "as_of": "2026-04-02T00:00:00Z",
            "queries": [
                {
                    "id": "q_foreign_count",
                    "gold_label": "answerable",
                    "gold_answer": 1,
                    "gold_type": "number",
                    "support": ["e1", "e2", "e3", "e4", "e5", "e6", "e7"],
                    "witnesses": [["e1", "e2", "e3", "e4", "e5", "e6", "e7"]],
                },
                {
                    "id": "q_maple_dest",
                    "gold_label": "answerable",
                    "gold_answer": "Norrick",
                    "gold_type": "entity",
                    "support": ["e6"],
                    "witnesses": [["e6"]],
                },
            ],
        },
        {
            "id": "p80",
            "as_of": "2026-07-02T00:00:00Z",
            "queries": [
                {
                    "id": "q_foreign_count",
                    "gold_label": "answerable",
                    "gold_answer": 2,
                    "gold_type": "number",
                    "support": support_count,
                    "witnesses": [support_count],
                },
                {
                    "id": "q_maple_dest",
                    "gold_label": "answerable",
                    "gold_answer": "Pellharbor",
                    "gold_type": "entity",
                    "aliases": ["Pellharbor Quay"],
                    "support": ["e6", "e8"],
                    "witnesses": [["e8"]],
                },
            ],
        },
        {
            "id": "p100",
            "as_of": "2026-08-15T00:00:00Z",
            "queries": [
                {
                    "id": "q_foreign_count",
                    "gold_label": "answerable",
                    "gold_answer": 2,
                    "gold_type": "number",
                    "support": support_count + ["e9"],
                    "witnesses": [support_count, ["e9"]],
                },
                {
                    "id": "q_maple_dest",
                    "gold_label": "answerable",
                    "gold_answer": "Pellharbor",
                    "gold_type": "entity",
                    "aliases": ["Pellharbor Quay"],
                    "support": ["e6", "e8"],
                    "witnesses": [["e8"]],
                },
            ],
        },
    ]

    transitions = [
        {
            "query_id": "q_foreign_count",
            "from_checkpoint": "p40",
            "to_checkpoint": "p80",
            "changed": True,
            "kind": "implicit",
            "reason": (
                "e8 changes Trip-Maple destination; no record states the foreign-trip count"
            ),
        },
        {
            "query_id": "q_maple_dest",
            "from_checkpoint": "p40",
            "to_checkpoint": "p80",
            "changed": True,
            "kind": "explicit",
            "reason": "e8 asserts the new destination city of Trip-Maple",
        },
        {
            "query_id": "q_foreign_count",
            "from_checkpoint": "p80",
            "to_checkpoint": "p100",
            "changed": False,
            "kind": None,
            "reason": "gold stays 2; e9 restates the count",
        },
        {
            "query_id": "q_maple_dest",
            "from_checkpoint": "p80",
            "to_checkpoint": "p100",
            "changed": False,
            "kind": None,
            "reason": "destination unchanged after e8",
        },
    ]

    return {
        "suite_version": MOCK_SUITE_VERSION,
        "world_id": MOCK_WORLD_ID,
        "source": "harness-mock",
        "license": "original mock fixture; not DeriveMem release data",
        "events": events,
        "queries": queries,
        "checkpoints": checkpoints,
        "transitions": transitions,
    }


def events_as_of(world: dict[str, Any], as_of: str | None) -> list[dict[str, Any]]:
    events = list(world.get("events") or [])
    if not as_of:
        return events
    return [event for event in events if str(event.get("t") or "") <= as_of]

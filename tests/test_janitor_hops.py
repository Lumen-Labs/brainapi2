from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from src.core.saving.janitor_hops import cap_first_degree, cap_neighbor_list, cap_second_degree


def _node(uuid: str, days_ago: int):
    return SimpleNamespace(
        uuid=uuid,
        last_updated=datetime.now(timezone.utc) - timedelta(days=days_ago),
        properties={},
    )


def test_neighbor_cap_keeps_most_recent():
    old = _node("old", 30)
    mid = _node("mid", 7)
    new = _node("new", 0)
    kept = cap_neighbor_list(
        [old, mid, new],
        limit=2,
        recency_of=lambda node: node.last_updated.timestamp(),
    )
    assert [node.uuid for node in kept] == ["new", "mid"]


def test_first_and_second_degree_caps_are_bounded_as_graph_grows():
    origin = "origin"
    first = [
        ("MADE", _node(f"fd-{i}", days_ago=100 - i)) for i in range(40)
    ]
    capped, uuids = cap_first_degree({origin: first}, limit=5)
    assert len(capped[origin]) == 5
    assert len(uuids) == 5
    second = [("TARGETED", _node(f"sd-{i}", days_ago=i)) for i in range(80)]
    kept_second = cap_second_degree(second, limit=8)
    assert len(kept_second) == 8
    assert kept_second[0][1].uuid == "sd-0"


def test_disabled_cap_keeps_full_neighborhood():
    items = [("MADE", _node(str(i), i)) for i in range(12)]
    capped, uuids = cap_first_degree({"a": items}, limit=0)
    assert len(capped["a"]) == 12
    assert len(uuids) == 12


def test_hop_cap_is_independent_of_node_policy():
    from src.config import config

    assert int(config.janitor_hop_top_k) >= 0
    first = [("MADE", _node(f"fd-{i}", days_ago=i)) for i in range(40)]
    capped, uuids = cap_first_degree({"origin": first}, limit=config.janitor_hop_top_k or 24)
    assert len(capped["origin"]) <= 24
    assert len(uuids) <= 24

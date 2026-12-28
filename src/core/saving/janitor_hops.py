from __future__ import annotations

from datetime import datetime
from typing import Any, Iterable, Sequence


def neighbor_recency_ts(node: Any) -> float:
    value = getattr(node, "last_updated", None)
    if value is None:
        props = getattr(node, "properties", None) or {}
        if isinstance(props, dict):
            value = props.get("last_updated")
        elif isinstance(node, dict):
            value = node.get("last_updated")
    if isinstance(value, datetime):
        return value.timestamp()
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
        except ValueError:
            return 0.0
    return 0.0


def cap_neighbor_list(items: Sequence, *, limit: int, recency_of) -> list:
    if not items:
        return []
    if limit is None or int(limit) <= 0 or len(items) <= int(limit):
        return list(items)
    ranked = sorted(items, key=lambda item: recency_of(item), reverse=True)
    return ranked[: int(limit)]


def cap_first_degree(
    fd_by_origin: dict[str, list],
    *,
    limit: int,
) -> tuple[dict[str, list], set[str]]:
    capped: dict[str, list] = {}
    kept_uuids: set[str] = set()
    for origin, fd_list in (fd_by_origin or {}).items():
        trimmed = cap_neighbor_list(
            fd_list,
            limit=limit,
            recency_of=lambda fd: neighbor_recency_ts(fd[1]),
        )
        capped[origin] = trimmed
        for _pred, node in trimmed:
            uuid = getattr(node, "uuid", None)
            if uuid:
                kept_uuids.add(uuid)
    return capped, kept_uuids


def cap_second_degree(sd_list: Iterable, *, limit: int) -> list:
    return cap_neighbor_list(
        list(sd_list or []),
        limit=limit,
        recency_of=lambda sd: neighbor_recency_ts(sd[1]),
    )

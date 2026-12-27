"""Replay recorded extraction output and compare the graphs it produces."""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

STAGE_NAMES = (
    "queue_wait",
    "scout",
    "architect",
    "janitor",
    "resolve",
    "embed",
    "write",
    "index",
)


@dataclass
class StageSample:
    stage: str
    seconds: float
    tokens: int = 0
    throttles: int = 0


@dataclass
class ReplayReport:
    mode: str
    samples: list[StageSample] = field(default_factory=list)
    graph: dict[str, Any] = field(default_factory=dict)

    def add(self, stage: str, seconds: float, tokens: int = 0, throttles: int = 0) -> None:
        self.samples.append(StageSample(stage, seconds, tokens, throttles))

    def summary(self) -> dict[str, Any]:
        by_stage: dict[str, list[StageSample]] = {name: [] for name in STAGE_NAMES}
        for sample in self.samples:
            by_stage.setdefault(sample.stage, []).append(sample)
        stages = {}
        for name, items in by_stage.items():
            if not items:
                continue
            durations = sorted(item.seconds for item in items)
            stages[name] = {
                "count": len(items),
                "p50": _percentile(durations, 50),
                "p95": _percentile(durations, 95),
                "tokens": sum(item.tokens for item in items),
                "throttles": sum(item.throttles for item in items),
            }
        return {"mode": self.mode, "stages": stages, "graph": self.graph}


def _percentile(ordered: list[float], pct: int) -> float:
    if not ordered:
        return 0.0
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (pct / 100)
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    weight = rank - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


def load_recording(path: str | Path) -> list[dict[str, Any]]:
    payload = json.loads(Path(path).read_text())
    units = payload["units"] if isinstance(payload, dict) else payload
    if not isinstance(units, list):
        raise ValueError("Recording must be a list of extraction units")
    return units


def save_recording(path: str | Path, units: Iterable[dict[str, Any]]) -> None:
    Path(path).write_text(json.dumps({"units": list(units)}, indent=2, sort_keys=True))


def snapshot_graph(nodes: Iterable[dict[str, Any]], edges: Iterable[dict[str, Any]]) -> dict[str, Any]:
    node_rows = []
    for node in nodes:
        data = dict(node)
        node_rows.append(
            {
                "uuid": data.get("uuid"),
                "name": data.get("name"),
                "labels": sorted(str(label) for label in data.get("labels") or []),
                "description": data.get("description") or "",
                "source_chunk_ids": sorted(str(item) for item in data.get("source_chunk_ids") or []),
            }
        )
    edge_rows = []
    for edge in edges:
        data = dict(edge)
        edge_rows.append(
            {
                "uuid": data.get("uuid"),
                "rel_type": data.get("rel_type") or data.get("name"),
                "source_uuid": data.get("source_uuid"),
                "target_uuid": data.get("target_uuid"),
            }
        )
    node_rows.sort(key=lambda row: str(row["uuid"]))
    edge_rows.sort(key=lambda row: str(row["uuid"]))
    return {"nodes": node_rows, "edges": edge_rows}


def graphs_equal(left: dict[str, Any], right: dict[str, Any]) -> bool:
    return left == right


Publisher = Callable[[dict[str, Any], ReplayReport], None]


def replay_units(
    units: list[dict[str, Any]],
    publish: Publisher,
    *,
    mode: str,
    snapshot: Callable[[], dict[str, Any]],
) -> ReplayReport:
    report = ReplayReport(mode=mode)
    for unit in units:
        started = time.perf_counter()
        publish(unit, report)
        report.add("write", time.perf_counter() - started)
    report.graph = snapshot()
    return report


def concurrent_replay_matches_serial(
    units: list[dict[str, Any]],
    publish_factory: Callable[[], tuple[Publisher, Callable[[], dict[str, Any]], Callable[[], None]]],
    *,
    extract: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> tuple[bool, ReplayReport, ReplayReport]:
    from concurrent.futures import ThreadPoolExecutor

    serial_publish, serial_snapshot, serial_cleanup = publish_factory()
    try:
        serial = replay_units(units, serial_publish, mode="serial", snapshot=serial_snapshot)
    finally:
        serial_cleanup()

    extracted = list(units)
    if extract is not None:
        with ThreadPoolExecutor(max_workers=max(1, len(units))) as pool:
            extracted = list(pool.map(extract, units))
    order = {unit.get("unit_id"): index for index, unit in enumerate(units)}
    extracted.sort(key=lambda unit: order.get(unit.get("unit_id"), 0))

    concurrent_publish, concurrent_snapshot, concurrent_cleanup = publish_factory()
    try:
        concurrent = replay_units(
            extracted, concurrent_publish, mode="concurrent", snapshot=concurrent_snapshot
        )
    finally:
        concurrent_cleanup()
    return graphs_equal(serial.graph, concurrent.graph), serial, concurrent


def serial_replay_is_stable(
    units: list[dict[str, Any]],
    publish_factory: Callable[[], tuple[Publisher, Callable[[], dict[str, Any]], Callable[[], None]]],
) -> tuple[bool, ReplayReport, ReplayReport]:
    reports = []
    for _ in range(2):
        publish, snapshot, cleanup = publish_factory()
        try:
            reports.append(replay_units(units, publish, mode="serial", snapshot=snapshot))
        finally:
            cleanup()
    return graphs_equal(reports[0].graph, reports[1].graph), reports[0], reports[1]


def percentile_seconds(values: list[float], pct: int) -> float:
    return _percentile(sorted(values), pct)


def mean_seconds(values: list[float]) -> float:
    return statistics.fmean(values) if values else 0.0

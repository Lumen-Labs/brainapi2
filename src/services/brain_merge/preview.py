"""One comparison algorithm for preview and execution. All mutations are on copies."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from datetime import timedelta
from typing import Any

from src.core.saving.identity import merge_source_chunk_ids
from src.core.saving.validity import (
    close_validity,
    format_instant,
    parse_instant,
    utc_now,
)
from src.services.brain_merge.errors import BrainMergeError

VERSION = 1
PREVIEW_TTL = timedelta(hours=24)

# The remaining properties are editable user data. Never present engine IDs,
# search indexes, validity or verification state as interchangeable knowledge.
_RESERVED = frozenset(
    [
        "uuid",
        "name",
        "labels",
        "description",
        "aliases",
        "node_kind",
        "happened_at",
        "metadata",
        "ingest_task_ids",
        "ingest_task_id",
        "brain_id",
        "source_chunk_id",
        "source_chunk_ids",
        "source_timestamp",
        "source_key",
        "source_text",
        "source_span",
        "source",
        "document",
        "node_ids",
        "name_key",
        "pred_key",
        "rel_type",
        "flow_key",
        "v_id",
        "vector_id",
        "embedding",
        "created_at",
        "updated_at",
        "last_updated",
        "inserted_at",
        "recorded_at",
        "valid_from",
        "valid_to",
        "valid_at",
        "valid_at_precision",
        "valid_at_source",
        "invalid_at",
        "deprecated",
        "superseded_by",
        "superseded_at",
        "retired_reason",
        "verified_by",
        "verified_at",
        "properties",
        "references",
        "verification",
        "verification_state",
    ]
)


def _json(value: Any) -> str:
    def encode(item):
        if hasattr(item, "model_dump"):
            return item.model_dump(mode="json")
        if isinstance(item, set):
            return sorted(item)
        return str(item)

    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, default=encode, separators=(",", ":")
    )


def digest(*values: Any) -> str:
    return hashlib.sha256(_json(values).encode()).hexdigest()


def source_digest(brain, settings, tables: tuple[list, ...]) -> str:
    """Hash the records actually read, independent of order and optional ETags."""
    header = (VERSION, brain.name_key, brain.id, settings)
    return digest(header, [sorted(digest(row) for row in rows) for rows in tables])


def stale() -> BrainMergeError:
    return BrainMergeError(
        "This comparison has changed or expired. Refresh the review before saving.",
        code="BRAIN_MERGE_STALE",
    )


def invalid_choice() -> BrainMergeError:
    return BrainMergeError(
        "A choice does not belong to this comparison.",
        code="BRAIN_MERGE_DECISION",
        status_code=422,
    )


def revision(sources: list[str], expected: str | None = None) -> dict:
    now = utc_now()
    captured = now
    if expected is not None:
        captured = parse_instant(expected.split(".", 1)[0])
        if captured is None or captured > now or now >= captured + PREVIEW_TTL:
            raise stale()
    stamp = format_instant(captured)
    token = f"{stamp}.{digest(VERSION, stamp, sources)}"
    if expected is not None and expected != token:
        raise stale()
    return {
        "version": VERSION,
        "revision": token,
        "captured_at": stamp,
        "expires_at": format_instant(captured + PREVIEW_TTL),
    }


def _date(props):
    for key in ("source_timestamp", "valid_at", "valid_from"):
        instant = parse_instant(props.get(key))
        if instant is not None:
            return format_instant(instant)
    return None


def _current(props):
    return (
        not any(
            props.get(key)
            for key in (
                "invalid_at",
                "valid_to",
                "deprecated",
                "superseded_at",
                "superseded_by",
            )
        )
        and props.get("verification_state") != "rejected"
    )


class Comparison:
    def __init__(self, passages, preferred="a", decisions=None):
        if preferred not in ("a", "b"):
            raise invalid_choice()
        self.preferred = preferred
        self.decisions = dict(decisions or {})
        self.passages = {str(item.id): item.text for item in passages}
        self.differences: list[dict] = []
        self.flags: list[dict] = []
        self.now = format_instant()

    def _candidate(self, item, value, **extra):
        props = item.properties
        chunk_ids = merge_source_chunk_ids(
            props.get("source_chunk_ids"), props.get("source_chunk_id")
        )
        evidence = props.get("source_text") or props.get("source_span")
        if not evidence:
            evidence = next(
                (self.passages.get(key) for key in chunk_ids if self.passages.get(key)), None
            )
        date = _date(props)
        return {
            # Include full evidence in the decision key even when returning an excerpt.
            "id": digest(
                item.brain,
                item.uuid,
                value,
                date,
                evidence,
                extra,
                [(key, self.passages.get(key)) for key in chunk_ids],
            ),
            "source": item.brain,
            "value": value if isinstance(value, str) else _json(value),
            "date": date,
            "passage": str(evidence)[:600] if evidence else None,
            **extra,
        }

    def _choose(self, kind, subject, field, candidates, default, existing, *, owner_id):
        key = digest(VERSION, kind, owner_id, subject, field, candidates)
        row = {
            "id": key,
            "kind": kind,
            "subject": subject,
            "field": field,
            "candidates": candidates,
            "default_choice": default,
            "needs_review": default == "both",
            "existing": existing,
        }
        self.differences.append(row)
        choice = self.decisions.pop(key, None)
        if choice is None:
            if default == "both":
                self.flags.append(row)
            if default == "preferred":
                return next(
                    (c["id"] for c in candidates if c["source"] == self.preferred),
                    candidates[0]["id"],
                )
            return default
        if choice == "both" and kind == "connection":
            return choice
        if choice not in {item["id"] for item in candidates}:
            raise invalid_choice()
        return choice

    def _fields(self, owner, subject, originals):
        if len(originals) < 2:
            return
        values = defaultdict(list)
        for item in originals:
            for field, value in item.properties.items():
                if field in _RESERVED or field.startswith(("_", "verification_")):
                    continue
                if value not in (None, "", [], {}):
                    values[field].append((item, value))
        for field in sorted(values):
            group = values[field]
            if len({_json(value) for _, value in group}) < 2:
                owner.properties[field] = group[0][1]
                continue
            candidates = [self._candidate(item, value) for item, value in group]
            choice = self._choose(
                "field",
                subject,
                field,
                candidates,
                "preferred",
                len({item.brain for item, _ in group}) == 1,
                owner_id=owner.uuid,
            )
            owner.properties[field] = next(
                value
                for (_, value), candidate in zip(group, candidates)
                if candidate["id"] == choice
            )

    def compare(self, crosswalk, nodes, relationships, inputs):
        originals = {(item.brain, item.uuid): item for item in nodes}
        indexed = {node.uuid: node for node in crosswalk.nodes}
        for node in crosswalk.nodes:
            group = [originals[(s["brain"], s["uuid"])] for s in node.sources]
            self._fields(node, node.name, group)

        raw = {(item.brain, item.uuid): item for item in inputs}
        groups = defaultdict(list)
        for rel in relationships:
            subject, target = indexed[rel.source_uuid], indexed[rel.target_uuid]
            group = [raw[(s["brain"], s["uuid"])] for s in rel.sources]
            self._fields(rel, f"{subject.name} · {rel.name} · {target.name}", group)
            if "event" in (subject.entity_type, target.entity_type) or not _current(rel.properties):
                continue
            groups[(rel.source_uuid, rel.name.strip().upper())].append(rel)
        for (subject_id, field), edges in sorted(groups.items()):
            if len({edge.target_uuid for edge in edges}) < 2:
                continue
            self._connections(indexed[subject_id], field, edges, indexed, raw)
        if self.decisions:
            raise invalid_choice()

    def _connections(self, subject, field, edges, indexed, raw):
        by_target = defaultdict(list)
        sources = defaultdict(set)
        for edge in edges:
            by_target[edge.target_uuid].append(edge)
            for ref in edge.sources:
                item = raw[(ref["brain"], ref["uuid"])]
                if _current(item.properties):
                    sources[item.brain].add(edge.target_uuid)
        candidates = []
        for target, related in sorted(by_target.items()):
            inputs = [raw[(ref["brain"], ref["uuid"])] for edge in related for ref in edge.sources]
            live = [item for item in inputs if _current(item.properties)] or inputs
            sample = max(live, key=lambda item: _date(item.properties) or "")
            ids = sorted(edge.uuid for edge in related)
            candidates.append(
                self._candidate(
                    sample,
                    indexed[target].name,
                    relationship_id=ids[0],
                    relationship_ids=ids,
                )
            )
        # One undated alternative makes the entire group ambiguous. Never retire
        # a subset before the user has seen all the options.
        default = "both"
        # Never silently retire links that already coexist in either input.
        existing = any(len(targets) == len(by_target) for targets in sources.values())
        if not existing and all(c["date"] for c in candidates):
            latest_date = max(c["date"] for c in candidates)
            latest = [c for c in candidates if c["date"] == latest_date]
            if len(latest) == 1:
                default = latest[0]["id"]
        selected = self._choose(
            "connection",
            subject.name,
            field,
            candidates,
            default,
            existing,
            owner_id=subject.uuid,
        )
        if selected == "both":
            return
        keep = next(candidate for candidate in candidates if candidate["id"] == selected)
        for edge in edges:
            if edge.uuid in keep["relationship_ids"]:
                continue
            edge.properties = close_validity(
                edge.properties,
                closed_at=keep["date"] if selected == default else self.now,
                superseded_by=keep["relationship_id"],
                reason="merge review",
            )

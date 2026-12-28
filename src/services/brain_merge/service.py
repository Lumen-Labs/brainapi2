from __future__ import annotations

import json
from typing import Any, Callable, Optional
from uuid import uuid4

from src.constants.embeddings import Vector
from src.constants.kg import Node, Predicate
from src.services.brain_lifecycle import (
    BrainNotFoundError,
    validate_brain_id,
)
from src.services.brain_merge.errors import BrainMergeError
from src.services.brain_merge.identity import (
    MergeIdentityError,
    MergeNodeInput,
    MergeRelationshipInput,
    build_node_crosswalk,
    remap_relationships,
)
from src.services.brain_merge.paging import collect_pages
from src.services.brain_merge.vectors import VECTOR_STORES, transfer_vectors

TERMINAL_TASK_STATUSES = {"completed", "failed", "partial_failed", "cancelled"}


class BrainMergeService:
    def __init__(
        self,
        *,
        data,
        graph,
        vectors,
        cache,
        lifecycle,
        embed_texts: Callable,
        page_size: int = 500,
    ) -> None:
        self.data = data
        self.graph = graph
        self.vectors = vectors
        self.cache = cache
        self.lifecycle = lifecycle
        self.embed_texts = embed_texts
        self.page_size = page_size

    def merge(self, brain_a: str, brain_b: str, output_brain_id: str) -> dict[str, Any]:
        brain_a = validate_brain_id(brain_a)
        brain_b = validate_brain_id(brain_b)
        output_brain_id = validate_brain_id(output_brain_id)
        if len({brain_a, brain_b, output_brain_id}) < 3:
            raise BrainMergeError(
                "brain_a, brain_b, and output_brain_id must be three different brains",
                code="BRAIN_MERGE_CONFLICT",
            )
        with self.lifecycle.lock_brains(brain_a, brain_b, output_brain_id):
            return self._merge_locked(brain_a, brain_b, output_brain_id)

    def _merge_locked(self, brain_a: str, brain_b: str, output_brain_id: str) -> dict[str, Any]:
        left = self.data.get_brain(brain_a)
        right = self.data.get_brain(brain_b)
        if left is None:
            raise BrainNotFoundError(f'Brain "{brain_a}" was not found')
        if right is None:
            raise BrainNotFoundError(f'Brain "{brain_b}" was not found')
        if self.data.get_brain(output_brain_id) is not None:
            raise BrainMergeError(
                f'Brain "{output_brain_id}" already exists',
                code="BRAIN_MERGE_CONFLICT",
            )
        left_policy = getattr(left, "ingest_node_policy", None) or "atomic"
        right_policy = getattr(right, "ingest_node_policy", None) or "atomic"
        if left_policy != right_policy:
            raise BrainMergeError(
                "Brains pinned to different ingest node policies cannot be merged",
                code="BRAIN_MERGE_POLICY",
            )
        if self._ingest_running(brain_a) or self._ingest_running(brain_b):
            raise BrainMergeError(
                "An ingest task is still running in one of the source brains",
                code="BRAIN_MERGE_IN_PROGRESS",
            )

        passages_a = self._page(self.data.page_text_chunks, brain_a)
        passages_b = self._page(self.data.page_text_chunks, brain_b)
        observations_a = self._page(self.data.page_observations, brain_a)
        observations_b = self._page(self.data.page_observations, brain_b)
        structured_a = self._page(self.data.page_structured_data, brain_a)
        structured_b = self._page(self.data.page_structured_data, brain_b)
        changelogs_a = self._page(self.data.page_changelogs, brain_a)
        changelogs_b = self._page(self.data.page_changelogs, brain_b)
        passage_map, passages = _copy_records(passages_a, passages_b)
        _, observations = _copy_records(
            observations_a,
            observations_b,
            passage_map=passage_map,
            resource_field="resource_id",
        )
        _, structured = _copy_records(structured_a, structured_b)
        _, changelogs = _copy_records(changelogs_a, changelogs_b)

        graph_nodes_a = self._page(self.graph.page_nodes, brain_a)
        graph_nodes_b = self._page(self.graph.page_nodes, brain_b)
        nodes_a = [_merge_node(node, "a", passage_map) for node in graph_nodes_a]
        nodes_b = [_merge_node(node, "b", passage_map) for node in graph_nodes_b]
        try:
            crosswalk = build_node_crosswalk(nodes_a, nodes_b)
        except MergeIdentityError as exc:
            raise BrainMergeError(str(exc), code="BRAIN_MERGE_CONFLICT") from exc

        raw_relationships = [
            *_relationship_inputs(self._page(self.graph.page_relationships, brain_a), "a"),
            *_relationship_inputs(self._page(self.graph.page_relationships, brain_b), "b"),
        ]
        relationships, conflicts = remap_relationships(
            raw_relationships,
            crosswalk.uuid_map,
            {node.uuid: node.entity_type for node in crosswalk.nodes},
        )

        source_vectors = {
            "a": self._vector_pages(brain_a),
            "b": self._vector_pages(brain_b),
        }
        stored_dimensions = {
            "a": self._dimensions(brain_a, source_vectors["a"]),
            "b": self._dimensions(brain_b, source_vectors["b"]),
        }
        pipeline = getattr(left, "ingest_pipeline_mode", None) or getattr(
            right, "ingest_pipeline_mode", None
        )
        created = self.data.create_brain(output_brain_id, left_policy, pipeline)
        try:
            for passage in passages:
                self.data.save_text_chunk(passage, output_brain_id)
            if observations:
                self.data.save_observations(observations, output_brain_id)
            for item in structured:
                self.data.save_structured_data(item, output_brain_id)
            for change in changelogs:
                self.data.save_kg_changes(change, output_brain_id)
            written_nodes = [_collapsed_node(node) for node in crosswalk.nodes]
            if written_nodes:
                self.graph.add_nodes(written_nodes, output_brain_id)
            by_uuid = {node.uuid: node for node in written_nodes}
            for relationship in relationships:
                subject = by_uuid.get(relationship.source_uuid)
                target = by_uuid.get(relationship.target_uuid)
                if subject is None or target is None:
                    continue
                self.graph.add_relationship(
                    subject,
                    Predicate(
                        uuid=relationship.uuid,
                        name=relationship.name or "RELATED",
                        description=relationship.description or "",
                        flow_key=relationship.flow_key,
                        deprecated=bool(relationship.properties.get("deprecated")),
                        properties=dict(relationship.properties),
                    ),
                    target,
                    output_brain_id,
                )
            transfer = transfer_vectors(
                nodes_a=nodes_a,
                nodes_b=nodes_b,
                uuid_map=crosswalk.uuid_map,
                collapsed_nodes=crosswalk.nodes,
                relationships=relationships,
                passages=passages,
                passage_map=passage_map,
                source_vectors=source_vectors,
                stored_dimensions=stored_dimensions,
                embed_texts=self.embed_texts,
            )
            self._write_vectors(output_brain_id, transfer.vectors)
            self.graph.rebuild_hub_bridge_index(output_brain_id)
            rebuild_topics = getattr(self.graph, "rebuild_topic_index", None)
            if rebuild_topics is not None:
                rebuild_topics(output_brain_id)
        except Exception:
            self.lifecycle.delete_unlocked(output_brain_id)
            raise

        return {
            "output_brain_id": output_brain_id,
            "pat": created.pat,
            "nodes_in": len(nodes_a) + len(nodes_b),
            "relationships_in": len(raw_relationships),
            "passages_in": len(passages_a) + len(passages_b),
            "nodes_out": len(crosswalk.nodes),
            "relationships_out": len(relationships),
            "collapsed": crosswalk.collapses,
            "conflicts": conflicts,
            "near_misses": transfer.near_misses,
            "embedding_action": transfer.action,
        }

    def _page(self, method, brain_id: str) -> list:
        return collect_pages(
            lambda limit, offset: method(brain_id, limit=limit, offset=offset),
            self.page_size,
        )

    def _vector_pages(self, brain_id: str) -> dict[str, list[Vector]]:
        pages: dict[str, list[Vector]] = {}
        for store in VECTOR_STORES:
            pages[store] = collect_pages(
                lambda limit, offset, store=store: self.vectors.page_vectors(
                    store, brain_id, limit=limit, offset=offset
                ),
                self.page_size,
            )
        return pages

    def _dimensions(self, brain_id: str, vectors: dict[str, list[Vector]]) -> dict[str, Optional[int]]:
        dimensions: dict[str, Optional[int]] = {}
        for store in VECTOR_STORES:
            reported = None
            method = getattr(self.vectors, "vector_dimension", None)
            if method is not None:
                reported = method(store, brain_id)
            if reported is None:
                for vector in vectors.get(store) or []:
                    if vector.embeddings:
                        reported = len(list(vector.embeddings))
                        break
            dimensions[store] = reported
        return dimensions

    def _write_vectors(self, brain_id: str, prepared: list) -> None:
        for store in VECTOR_STORES:
            batch = [item for item in prepared if item.store == store]
            if not batch:
                continue
            ids = self.vectors.add_vectors(
                [item.vector for item in batch],
                store,
                brain_id,
            )
            for item, vector_id in zip(batch, ids or []):
                if item.node_uuid:
                    self.graph.update_properties(
                        item.node_uuid,
                        "node",
                        brain_id,
                        {"v_id": vector_id},
                    )
                elif item.relationship_uuid:
                    self.graph.update_properties(
                        item.relationship_uuid,
                        "relationship",
                        brain_id,
                        {"v_id": vector_id},
                    )

    def _ingest_running(self, brain_id: str) -> bool:
        if self.cache is None:
            return False
        keys = self.cache.get_task_keys(brain_id) or []
        for key in keys:
            task_id = str(key).split(":")[-1]
            raw = self.cache.get_task(task_id, brain_id=brain_id)
            if raw is None:
                continue
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8")
            try:
                payload = json.loads(raw) if isinstance(raw, str) else raw
            except json.JSONDecodeError:
                return True
            status = payload.get("status") if isinstance(payload, dict) else None
            if status not in TERMINAL_TASK_STATUSES:
                return True
        return False


def _copy_records(items_a: list, items_b: list, passage_map=None, resource_field: str | None = None):
    seen: set[str] = set()
    mapping: dict[tuple[str, str], str] = {}
    output = []
    for brain, items in (("a", items_a), ("b", items_b)):
        for item in items:
            current = str(item.id)
            new_id = current if current not in seen else str(uuid4())
            seen.add(new_id)
            mapping[(brain, current)] = new_id
            updates = {}
            if new_id != current:
                updates["id"] = new_id
            if resource_field and passage_map is not None:
                resource = str(getattr(item, resource_field))
                mapped = passage_map.get((brain, resource), resource)
                if mapped != resource:
                    updates[resource_field] = mapped
            if updates:
                item = item.model_copy(update=updates)
            output.append(item)
    return mapping, output


def _merge_node(node: Node, brain: str, passage_map: dict[tuple[str, str], str]) -> MergeNodeInput:
    properties = dict(node.properties or {})
    chunk_ids = properties.get("source_chunk_ids")
    if chunk_ids:
        properties["source_chunk_ids"] = [
            passage_map.get((brain, str(item)), str(item)) for item in chunk_ids
        ]
    if properties.get("source_chunk_id"):
        properties["source_chunk_id"] = passage_map.get(
            (brain, str(properties["source_chunk_id"])),
            str(properties["source_chunk_id"]),
        )
    happened = node.happened_at or properties.get("happened_at")
    if happened is not None:
        happened = str(happened)
    return MergeNodeInput(
        brain=brain,
        uuid=node.uuid,
        name=node.name or str(properties.get("name") or ""),
        labels=list(node.labels or []),
        happened_at=happened,
        description=node.description if node.description is not None else properties.get("description"),
        properties=properties,
    )


def _relationship_inputs(rows: list, brain: str) -> list[MergeRelationshipInput]:
    inputs = []
    for row in rows:
        properties = dict(row.get("properties") or {})
        inputs.append(
            MergeRelationshipInput(
                brain=brain,
                uuid=str(row.get("uuid") or ""),
                name=str(row.get("name") or ""),
                source_uuid=str(row.get("source_uuid") or ""),
                target_uuid=str(row.get("target_uuid") or ""),
                description=row.get("description"),
                flow_key=row.get("flow_key"),
                properties=properties,
            )
        )
    return inputs


def _collapsed_node(node) -> Node:
    properties = {
        key: value
        for key, value in (node.properties or {}).items()
        if key not in {"metadata", "polarity", "happened_at", "description", "name", "uuid", "labels"}
    }
    polarity = (node.properties or {}).get("polarity")
    extras = {}
    if polarity in ("positive", "negative", "neutral"):
        extras["polarity"] = polarity
    metadata = (node.properties or {}).get("metadata")
    return Node(
        uuid=node.uuid,
        name=node.name,
        labels=list(node.labels or []),
        description=node.description,
        happened_at=node.happened_at,
        properties=properties,
        metadata=metadata if isinstance(metadata, dict) else None,
        **extras,
    )

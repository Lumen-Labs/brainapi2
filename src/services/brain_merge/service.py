from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any
from uuid import NAMESPACE_URL, uuid4, uuid5

from src.constants.embeddings import Vector
from src.constants.kg import Node, Predicate
from src.core.auth.scopes import VERIFICATION_SCOPE
from src.core.saving.identity import merge_source_chunk_ids
from src.services.brain_lifecycle import (
    BrainNotFoundError,
    validate_brain_id,
)
from src.services.brain_merge.compatibility import validate_source
from src.services.brain_merge.errors import BrainMergeError
from src.services.brain_merge.identity import (
    MergeIdentityError,
    MergeNodeInput,
    MergeRelationshipInput,
    build_node_crosswalk,
    remap_relationships,
)
from src.services.brain_merge.operations import Receipt, busy, status
from src.services.brain_merge.paging import collect_pages
from src.services.brain_merge.preview import (
    VERSION,
    Comparison,
    digest,
    revision,
    source_digest,
)
from src.services.brain_merge.review import initialize_reviews, review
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
        publish_revision: Callable | None = None,
    ) -> None:
        self.data = data
        self.graph = graph
        self.vectors = vectors
        self.cache = cache
        self.lifecycle = lifecycle
        self.embed_texts = embed_texts
        self.page_size = page_size
        self.publish_revision = publish_revision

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

    def _load(self, brain_id, reviewed=True):
        brain = self.data.get_brain(brain_id)
        if brain is None:
            raise BrainNotFoundError(f'Brain "{brain_id}" was not found')
        if self._ingest_running(brain_id):
            raise BrainMergeError(
                "An ingest task is still running in one of the source brains",
                code="BRAIN_MERGE_IN_PROGRESS",
            )
        settings = validate_source(self, brain_id, brain) if reviewed else {}
        records = (
            self._page(self.data.page_text_chunks, brain_id),
            self._page(self.data.page_observations, brain_id),
            self._page(self.data.page_structured_data, brain_id),
            self._page(self.data.page_changelogs, brain_id),
            self._page(self.graph.page_nodes, brain_id),
            self._page(self.graph.page_relationships, brain_id),
        )
        if reviewed:
            if self._ingest_running(brain_id):
                raise busy()
            settings = {**settings, "revision": source_digest(brain, settings, records)}
        return brain, settings, records

    def source(self, brain_id: str) -> dict:
        brain_id = validate_brain_id(brain_id)
        with self.lifecycle.lock_brains(brain_id):
            _, settings, _ = self._load(brain_id)
            return {"version": VERSION, **settings}

    def preview(self, brain_a: str, brain_b: str) -> dict:
        brain_a, brain_b = validate_brain_id(brain_a), validate_brain_id(brain_b)
        if brain_a == brain_b:
            raise BrainMergeError("Select two different sources.", code="BRAIN_MERGE_CONFLICT")
        with self.lifecycle.lock_brains(brain_a, brain_b):
            return self._merge_locked(brain_a, brain_b, None)

    def execute(
        self, *, brain_a, brain_b, output_brain_id, operation_id, revision, preferred, decisions
    ):
        ids = tuple(map(validate_brain_id, (brain_a, brain_b, output_brain_id)))
        if len(set(ids)) != 3:
            raise BrainMergeError("Select three different brain IDs.", code="BRAIN_MERGE_CONFLICT")
        receipt = Receipt(operation_id)
        signature = digest(ids, revision, preferred, decisions)
        with receipt.claim():
            entry = receipt.read()
            if entry:
                if entry["signature"] != signature:
                    raise BrainMergeError(
                        "This operation ID is already in use.", code="BRAIN_MERGE_CONFLICT"
                    )
                entry = receipt.recover(self, entry)
                if entry["status"] == "completed":
                    return receipt.complete(self, entry)
                raise BrainMergeError(
                    "This merge attempt failed. Start a new attempt.", code=entry["code"]
                )
            with self.lifecycle.lock_brains(*ids):
                return self._merge_locked(
                    *ids,
                    expected=revision,
                    preferred=preferred,
                    decisions=decisions,
                    receipt=receipt,
                    signature=signature,
                )

    def status(self, operation_id):
        return status(self, operation_id)

    def review(self, **params):
        return review(self, **params)

    def _merge_locked(
        self,
        brain_a,
        brain_b,
        output_brain_id,
        *,
        expected=None,
        preferred="a",
        decisions=None,
        receipt=None,
        signature=None,
    ):
        reviewed = output_brain_id is None or receipt is not None
        if output_brain_id is not None and self.data.get_brain(output_brain_id) is not None:
            raise BrainMergeError(
                f'Brain "{output_brain_id}" already exists',
                code="BRAIN_MERGE_CONFLICT",
            )
        left, info_a, records_a = self._load(brain_a, reviewed)
        right, info_b, records_b = self._load(brain_b, reviewed)
        left_policy = getattr(left, "ingest_node_policy", None)
        right_policy = getattr(right, "ingest_node_policy", None)
        if left_policy and right_policy and left_policy != right_policy:
            raise BrainMergeError(
                "Brains pinned to different ingest node policies cannot be merged",
                code="BRAIN_MERGE_POLICY",
            )
        if reviewed:
            version = revision([info_a["revision"], info_b["revision"]], expected)
        passages_a, observations_a, structured_a, changelogs_a, graph_nodes_a, rows_a = records_a
        passages_b, observations_b, structured_b, changelogs_b, graph_nodes_b, rows_b = records_b
        passage_map, passages = _copy_records(passages_a, passages_b, stable=reviewed)
        nodes_a = [_merge_node(node, "a", passage_map) for node in graph_nodes_a]
        nodes_b = [_merge_node(node, "b", passage_map) for node in graph_nodes_b]
        try:
            crosswalk = build_node_crosswalk(nodes_a, nodes_b)
        except MergeIdentityError as exc:
            raise BrainMergeError(str(exc), code="BRAIN_MERGE_CONFLICT") from exc

        raw_relationships = [
            *_relationship_inputs(rows_a, "a", passage_map if reviewed else None),
            *_relationship_inputs(rows_b, "b", passage_map if reviewed else None),
        ]
        relationships, conflicts = remap_relationships(
            raw_relationships,
            crosswalk.uuid_map,
            {node.uuid: node.entity_type for node in crosswalk.nodes},
            apply_legacy_dates=not reviewed,
        )
        counts = {
            "nodes_in": len(nodes_a) + len(nodes_b),
            "nodes_out": len(crosswalk.nodes),
            "relationships_in": len(raw_relationships),
            "relationships_out": len(relationships),
            "passages_in": len(passages),
        }
        if reviewed:
            comparison = Comparison(passages, preferred, decisions)
            comparison.compare(crosswalk, [*nodes_a, *nodes_b], relationships, raw_relationships)
            if output_brain_id is None:
                return {**version, **counts, "differences": comparison.differences}
            _remap_fact_ids(passages, (passages_a, passages_b), relationships)

        _, observations = _copy_records(
            observations_a,
            observations_b,
            passage_map=passage_map,
            resource_field="resource_id",
        )
        _, structured = _copy_records(structured_a, structured_b)
        _, changelogs = _copy_records(changelogs_a, changelogs_b)

        source_vectors = {
            "a": self._vector_pages(brain_a),
            "b": self._vector_pages(brain_b),
        }
        stored_dimensions = {
            "a": self._dimensions(brain_a, source_vectors["a"]),
            "b": self._dimensions(brain_b, source_vectors["b"]),
        }
        scopes = list(getattr(left, "pat_scopes", None) or [])
        if reviewed:
            # Standard dashboard creation always grants verification in addition
            # to the implicit brainapi scope, regardless of preference/order.
            scopes = [VERIFICATION_SCOPE]
            current = [self._load(key)[1]["revision"] for key in (brain_a, brain_b)]
            revision(current, expected)
            entry = {"output": output_brain_id, "status": "running", "signature": signature}
            receipt.write(entry)
        created = self.data.create_brain(output_brain_id, scopes)
        try:
            if reviewed:
                entry["generation"] = created.id
                receipt.write(entry)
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
                stored = self.graph.add_nodes(written_nodes, output_brain_id)
                if reviewed and isinstance(stored, list) and len(stored) != len(written_nodes):
                    raise BrainMergeError(
                        "The engine could not save every record.", code="BRAIN_MERGE_UNSUPPORTED"
                    )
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
                include_near_misses=not reviewed,
            )
            self._write_vectors(output_brain_id, transfer.vectors)
            self.graph.rebuild_hub_bridge_index(output_brain_id)
            rebuild_topics = getattr(self.graph, "rebuild_topic_index", None)
            if rebuild_topics is not None:
                rebuild_topics(output_brain_id)
            report = {
                "output_brain_id": output_brain_id,
                **counts,
                "collapsed": crosswalk.collapses,
                "conflicts": conflicts,
                "near_misses": transfer.near_misses,
                "embedding_action": transfer.action,
            }
            if reviewed:
                report.update(version=VERSION, flags=comparison.flags)
                reviews = initialize_reviews(self.graph, output_brain_id, comparison.flags)
                if self.publish_revision:
                    self.publish_revision(output_brain_id)
                receipt.write(
                    {**entry, "status": "completed", "result": report, "reviews": reviews}
                )
        except Exception as error:
            self.lifecycle.delete_unlocked(output_brain_id)
            if reviewed:
                code = error.code if isinstance(error, BrainMergeError) else "BRAIN_MERGE_FAILED"
                receipt.write({**entry, "status": "failed", "code": code})
            raise
        return {**report, "pat": created.pat}

    def _page(self, method, brain_id: str) -> list:
        return collect_pages(
            lambda limit, offset: method(brain_id, limit=limit, offset=offset),
            self.page_size,
        )

    def _vector_pages(self, brain_id: str) -> dict[str, list[Vector]]:
        return {
            store: self.vectors.all_vectors(store, brain_id, self.page_size)
            for store in VECTOR_STORES
        }

    def _dimensions(self, brain_id: str, vectors: dict[str, list[Vector]]) -> dict[str, int | None]:
        dimensions: dict[str, int | None] = {}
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


def _copy_records(
    items_a: list,
    items_b: list,
    passage_map=None,
    resource_field: str | None = None,
    *,
    stable=False,
):
    seen: set[str] = set()
    reserved = {str(item.id) for item in (*items_a, *items_b)} if stable else set()
    mapping: dict[tuple[str, str], str] = {}
    output = []
    for brain, items in (("a", items_a), ("b", items_b)):
        for item in items:
            current = str(item.id)
            new_id = current
            if current in seen:
                if stable:
                    namespace_path = "/".join(("brain-merge", brain, current))
                    new_id = str(uuid5(NAMESPACE_URL, namespace_path))
                    while new_id in seen or new_id in reserved:
                        new_id = str(uuid5(NAMESPACE_URL, new_id))
                else:
                    new_id = str(uuid4())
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
    chunk_ids = merge_source_chunk_ids(properties.get("source_chunk_ids"))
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
        description=node.description
        if node.description is not None
        else properties.get("description"),
        properties=properties,
    )


def _relationship_inputs(rows: list, brain: str, passage_map=None) -> list[MergeRelationshipInput]:
    inputs = []
    for row in rows:
        properties = dict(row.get("properties") or {})
        if passage_map is not None:
            ids = merge_source_chunk_ids(
                properties.get("source_chunk_ids"), properties.pop("source_chunk_id", None)
            )
            if ids:
                properties["source_chunk_ids"] = [passage_map.get((brain, key), key) for key in ids]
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
        if key
        not in {"metadata", "polarity", "happened_at", "description", "name", "uuid", "labels"}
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


def _remap_fact_ids(passages, sources, relationships):
    mapping = {
        (source["brain"], source["uuid"]): edge.uuid
        for edge in relationships
        for source in edge.sources
    }
    for index, passage in enumerate(passages):
        meta = passage.metadata or {}
        side = "a" if index < len(sources[0]) else "b"
        target = mapping.get((side, str(meta.get("fact_id"))))
        if target:
            passages[index] = passage.model_copy(update={"metadata": {**meta, "fact_id": target}})

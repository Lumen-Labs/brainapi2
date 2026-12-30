from __future__ import annotations

import statistics
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from src.constants.embeddings import EMBEDDING_STORES_SIZES, Vector
from src.core.search.catalog_graph import node_embed_text, relationship_embed_text
from src.services.brain_merge.identity import MergeNodeInput, entity_type
from src.utils.similarity.vectors import cosine_similarity

PROBE_SAMPLE = 16
PROBE_MIN_COSINE = 0.9
NEAR_MISS_COSINE = 0.9
ABSTAIN_GAP = 0.02
VECTOR_STORES = ("nodes", "data", "relationships", "triplets")


@dataclass
class PreparedVector:
    store: str
    vector: Vector
    node_uuid: Optional[str] = None
    relationship_uuid: Optional[str] = None


@dataclass
class VectorTransfer:
    action: str
    vectors: list[PreparedVector] = field(default_factory=list)
    near_misses: list[dict[str, Any]] = field(default_factory=list)


def _floats(value: Any) -> list[float]:
    if value is None:
        return []
    if hasattr(value, "embeddings"):
        return list(value.embeddings or [])
    return list(value)


def _embed(embed_texts: Callable, texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    return [_floats(item) for item in embed_texts(texts)]


def _vectors_by_uuid(vectors: list[Vector]) -> dict[str, Vector]:
    indexed: dict[str, Vector] = {}
    for vector in vectors:
        metadata = vector.metadata or {}
        key = str(metadata.get("uuid") or vector.id or "")
        if key:
            indexed[key] = vector
    return indexed


def _observed_dimension(vectors: list[Vector]) -> Optional[int]:
    for vector in vectors:
        if vector.embeddings:
            return len(list(vector.embeddings))
    return None


def _median_probe(
    nodes: list[MergeNodeInput],
    vectors_by_uuid: dict[str, Vector],
    embed_texts: Callable,
) -> Optional[float]:
    sample: list[tuple[MergeNodeInput, Vector]] = []
    for node in sorted(nodes, key=lambda item: item.uuid):
        vector = vectors_by_uuid.get(node.uuid)
        if vector is None or not vector.embeddings:
            continue
        sample.append((node, vector))
        if len(sample) == PROBE_SAMPLE:
            break
    if not sample:
        return None
    fresh = _embed(embed_texts, [node_embed_text(node)[0] for node, _ in sample])
    scores: list[float] = []
    for (_, vector), embedding in zip(sample, fresh):
        stored = list(vector.embeddings or [])
        if not embedding or len(embedding) != len(stored):
            scores.append(0.0)
        else:
            scores.append(float(cosine_similarity(embedding, stored)))
    if not scores:
        return None
    return float(statistics.median(scores))


def _dimensions_mismatch(
    stored_dimensions: dict[str, dict[str, Optional[int]]],
    live_dimensions: dict[str, int],
) -> bool:
    for stores in stored_dimensions.values():
        for store, dimension in stores.items():
            live = live_dimensions.get(store)
            if dimension is not None and live is not None and dimension != live:
                return True
    return False


def _near_misses(
    nodes_a: list[MergeNodeInput],
    nodes_b: list[MergeNodeInput],
    vectors_a: dict[str, Vector],
    vectors_b: dict[str, Vector],
    uuid_map: dict[tuple[str, str], str],
) -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = []
    for left in nodes_a:
        left_vector = vectors_a.get(left.uuid)
        if left_vector is None or not left_vector.embeddings:
            continue
        scored: list[tuple[float, MergeNodeInput]] = []
        left_type = entity_type(left.labels, left.properties)
        for right in nodes_b:
            if uuid_map.get(("a", left.uuid)) == uuid_map.get(("b", right.uuid)):
                continue
            if entity_type(right.labels, right.properties) != left_type:
                continue
            right_vector = vectors_b.get(right.uuid)
            if right_vector is None or not right_vector.embeddings:
                continue
            if len(left_vector.embeddings) != len(right_vector.embeddings):
                continue
            score = float(cosine_similarity(list(left_vector.embeddings), list(right_vector.embeddings)))
            if score >= NEAR_MISS_COSINE:
                scored.append((score, right))
        scored.sort(key=lambda item: (-item[0], item[1].uuid))
        abstain = (
            len(scored) >= 2 and abs(scored[0][0] - scored[1][0]) <= ABSTAIN_GAP
        )
        for score, right in scored:
            pairs.append(
                {
                    "brain_a_uuid": left.uuid,
                    "brain_b_uuid": right.uuid,
                    "name_a": left.name,
                    "name_b": right.name,
                    "cosine": score,
                    "abstain": abstain,
                }
            )
    return pairs


def _copy_metadata(metadata: dict, **updates) -> dict:
    copied = {
        key: value
        for key, value in (metadata or {}).items()
        if key not in {"brain_id", "id", "embeddings", "distance"}
    }
    copied.update(updates)
    return copied


def _new_vector(embeddings: list[float], metadata: dict) -> Vector:
    return Vector(id=str(uuid.uuid4()), embeddings=list(embeddings), metadata=metadata)


def transfer_vectors(
    *,
    nodes_a: list[MergeNodeInput],
    nodes_b: list[MergeNodeInput],
    uuid_map: dict[tuple[str, str], str],
    collapsed_nodes: list,
    relationships: list,
    passages: list,
    passage_map: dict[tuple[str, str], str],
    source_vectors: dict[str, dict[str, list[Vector]]],
    stored_dimensions: dict[str, dict[str, Optional[int]]],
    embed_texts: Callable,
    live_dimensions: Optional[dict[str, int]] = None,
    include_near_misses: bool = True,
) -> VectorTransfer:
    live = dict(live_dimensions or EMBEDDING_STORES_SIZES)
    vectors_a = _vectors_by_uuid(source_vectors.get("a", {}).get("nodes") or [])
    vectors_b = _vectors_by_uuid(source_vectors.get("b", {}).get("nodes") or [])
    median_a = _median_probe(nodes_a, vectors_a, embed_texts)
    median_b = _median_probe(nodes_b, vectors_b, embed_texts)
    reembed = _dimensions_mismatch(stored_dimensions, live) or any(
        median is not None and median < PROBE_MIN_COSINE
        for median in (median_a, median_b)
    )
    # Legacy clients request a full cross-product similarity report. The
    # reviewed workflow matches identities directly, never by vector distance.
    near = _near_misses(nodes_a, nodes_b, vectors_a, vectors_b, uuid_map) if include_near_misses else []
    prepared: list[PreparedVector] = []

    def triplet_metadata(brain: str, metadata: dict) -> dict:
        # A triplet vector has no graph owner of its own. Its source UUID can
        # occur in both brains, so assign a fresh row key and keep both vectors.
        mapped = _copy_metadata(
            metadata,
            uuid=str(uuid.uuid4()),
            node_ids=[
                uuid_map.get((brain, str(item)), str(item))
                for item in (metadata.get("node_ids") or [])
            ],
        )
        if resource := metadata.get("resource_id"):
            mapped["resource_id"] = passage_map.get((brain, str(resource)), resource)
        return mapped

    if reembed:
        node_texts = []
        node_targets = []
        for node in collapsed_nodes:
            text, _ = node_embed_text(node)
            if not str(text or "").strip():
                continue
            node_texts.append(text)
            node_targets.append(node)
        for node, embedding in zip(node_targets, _embed(embed_texts, node_texts)):
            if not embedding:
                continue
            prepared.append(
                PreparedVector(
                    store="nodes",
                    node_uuid=node.uuid,
                    vector=_new_vector(
                        embedding,
                        {
                            "uuid": node.uuid,
                            "name": node.name,
                            "labels": list(node.labels or []),
                        },
                    ),
                )
            )
        rel_texts = []
        rel_targets = []
        for relationship in relationships:
            text = relationship_embed_text(
                relationship.name, relationship.description, relationship.properties
            )
            if not text:
                continue
            rel_texts.append(text)
            rel_targets.append(relationship)
        for relationship, embedding in zip(rel_targets, _embed(embed_texts, rel_texts)):
            if not embedding:
                continue
            prepared.append(
                PreparedVector(
                    store="relationships",
                    relationship_uuid=relationship.uuid,
                    vector=_new_vector(
                        embedding,
                        {
                            "uuid": relationship.uuid,
                            "predicate": relationship.name,
                            "node_ids": [relationship.source_uuid, relationship.target_uuid],
                        },
                    ),
                )
            )
        passage_texts = [passage.text for passage in passages if str(passage.text or "").strip()]
        passage_targets = [passage for passage in passages if str(passage.text or "").strip()]
        for passage, embedding in zip(passage_targets, _embed(embed_texts, passage_texts)):
            if not embedding:
                continue
            prepared.append(
                PreparedVector(
                    store="data",
                    vector=_new_vector(
                        embedding,
                        _copy_metadata(passage.metadata or {}, uuid=passage.id, resource_id=passage.id),
                    ),
                )
            )
        triplet_texts = []
        triplet_meta = []
        for brain in ("a", "b"):
            for vector in source_vectors.get(brain, {}).get("triplets") or []:
                metadata = dict(vector.metadata or {})
                text = metadata.get("description") or metadata.get("text") or metadata.get("predicate")
                if not str(text or "").strip():
                    continue
                triplet_texts.append(str(text))
                triplet_meta.append((brain, metadata))
        for (brain, metadata), embedding in zip(triplet_meta, _embed(embed_texts, triplet_texts)):
            if not embedding:
                continue
            prepared.append(
                PreparedVector(
                    store="triplets",
                    vector=_new_vector(
                        embedding,
                        triplet_metadata(brain, metadata),
                    ),
                )
            )
        return VectorTransfer(action="reembedded", vectors=prepared, near_misses=near)

    originals: dict[tuple[str, str], list[str]] = {}
    for (side, source), target in uuid_map.items():
        originals.setdefault((side, target), []).append(source)
    seen_nodes: set[str] = set()
    for node in collapsed_nodes:
        chosen = None
        for brain in ("a", "b"):
            indexed = vectors_a if brain == "a" else vectors_b
            for source_uuid in originals.get((brain, node.uuid), []):
                vector = indexed.get(source_uuid)
                if vector and vector.embeddings:
                    chosen = vector
                    break
            if chosen is not None:
                break
        if chosen is None or node.uuid in seen_nodes:
            continue
        seen_nodes.add(node.uuid)
        prepared.append(
            PreparedVector(
                store="nodes",
                node_uuid=node.uuid,
                vector=_new_vector(
                    list(chosen.embeddings),
                    _copy_metadata(
                        chosen.metadata or {},
                        uuid=node.uuid,
                        name=node.name,
                        labels=list(node.labels or []),
                    ),
                ),
            )
        )

    rel_index: dict[tuple[str, str], Vector] = {}
    for brain in ("a", "b"):
        for vector in source_vectors.get(brain, {}).get("relationships") or []:
            key = str((vector.metadata or {}).get("uuid") or vector.id or "")
            if key:
                rel_index[(brain, key)] = vector
    seen_rels: set[str] = set()
    for relationship in relationships:
        chosen = None
        for source in relationship.sources:
            vector = rel_index.get((source["brain"], source["uuid"]))
            if vector and vector.embeddings and chosen is None:
                chosen = vector
            if source["brain"] == "a" and vector and vector.embeddings:
                chosen = vector
                break
        if chosen is None or relationship.uuid in seen_rels:
            continue
        seen_rels.add(relationship.uuid)
        prepared.append(
            PreparedVector(
                store="relationships",
                relationship_uuid=relationship.uuid,
                vector=_new_vector(
                    list(chosen.embeddings),
                    _copy_metadata(
                        chosen.metadata or {},
                        uuid=relationship.uuid,
                        predicate=relationship.name,
                        node_ids=[relationship.source_uuid, relationship.target_uuid],
                    ),
                ),
            )
        )

    seen_passages: set[str] = set()
    for brain in ("a", "b"):
        for vector in source_vectors.get(brain, {}).get("data") or []:
            if not vector.embeddings:
                continue
            metadata = vector.metadata or {}
            resource = str(metadata.get("resource_id") or metadata.get("uuid") or vector.id or "")
            new_id = passage_map.get((brain, resource), resource)
            if not new_id or new_id in seen_passages:
                continue
            seen_passages.add(new_id)
            prepared.append(
                PreparedVector(
                    store="data",
                    vector=_new_vector(
                        list(vector.embeddings),
                        # VectorStoreAdapter uses uuid first for its stable row ID.
                        # Both keys must follow a remapped passage on collisions.
                        _copy_metadata(metadata, uuid=new_id, resource_id=new_id),
                    ),
                )
            )

    for brain in ("a", "b"):
        for vector in source_vectors.get(brain, {}).get("triplets") or []:
            if not vector.embeddings:
                continue
            metadata = dict(vector.metadata or {})
            prepared.append(
                PreparedVector(
                    store="triplets",
                    vector=_new_vector(
                        list(vector.embeddings),
                        triplet_metadata(brain, metadata),
                    ),
                )
            )
    return VectorTransfer(action="copied", vectors=prepared, near_misses=near)

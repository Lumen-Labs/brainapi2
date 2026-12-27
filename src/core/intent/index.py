from __future__ import annotations

import logging
from typing import Any
from uuid import uuid4

from src.constants.embeddings import Vector
from src.constants.kg import Node

logger = logging.getLogger("brainapi.intent.index")

INDEX_PENDING = "index_pending"


class FactIndex:
    """Embeds saved facts and finds the stored facts closest in meaning."""

    def __init__(self, embeddings: Any, vectors: Any):
        self._embeddings = embeddings
        self._vectors = vectors
        self._seen: dict[str, Vector | None] = {}

    def embed(self, text: str) -> Vector | None:
        value = (text or "").strip()
        if not value:
            return None
        if value not in self._seen:
            self._seen[value] = self._embed(value)
        vector = self._seen[value]
        return vector.model_copy(update={"id": str(uuid4())}) if vector is not None else None

    def _embed(self, value: str) -> Vector | None:
        try:
            vector = self._embeddings.embed_text(value)
        except Exception as exc:
            logger.warning("Fact embedding failed: %s", type(exc).__name__)
            return None
        return vector if vector is not None and vector.embeddings else None

    def nearest(self, vector: Vector | None, brain_id: str, k: int = 12) -> dict[str, float]:
        if vector is None:
            return {}
        try:
            hits = self._vectors.search_vectors(
                vector.embeddings, brain_id=brain_id, store="relationships", k=k
            )
        except Exception as exc:
            logger.warning("Fact similarity search failed: %s", type(exc).__name__)
            return {}
        found: dict[str, float] = {}
        for hit in hits or []:
            fact_id = str((hit.metadata or {}).get("uuid") or "")
            if not fact_id or hit.distance is None:
                continue
            distance = float(hit.distance)
            found[fact_id] = min(distance, found.get(fact_id, distance))
        return found

    def store(
        self,
        graph: Any,
        *,
        brain_id: str,
        fact_id: str,
        predicate: str,
        text: str,
        subject: Node,
        object_node: Node,
        vector: Vector | None = None,
    ) -> bool:
        vector = vector or self.embed(text)
        ok = vector is not None
        if vector is not None:
            entry = vector.model_copy(
                update={
                    "metadata": {
                        "uuid": fact_id,
                        "node_ids": [subject.uuid, object_node.uuid],
                        "predicate": predicate,
                    }
                }
            )
            ids = self._add(entry, "relationships", brain_id)
            ok = bool(ids)
            if ids:
                self._stamp(graph, fact_id, "relationship", brain_id, {"v_id": ids[0]})
        for node in (subject, object_node):
            ok = self._store_node(graph, node, brain_id) and ok
        self._stamp(graph, fact_id, "relationship", brain_id, {INDEX_PENDING: not ok})
        return ok

    def _store_node(self, graph: Any, node: Node, brain_id: str) -> bool:
        if (node.properties or {}).get("v_id"):
            return True
        vector = self.embed(node.name)
        if vector is None:
            return False
        entry = vector.model_copy(
            update={
                "metadata": {
                    "labels": list(node.labels or []),
                    "name": node.name,
                    "uuid": node.uuid,
                }
            }
        )
        ids = self._add(entry, "nodes", brain_id)
        if not ids:
            return False
        self._stamp(graph, node.uuid, "node", brain_id, {"v_id": ids[0]})
        return True

    def _add(self, vector: Vector, store: str, brain_id: str) -> list[str]:
        try:
            return list(self._vectors.add_vectors([vector], store=store, brain_id=brain_id) or [])
        except Exception as exc:
            logger.warning("Fact vector write failed: %s", type(exc).__name__)
            return []

    @staticmethod
    def _stamp(
        graph: Any, uuid: str, kind: str, brain_id: str, properties: dict[str, Any]
    ) -> None:
        try:
            graph.update_properties(
                uuid,
                kind,
                brain_id=brain_id,
                new_properties=properties,
                properties_to_remove=[],
            )
        except Exception as exc:
            logger.warning("Fact index marker failed: %s", type(exc).__name__)


def default_index() -> FactIndex:
    from src.core import instances

    return FactIndex(instances.embeddings_adapter, instances.vector_store_adapter)

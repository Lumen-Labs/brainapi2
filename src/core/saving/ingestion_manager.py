"""
File: /ingestion_manager.py
Project: saving
Created Date: Sunday January 18th 2026
Author: Christian Nonis <alch.infoemail@gmail.com>
-----
Last Modified: Sunday January 18th 2026 4:04:33 pm
Modified By: Christian Nonis <alch.infoemail@gmail.com>
-----
"""

from src.adapters.embeddings import EmbeddingsAdapter, VectorStoreAdapter
from src.adapters.graph import GraphAdapter
from src.constants.agents import ArchitectAgentRelationship
from src.constants.embeddings import Vector
from src.core.agents.scout_agent import ScoutEntity
from src.core.saving.identity import (
    stable_flow_key,
    stable_node_id,
    stable_relationship_id,
    stable_uuid,
)
from src.core.saving.source_revision_lock import source_revision_checkpoint
from src.core.search.catalog_graph import node_embed_text, relationship_embed_text

__all__ = [
    "IngestionManager",
    "stable_flow_key",
    "stable_node_id",
    "stable_relationship_id",
    "stable_uuid",
]


class IngestionManager:
    def __init__(
        self,
        embeddings_adapter: EmbeddingsAdapter,
        vector_store_adapter: VectorStoreAdapter,
        graph_adapter: GraphAdapter,
    ):
        """
        Initialize the ingestion manager with adapter instances and prepare internal caches.

        Parameters:
            embeddings_adapter (EmbeddingsAdapter): Adapter used to produce vector embeddings from text.
            vector_store_adapter (VectorStoreAdapter): Adapter used to persist vectors and return vector IDs.
            graph_adapter (GraphAdapter): Adapter used to interact with the knowledge graph.

        Detailed behavior:
            Stores the provided adapters on the instance and initializes `resolved_cache` and `metadata` as empty dictionaries for tracking processed entities and their metadata.
        """
        self.embeddings = embeddings_adapter
        self.vector_store = vector_store_adapter
        self.kg = graph_adapter
        self.resolved_cache = {}
        self.metadata = {}
        self._text_embed_cache: dict[str, list[float]] = {}

    def _embed_text_cached(self, text: str) -> Vector:
        cached = self._text_embed_cache.get(text)
        if cached is not None:
            return Vector(id="", embeddings=list(cached), metadata={})
        vector = self.embeddings.embed_text(text)
        if vector.embeddings:
            self._text_embed_cache[text] = list(vector.embeddings)
        return vector

    def prefetch_embeddings(self, texts: list[str]) -> None:
        unique = []
        seen = set()
        for text in texts:
            key = (text or "").strip()
            if not key or key in seen or key in self._text_embed_cache:
                continue
            seen.add(key)
            unique.append(key)
        if not unique:
            return
        embed_texts = getattr(self.embeddings, "embed_texts", None)
        if not callable(embed_texts):
            for text in unique:
                self._embed_text_cached(text)
            return
        vectors = embed_texts(unique)
        for text, vector in zip(unique, vectors):
            if vector and vector.embeddings:
                self._text_embed_cache[text] = list(vector.embeddings)

    def store_vectors(self, vectors: list[Vector], store: str, brain_id: str) -> list[str]:
        if not vectors:
            return []
        return self.vector_store.add_vectors(vectors, store=store, brain_id=brain_id)

    def embed_node_vector(self, node_data: ScoutEntity) -> Vector | None:
        text, cache_key = node_embed_text(node_data)
        if cache_key in self.resolved_cache:
            return None

        v_sub = self._embed_text_cached(text)
        labels = [node_data.type]
        extra = (node_data.properties or {}).get("catalog_labels") or []
        for item in extra:
            label = str(item).strip()
            if label and label not in labels:
                labels.append(label)
        v_sub.metadata = {
            "labels": labels,
            "name": node_data.name,
            "uuid": node_data.uuid,
        }
        task_ids = (node_data.properties or {}).get("ingest_task_ids")
        if task_ids:
            v_sub.metadata["ingest_task_ids"] = list(task_ids)
        if not v_sub.embeddings:
            print("[ ! ]Node not embedded:", node_data)
            return None
        v_sub.id = f"node:{node_data.uuid}"
        return v_sub

    def embed_rel_vector(self, rel_data: ArchitectAgentRelationship) -> Vector | None:
        if not isinstance(rel_data, ArchitectAgentRelationship):
            raise TypeError(
                f"Expected ArchitectAgentRelationship, got {type(rel_data)}"
            )
        text_to_embed = relationship_embed_text(
            rel_data.name, rel_data.description, rel_data.properties
        )
        if not text_to_embed:
            return None
        v_rel = self._embed_text_cached(text_to_embed)
        v_rel.metadata = {
            **(self.metadata or {}),
            "uuid": rel_data.uuid,
            "node_ids": [rel_data.tail.uuid, rel_data.tip.uuid],
            "predicate": rel_data.name,
        }
        if getattr(rel_data, "amount", None) is not None:
            v_rel.metadata["amount"] = rel_data.amount
        task_ids = (rel_data.properties or {}).get("ingest_task_ids")
        if task_ids:
            v_rel.metadata["ingest_task_ids"] = list(task_ids)
        if not v_rel.embeddings:
            print("[ ! ]Relationship not embedded:", rel_data)
            return None
        v_rel.id = f"rel:{rel_data.uuid}"
        return v_rel

    def persist_vector(self, vector: Vector, store: str, brain_id, owner=None):
        source_revision_checkpoint()
        v_ids = self.vector_store.add_vectors(
            [vector], store=store, brain_id=brain_id
        )
        vid = v_ids[0] if v_ids else vector.id
        if owner is not None:
            owner.properties = {
                **(getattr(owner, "properties", None) or {}),
                "v_id": vid,
            }
            if store == "nodes":
                _text, cache_key = node_embed_text(owner)
                self.resolved_cache[cache_key] = vid
        return vid

    def process_node_vectors(self, node_data: ScoutEntity, brain_id):
        """
        Process and store an embedding for the given node and cache its vector id.

        If the node's name is already resolved in the manager cache, returns immediately.
        Otherwise embeds the node's name, attaches labels/name/uuid metadata to the embedding,
        stores the resulting vector in the "nodes" vector store under the provided brain, and
        updates the node's properties and the manager's resolved cache with the new vector id.

        Parameters:
            node_data (ScoutEntity): Node object whose name will be embedded and whose properties may be updated.
            brain_id: Identifier of the brain/namespace to use when storing vectors.

        Returns:
            The node's UUID.
        """
        vector = self.embed_node_vector(node_data)
        if vector is not None:
            self.persist_vector(vector, "nodes", brain_id, owner=node_data)
        return node_data.uuid

    def process_rel_vectors(self, rel_data: ArchitectAgentRelationship, brain_id):
        """
        Embed a relationship's description and store the resulting vector in the relationships vector store.

        If the relationship has a non-empty description, the description text is embedded and the resulting vector (with metadata including UUID, related node IDs, and predicate) is added to the "relationships" vector store using the provided brain_id. On success the relationship's properties are updated with the stored vector ID.

        Parameters:
            rel_data (ArchitectAgentRelationship): Relationship object whose description will be embedded.
            brain_id: Identifier for the brain/context to use when storing the vector.

        Returns:
            tuple: (relationship UUID, vector ID string if a vector was stored, otherwise None)

        Raises:
            TypeError: If rel_data is not an instance of ArchitectAgentRelationship.

        Side effects:
            Updates rel_data.properties['v_id'] when a vector is stored and calls the vector store adapter to persist the embedding.
        """
        vector = self.embed_rel_vector(rel_data)
        if vector is not None:
            self.persist_vector(vector, "relationships", brain_id, owner=rel_data)
        return rel_data.uuid, (
            rel_data.properties.get("v_id") if rel_data.properties else None
        )
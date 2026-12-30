"""
File: /client.py
Created Date: Saturday October 25th 2025
Author: Christian Nonis <alch.infoemail@gmail.com>
-----
Last Modified: Wednesday May 20th 2026 8:41:53 pm
Modified By: Christian Nonis <alch.infoemail@gmail.com>
-----
"""

import os
from datetime import datetime
from typing import Any, List, Optional, Tuple
from bson import ObjectId
from pymongo import MongoClient as PyMongoClient, ReturnDocument
from pymongo.database import Database
from pymongo.collection import Collection
from pymongo.errors import DuplicateKeyError
from src.adapters.interfaces.data import DataClient, SearchResult
from src.config import config
from src.constants.conflicts import FactConflict, conflict_from_document, conflict_to_document
from src.constants.data import Brain, KGChanges, Observation, StructuredData, TextChunk

from src.lib.brain_credentials import PURPOSE, protected_pat, recover_pat
from src.utils.credential_cipher import CredentialCipher

IMPORTS_COLLECTION = "brain_imports"


class MongoClient(DataClient):
    """
    Mongo client.
    """

    def __init__(self):
        self._ingest_group_ready: set[str] = set()
        self._conflicts_ready: set[str] = set()
        self._text_chunk_ready: set[str] = set()
        timeout_ms = int(os.getenv("MONGO_SERVER_SELECTION_TIMEOUT_MS", "5000"))
        if (
            hasattr(config.mongo, "connection_string")
            and config.mongo.connection_string
        ):
            self.client = PyMongoClient(
                config.mongo.connection_string,
                serverSelectionTimeoutMS=timeout_ms,
                connectTimeoutMS=timeout_ms,
            )
        else:
            self.client = PyMongoClient(
                config.mongo.host,
                config.mongo.port,
                username=config.mongo.username,
                password=config.mongo.password,
                authSource="admin",
                serverSelectionTimeoutMS=timeout_ms,
                connectTimeoutMS=timeout_ms,
            )

    def get_database(self, database: str = "default") -> Database:
        return self.client[database]

    def get_collection(self, collection: str, database: str = "default") -> Collection:
        return self.get_database(database)[collection]

    def _ensure_text_chunk_indexes(self, brain_id: str) -> None:
        """Create document-chunk lookup indexes for one brain."""
        ready = getattr(self, "_text_chunk_ready", None)
        if ready is None:
            ready = set()
            self._text_chunk_ready = ready
        if brain_id in ready:
            return
        collection = self.get_collection("text_chunks", database=brain_id)
        collection.create_index("metadata.source_key", name="text_chunk_source_key")
        collection.create_index(
            "metadata.document_key", name="text_chunk_document_key"
        )
        collection.create_index(
            [("metadata.document_key", 1), ("metadata.chunk_index", 1)],
            name="text_chunk_document_chunk",
        )
        ready.add(brain_id)

    def save_text_chunk(self, text_chunk: TextChunk, brain_id: str) -> TextChunk:
        self._ensure_text_chunk_indexes(brain_id)
        collection = self.get_collection("text_chunks", database=brain_id)
        collection.insert_one(text_chunk.model_dump(mode="json"))
        return text_chunk

    def mark_text_chunks_superseded(
        self,
        ids: List[str],
        superseded_at: str,
        brain_id: str,
        superseded_by: str | None = None,
        valid_to: str | None = None,
    ) -> None:
        if not ids:
            return
        patch: dict[str, Any] = {"metadata.superseded_at": superseded_at}
        if valid_to:
            patch["metadata.valid_to"] = valid_to
        if superseded_by:
            patch["metadata.superseded_by"] = superseded_by
        collection = self.get_collection("text_chunks", database=brain_id)
        collection.update_many(
            {"id": {"$in": list(ids)}},
            {"$set": patch},
        )

    def reopen_text_chunks(self, ids: List[str], brain_id: str) -> None:
        if not ids:
            return
        self.get_collection("text_chunks", database=brain_id).update_many(
            {"id": {"$in": list(ids)}},
            {"$unset": {
                "metadata.superseded_at": "", "metadata.valid_to": "", "metadata.superseded_by": "",
            }},
        )

    def fill_text_chunk_validity(
        self, chunk_id: str, brain_id: str, patch: dict[str, Any]
    ) -> None:
        if not chunk_id or not patch:
            return
        set_expr: dict[str, Any] = {}
        for key, value in patch.items():
            set_expr[f"metadata.{key}"] = {"$ifNull": [f"$metadata.{key}", value]}
        collection = self.get_collection("text_chunks", database=brain_id)
        collection.update_one({"id": chunk_id}, [{"$set": set_expr}])

    def delete_text_chunks(self, ids: List[str], brain_id: str) -> None:
        if not ids:
            return
        self.get_collection("text_chunks", database=brain_id).delete_many(
            {"id": {"$in": list(ids)}}
        )

    def set_text_chunk_task_ids(
        self, chunk_id: str, task_ids: List[str], brain_id: str
    ) -> None:
        self.get_collection("text_chunks", database=brain_id).update_one(
            {"id": chunk_id},
            {"$set": {"metadata.ingest_task_ids": list(task_ids)}},
        )

    def delete_observations(
        self, ids: List[str], brain_id: str, resource_ids: Optional[List[str]] = None
    ) -> None:
        clauses: list[dict] = []
        if ids:
            clauses.append({"id": {"$in": list(ids)}})
        if resource_ids:
            clauses.append({"resource_id": {"$in": list(resource_ids)}})
        if not clauses:
            return
        self.get_collection("observations", database=brain_id).delete_many(
            {"$or": clauses}
        )

    def delete_structured_data(self, structured_id: str, brain_id: str) -> None:
        if not structured_id:
            return
        self.get_collection("structured_data", database=brain_id).delete_one(
            {"id": structured_id}
        )

    def save_observations(
        self, observations: List[Observation], brain_id: str
    ) -> List[Observation]:
        collection = self.get_collection("observations", database=brain_id)
        collection.insert_many([o.model_dump(mode="json") for o in observations])
        return observations

    def search(
        self, text: str, brain_id: str, collection: str = "*", limit: int = 10
    ) -> SearchResult:
        chunks_collection = self.get_collection(collection, database=brain_id)
        observations_collection = self.get_collection("observations", database=brain_id)

        text_chunks_results = chunks_collection.find(
            {"text": {"$regex": text, "$options": "i"}}
        )
        text_chunks = [
            TextChunk(
                id=result["_id"],
                text=result["text"],
                metadata=result.get("metadata", None),
            )
            for result in text_chunks_results
        ]
        observations = observations_collection.find(
            {"resource_id": {"$in": [text_chunk.id for text_chunk in text_chunks]}}
        )
        observations = [
            Observation(
                id=result["id"],
                text=result["text"],
                metadata=result.get("metadata", None),
                resource_id=result["resource_id"],
            )
            for result in observations
        ]

        return SearchResult(text_chunks=text_chunks, observations=observations)

    def get_text_chunks_by_ids(
        self, ids: List[str], with_observations: bool = False, brain_id: str = "default"
    ) -> List[TextChunk]:
        chunks_collection = self.get_collection("text_chunks", database=brain_id)
        text_chunks = chunks_collection.find({"id": {"$in": ids}})

        if with_observations:
            observations_collection = self.get_collection(
                "observations", database=brain_id
            )
            observations = observations_collection.find({"resource_id": {"$in": ids}})

        return (
            [
                TextChunk(
                    id=result["id"],
                    text=result["text"],
                    metadata=result.get("metadata", None),
                    inserted_at=result["inserted_at"],
                )
                for result in text_chunks
            ],
            (
                [
                    Observation(
                        id=result["id"],
                        text=result["text"],
                        metadata=result.get("metadata", None),
                        resource_id=result["resource_id"],
                        inserted_at=result["inserted_at"],
                    )
                    for result in observations
                ]
                if with_observations
                else []
            ),
        )

    def save_structured_data(
        self, structured_data: StructuredData, brain_id: str
    ) -> StructuredData:
        collection = self.get_collection("structured_data", database=brain_id)
        collection.insert_one(structured_data.model_dump(mode="json"))
        return structured_data

    @staticmethod
    def _brain_from_mongo_doc(result) -> Brain | None:
        if not result:
            return None
        payload = dict(result)
        payload["id"] = str(result.get("_id") or result.get("id") or "")
        payload.pop("_id", None)
        pat = recover_pat(
            CredentialCipher(PURPOSE), payload["id"], payload["name_key"], payload,
            payload.get("pat_digest"),
        )
        brain = Brain.model_validate({**payload, "pat": ""})
        brain.pat = pat
        return brain

    def create_brain(self, name_key: str, pat_scopes: list[str] | None = None) -> Brain:
        collection = self.get_collection("brains", config.mongo.system_database)
        brain = Brain(name_key=name_key, pat_scopes=list(pat_scopes or []))
        object_id = ObjectId()
        brain.id = str(object_id)
        collection.insert_one(
            {
                "_id": object_id,
                **brain.model_dump(mode="json", exclude={"id", "pat"}),
                **protected_pat(
                    CredentialCipher(PURPOSE), brain.id, name_key, brain.pat
                ),
            }
        )
        return brain

    def get_brain(self, name_key: str) -> Brain:
        collection = self.get_collection("brains", config.mongo.system_database)
        result = collection.find_one({"name_key": name_key})
        return self._brain_from_mongo_doc(result)

    def _brains_collection_indexed(self) -> Collection:
        collection = self.get_collection("brains", config.mongo.system_database)
        if not getattr(self, "_brain_indexes_ready", False):
            collection.create_index("pat_digest")
            collection.create_index("name_key")
            self._brain_indexes_ready = True
        return collection

    def get_brain_by_pat(self, pat: str) -> Brain | None:
        if not pat:
            return None
        collection = self._brains_collection_indexed()
        digest = CredentialCipher(PURPOSE).fingerprint(pat)
        result = collection.find_one({"pat_digest": digest})
        if not result:
            return None
        return self._brain_from_mongo_doc(result)

    def update_brain_pat(self, name_key: str, pat: str) -> Brain | None:
        collection = self._brains_collection_indexed()
        current = collection.find_one({"name_key": name_key})
        if not current:
            return None
        # Authenticate the old record before replacing it, including on a misconfigured host.
        brain = self._brain_from_mongo_doc(current)
        replacement = protected_pat(CredentialCipher(PURPOSE), brain.id, name_key, pat)
        result = collection.find_one_and_update(
            {
                "_id": current["_id"],
                "name_key": name_key,
                "pat_digest": current["pat_digest"],
            },
            {"$set": replacement},
            return_document=ReturnDocument.AFTER,
        )
        if not result:
            return None
        return self._brain_from_mongo_doc(result)

    def ping(self) -> None:
        self.client.admin.command("ping")

    def get_brains_list(self) -> List[Brain]:
        collection = self.get_collection("brains", config.mongo.system_database)
        result = collection.find()
        imports = self.get_collection(IMPORTS_COLLECTION, config.mongo.system_database)
        importing = {row["_id"] for row in imports.find({}, {"_id": 1})}
        return [
            brain
            for brain in (self._brain_from_mongo_doc(row) for row in result)
            if brain is not None and brain.name_key not in importing
        ]

    def update_brain_settings(
        self, name_key: str, *, conflict_detect: str
    ) -> Brain:
        from pymongo import ReturnDocument

        from src.constants.conflicts import parse_conflict_detect_mode

        mode = parse_conflict_detect_mode(conflict_detect)
        collection = self.get_collection("brains", config.mongo.system_database)
        result = collection.find_one_and_update(
            {"name_key": name_key},
            {"$set": {"conflict_detect": mode}},
            return_document=ReturnDocument.AFTER,
        )
        brain = self._brain_from_mongo_doc(result)
        if brain is None:
            raise KeyError(name_key)
        return brain

    def set_brain_enabled_plugins(
        self, name_key: str, plugins: List[str]
    ) -> Brain | None:
        collection = self.get_collection("brains", config.mongo.system_database)
        result = collection.find_one_and_update(
            {"name_key": name_key},
            {"$set": {"enabled_plugins": list(plugins)}},
            return_document=ReturnDocument.AFTER,
        )
        return self._brain_from_mongo_doc(result)

    def set_conflict_keys_backfill(
        self, name_key: str, *, status: str
    ) -> Brain:
        from pymongo import ReturnDocument

        from src.constants.conflicts import parse_conflict_keys_backfill

        marker = parse_conflict_keys_backfill(status)
        collection = self.get_collection("brains", config.mongo.system_database)
        result = collection.find_one_and_update(
            {"name_key": name_key},
            {"$set": {"conflict_keys_backfill": marker}},
            return_document=ReturnDocument.AFTER,
        )
        brain = self._brain_from_mongo_doc(result)
        if brain is None:
            raise KeyError(name_key)
        return brain

    def clear_brain_data(self, brain_id: str) -> None:
        protected = {
            "admin",
            "config",
            "local",
            config.mongo.system_database,
        }
        if brain_id in protected:
            raise ValueError(f'Refusing to clear protected Mongo database "{brain_id}"')
        self.client.drop_database(brain_id)

    def delete_brain_registry(self, brain_id: str) -> bool:
        collection = self.get_collection("brains", config.mongo.system_database)
        result = collection.delete_one({"name_key": brain_id})
        return result.deleted_count > 0

    def save_kg_changes(self, kg_changes: KGChanges, brain_id: str) -> KGChanges:
        collection = self.get_collection("kg_changes", database=brain_id)
        collection.insert_one(kg_changes.model_dump(mode="json"))
        return kg_changes

    def get_structured_data_by_id(self, id: str, brain_id: str) -> StructuredData:
        collection = self.get_collection("structured_data", database=brain_id)
        result = collection.find_one({"id": id})
        if not result:
            return None
        return StructuredData(
            id=result["id"],
            data=result["data"],
            types=result["types"],
            metadata=result.get("metadata", None),
            inserted_at=result.get("inserted_at", None),
        )

    def get_structured_data_list(
        self,
        brain_id: str,
        limit: int = 10,
        skip: int = 0,
        types: list[str] = None,
        query_text: str = None,
    ) -> Tuple[list[StructuredData], int]:
        collection = self.get_collection("structured_data", database=brain_id)
        query = {}
        if types:
            query["types"] = {"$in": types}

        if query_text:
            query["$or"] = [
                {"data": {"$regex": query_text, "$options": "i"}},
                {"types": {"$regex": query_text, "$options": "i"}},
                {"metadata": {"$regex": query_text, "$options": "i"}},
            ]

        results = collection.find(query).skip(skip).limit(limit)
        total = collection.count_documents(query)
        return (
            [
                StructuredData(
                    id=result["id"],
                    data=result["data"],
                    types=result["types"],
                    metadata=result.get("metadata", None),
                    inserted_at=result.get("inserted_at", None),
                )
                for result in results
            ],
            total,
        )

    def get_text_chunks(
        self,
        brain_id: str,
        limit: int = 10,
        skip: int = 0,
        query_text: str = None,
        metadata_eq: dict[str, str] | None = None,
        order: str = "desc",
    ) -> Tuple[List[TextChunk], int]:
        self._ensure_text_chunk_indexes(brain_id)
        collection = self.get_collection("text_chunks", database=brain_id)
        query = {}

        if query_text:
            query["$or"] = [
                {"text": {"$regex": query_text, "$options": "i"}},
                {"metadata": {"$regex": query_text, "$options": "i"}},
            ]
        if metadata_eq:
            for key, value in metadata_eq.items():
                query[f"metadata.{key}"] = value

        sort_direction = 1 if order == "asc" else -1
        results = list(
            collection.find(query)
            .sort("inserted_at", sort_direction)
            .skip(skip)
            .limit(limit)
        )
        total = collection.count_documents(query)
        return (
            [TextChunk(**{k: v for k, v in r.items() if k != "_id"}) for r in results],
            total,
        )

    def find_text_chunks(
        self,
        brain_id: str,
        limit: int = 10,
        query_text: str = None,
        metadata_eq: dict[str, str] | None = None,
    ) -> List[TextChunk]:
        """Return matching chunks without counting the full result set."""
        self._ensure_text_chunk_indexes(brain_id)
        collection = self.get_collection("text_chunks", database=brain_id)
        query = {}
        if query_text:
            query["$or"] = [
                {"text": {"$regex": query_text, "$options": "i"}},
                {"metadata": {"$regex": query_text, "$options": "i"}},
            ]
        if metadata_eq:
            for key, value in metadata_eq.items():
                query[f"metadata.{key}"] = value
        results = list(collection.find(query).sort("inserted_at", -1).limit(limit))
        return [
            TextChunk(**{k: v for k, v in r.items() if k != "_id"}) for r in results
        ]

    def get_structured_data_types(self, brain_id: str) -> list[str]:
        collection = self.get_collection("structured_data", database=brain_id)
        pipeline = [
            {"$unwind": "$types"},
            {"$group": {"_id": "$types"}},
            {"$sort": {"_id": 1}},
        ]
        results = collection.aggregate(pipeline)
        return [result["_id"] for result in results]

    def get_observation_by_id(self, id: str, brain_id: str) -> Observation:
        collection = self.get_collection("observations", database=brain_id)
        result = collection.find_one({"id": id})
        if not result:
            return None
        return Observation(
            id=result["id"],
            text=result["text"],
            metadata=result.get("metadata", None),
            resource_id=result["resource_id"],
            inserted_at=result.get("inserted_at", None),
        )

    def get_observations_list(
        self,
        brain_id: str,
        limit: int = 10,
        skip: int = 0,
        resource_id: str = None,
        labels: list[str] = None,
        query_text: str = None,
    ) -> list[Observation]:
        collection = self.get_collection("observations", database=brain_id)
        query = {}
        if resource_id:
            query["resource_id"] = resource_id
        if labels:
            query["metadata.labels"] = {"$in": labels}

        if query_text:
            query["$or"] = [
                {"text": {"$regex": query_text, "$options": "i"}},
                {"resource_id": {"$regex": query_text, "$options": "i"}},
                {"metadata": {"$regex": query_text, "$options": "i"}},
            ]

        results = collection.find(query).skip(skip).limit(limit)
        return [
            Observation(
                id=result["id"],
                text=result["text"],
                metadata=result.get("metadata", None),
                resource_id=result["resource_id"],
                inserted_at=result.get("inserted_at", None),
            )
            for result in results
        ]

    def get_observation_labels(self, brain_id: str) -> list[str]:
        """
        Return the list of unique observation labels for the specified brain, sorted lexicographically.

        Parameters:
            brain_id (str): Name/key of the brain used as the MongoDB database to query.

        Returns:
            list[str]: Sorted list of distinct label strings found in observations' metadata.labels.
        """
        collection = self.get_collection("observations", database=brain_id)
        pipeline = [
            {"$match": {"metadata.labels": {"$exists": True}}},
            {"$unwind": "$metadata.labels"},
            {"$group": {"_id": "$metadata.labels"}},
            {"$sort": {"_id": 1}},
        ]
        results = collection.aggregate(pipeline)
        return [result["_id"] for result in results]

    def get_changelog_by_id(self, id: str, brain_id: str) -> KGChanges:
        """
        Retrieve a changelog entry by id from the specified brain's kg_changes collection.

        If a document is found, convert string values of the nested `change.type` and the top-level `type`
        fields to the `KGChangesType` enum when present, then validate and return a `KGChanges` model.
        Returns `None` if no matching document exists.

        Parameters:
            id (str): The changelog document id to retrieve.
            brain_id (str): The brain (database) name where the kg_changes collection resides.

        Returns:
            KGChanges or None: The validated `KGChanges` model for the found document, or `None` if not found.
        """
        from src.constants.data import KGChangesType

        collection = self.get_collection("kg_changes", database=brain_id)
        result = collection.find_one({"id": id})
        if not result:
            return None

        if "change" in result and isinstance(result["change"], dict):
            if "type" in result["change"] and isinstance(result["change"]["type"], str):
                result["change"]["type"] = KGChangesType(result["change"]["type"])

        if "type" in result and isinstance(result["type"], str):
            result["type"] = KGChangesType(result["type"])

        return KGChanges.model_validate(result)

    def get_changelogs_list(
        self,
        brain_id: str,
        limit: int = 10,
        skip: int = 0,
        types: list[str] = None,
        query_text: str = None,
        since: datetime | None = None,
        until: datetime | None = None,
    ) -> list[KGChanges]:
        """
        Retrieve changelog entries for a brain with optional type filtering and text search.

        Parameters:
            brain_id (str): Identifier of the brain (database) to query.
            limit (int): Maximum number of changelogs to return.
            skip (int): Number of changelogs to skip (offset).
            types (list[str] | None): If provided, restrict results to changelogs whose top-level `type` is in this list.
            query_text (str | None): If provided, perform a case-insensitive substring search on the `change` and `type` fields.

        Returns:
            list[KGChanges]: Changelogs validated into `KGChanges` models, sorted by `timestamp` descending. Entries that fail model validation are skipped (an error message is printed). String values in nested `change.type` and top-level `type` are converted to `KGChangesType` when applicable.
        """
        from src.constants.data import KGChangesType

        collection = self.get_collection("kg_changes", database=brain_id)
        query = {}
        if types:
            query["type"] = {"$in": types}

        if query_text:
            query["$or"] = [
                {"change.subject.name": {"$regex": query_text, "$options": "i"}},
                {"change.object.name": {"$regex": query_text, "$options": "i"}},
                {"change.predicate.name": {"$regex": query_text, "$options": "i"}},
                {"change.node.name": {"$regex": query_text, "$options": "i"}},
                {"type": {"$regex": query_text, "$options": "i"}},
            ]
        if since is not None or until is not None:
            from src.core.saving.validity import format_instant

            string_bounds: dict[str, Any] = {}
            dt_bounds: dict[str, Any] = {}
            if since is not None:
                string_bounds["$gte"] = format_instant(since).rstrip("Z")
                dt_bounds["$gte"] = since
            if until is not None:
                string_bounds["$lt"] = format_instant(until).rstrip("Z")
                dt_bounds["$lt"] = until
            window = {
                "$or": [
                    {"timestamp": string_bounds},
                    {"timestamp": dt_bounds},
                ]
            }
            if query:
                query = {"$and": [query, window]}
            else:
                query = window

        results = collection.find(query).skip(skip).limit(limit).sort("timestamp", -1)
        changelogs = []
        for result in results:
            try:
                if "change" in result and isinstance(result["change"], dict):
                    if "type" in result["change"] and isinstance(
                        result["change"]["type"], str
                    ):
                        result["change"]["type"] = KGChangesType(
                            result["change"]["type"]
                        )

                if "type" in result and isinstance(result["type"], str):
                    result["type"] = KGChangesType(result["type"])

                changelog = KGChanges.model_validate(result)
                changelogs.append(changelog)
            except Exception as e:
                print(f"Error parsing changelog {result.get('id')}: {e}")
                continue

        return changelogs

    def get_changelog_types(self, brain_id: str) -> list[str]:
        """
        Retrieve the sorted list of distinct changelog types for a brain.

        Parameters:
            brain_id (str): Identifier of the brain (database name) to query.

        Returns:
            list[str]: Changelog type strings sorted in ascending order.
        """
        collection = self.get_collection("kg_changes", database=brain_id)
        pipeline = [{"$group": {"_id": "$type"}}, {"$sort": {"_id": 1}}]
        results = collection.aggregate(pipeline)
        return [result["_id"] for result in results]

    def update_structured_data(
        self, structured_data: StructuredData, brain_id: str
    ) -> StructuredData:
        """
        Update an existing StructuredData record in the specified brain's structured_data collection.

        Parameters:
            structured_data (StructuredData): The structured data object whose stored record will be updated; its `id` is used to locate the document.
            brain_id (str): Identifier of the brain (database) containing the structured_data collection to update.

        Returns:
            StructuredData: The same `structured_data` object that was passed in.

        Notes:
            The function updates the document matching `structured_data.id` by setting its fields to those from `structured_data`. If no matching document exists, no document is inserted.
        """
        collection = self.get_collection("structured_data", database=brain_id)
        collection.update_one(
            {"id": structured_data.id},
            {"$set": structured_data.model_dump(mode="json")},
        )
        return structured_data

    def get_last_text_chunks(self, brain_id: str, limit: int = 10) -> list[TextChunk]:
        collection = self.get_collection("text_chunks", database=brain_id)
        results = collection.find().sort("inserted_at", -1).limit(limit)
        return [
            TextChunk(
                id=result["id"],
                text=result["text"],
                metadata=result.get("metadata", None),
            )
            for result in results
        ]

    def get_last_structured_data(
        self, brain_id: str, limit: int = 10
    ) -> list[StructuredData]:
        collection = self.get_collection("structured_data", database=brain_id)
        results = collection.find().sort("inserted_at", -1).limit(limit)
        return [
            StructuredData(
                id=result["id"],
                data=result["data"],
                types=result["types"],
                metadata=result.get("metadata", None),
                inserted_at=result.get("inserted_at", None),
            )
            for result in results
        ]


    def _ensure_ingest_group_indexes(self, brain_id: str) -> None:
        if brain_id in self._ingest_group_ready:
            return
        credits = self.get_collection("ingest_group_credits", database=brain_id)
        credits.create_index(
            [("group_tracking", 1), ("task_id", 1)],
            unique=True,
            name="uniq_group_task",
        )
        self._ingest_group_ready.add(brain_id)


    def credit_ingest_group(
        self,
        brain_id: str,
        group_tracking: str,
        task_id: str,
        status: str,
        cost: Optional[dict[str, Any]] = None,
    ) -> bool:
        from src.core.saving.ingest_groups import (
            apply_credit_to_meter,
            empty_group_meter,
            normalize_meter_document,
        )

        self._ensure_ingest_group_indexes(brain_id)
        credits = self.get_collection("ingest_group_credits", database=brain_id)
        meters = self.get_collection("ingest_group_meters", database=brain_id)
        try:
            credits.insert_one(
                {
                    "group_tracking": group_tracking,
                    "task_id": task_id,
                    "status": status,
                }
            )
        except DuplicateKeyError:
            return False
        for _ in range(8):
            current = meters.find_one({"_id": group_tracking})
            base = (
                normalize_meter_document(current)
                if current
                else empty_group_meter(group_tracking)
            )
            updated = apply_credit_to_meter(
                base,
                task_id=task_id,
                status=status,
                cost=cost or {},
            )
            updated["_id"] = group_tracking
            updated["group_tracking"] = group_tracking
            if current is None:
                try:
                    meters.insert_one(updated)
                    return True
                except DuplicateKeyError:
                    continue
            result = meters.replace_one(
                {
                    "_id": group_tracking,
                    "updated_at": current.get("updated_at"),
                },
                updated,
            )
            if result.modified_count:
                return True
        meters.replace_one({"_id": group_tracking}, updated, upsert=True)
        return True


    def _ensure_conflict_indexes(self, brain_id: str) -> None:
        if brain_id in self._conflicts_ready:
            return
        collection = self.get_collection("conflicts", database=brain_id)
        collection.create_index("id", unique=True, name="uniq_conflict_id")
        collection.create_index("pair_key", unique=True, name="uniq_conflict_pair")
        collection.create_index("status", name="conflict_status")
        collection.create_index("claim_key", name="conflict_claim")
        collection.create_index("subject.name", name="conflict_subject")
        collection.create_index("detected_at", name="conflict_detected")
        collection.create_index("sides.fact_id", name="conflict_fact_ids")
        collection.create_index("sides.source.source_key", name="conflict_source_keys")
        self._conflicts_ready.add(brain_id)

    def _ensure_conflict_scan_state_indexes(self, brain_id: str) -> None:
        collection = self.get_collection("conflict_scan_state", database=brain_id)
        collection.create_index("id", unique=True, name="uniq_conflict_scan_state_id")

    def _conflict_document(self, conflict: FactConflict) -> dict[str, Any]:
        document = conflict_to_document(conflict)
        document["id"] = conflict.id
        document["pair_key"] = conflict.pair_key
        document["claim_key"] = conflict.claim_key
        document["status"] = conflict.status
        document["detected_at"] = conflict.detected_at
        return document

    def save_conflict(self, conflict: FactConflict, brain_id: str) -> FactConflict:
        self._ensure_conflict_indexes(brain_id)
        collection = self.get_collection("conflicts", database=brain_id)
        document = self._conflict_document(conflict)
        collection.update_one({"id": conflict.id}, {"$set": document}, upsert=True)
        return conflict

    def update_conflict(
        self,
        conflict: FactConflict,
        brain_id: str,
        *,
        if_status: str | None = None,
        if_resolution_method: str | None = None,
    ) -> FactConflict | None:
        if if_status is None and if_resolution_method is None:
            return self.save_conflict(conflict, brain_id)
        self._ensure_conflict_indexes(brain_id)
        collection = self.get_collection("conflicts", database=brain_id)
        document = self._conflict_document(conflict)
        query: dict[str, Any] = {"id": conflict.id}
        if if_status is not None:
            query["status"] = if_status
        if if_resolution_method is not None:
            query["resolution.method"] = if_resolution_method
        result = collection.update_one(query, {"$set": document})
        if result.matched_count == 0:
            return None
        return conflict

    def get_conflict_by_id(self, id: str, brain_id: str) -> Optional[FactConflict]:
        collection = self.get_collection("conflicts", database=brain_id)
        row = collection.find_one({"id": id})
        return conflict_from_document(row)

    def get_conflict_by_pair_key(
        self, pair_key: str, brain_id: str
    ) -> Optional[FactConflict]:
        collection = self.get_collection("conflicts", database=brain_id)
        row = collection.find_one({"pair_key": pair_key})
        return conflict_from_document(row)

    def get_conflicts_list(
        self,
        brain_id: str,
        limit: int = 10,
        skip: int = 0,
        status: str | None = None,
        source: str | None = None,
        subject: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
    ) -> Tuple[list[FactConflict], int]:
        collection = self.get_collection("conflicts", database=brain_id)
        query: dict[str, Any] = {}
        if status:
            query["status"] = status
        if source:
            import re as _re

            escaped = _re.escape(source)
            query["$or"] = [
                {"sides.source.source_key": source},
                {"sides.source.source_key": {"$regex": escaped, "$options": "i"}},
                {"sides.source.document": {"$regex": escaped, "$options": "i"}},
                {"sides.source.text": {"$regex": escaped, "$options": "i"}},
            ]
        if subject:
            query["subject.name"] = {"$regex": subject, "$options": "i"}
        if since is not None or until is not None:
            from src.core.saving.validity import format_instant

            window: dict[str, Any] = {}
            if since is not None:
                window["$gte"] = format_instant(since)
            if until is not None:
                window["$lt"] = format_instant(until)
            query["detected_at"] = window
        total = collection.count_documents(query)
        rows = (
            collection.find(query)
            .sort("detected_at", -1)
            .skip(int(skip))
            .limit(int(limit))
        )
        conflicts: list[FactConflict] = []
        for row in rows:
            parsed = conflict_from_document(row)
            if parsed is not None:
                conflicts.append(parsed)
        return conflicts, int(total)

    def get_open_conflicts_for_facts(
        self, fact_ids: list[str], brain_id: str
    ) -> list[FactConflict]:
        if not fact_ids:
            return []
        collection = self.get_collection("conflicts", database=brain_id)
        rows = collection.find(
            {"status": "open", "sides.fact_id": {"$in": list(fact_ids)}}
        )
        conflicts: list[FactConflict] = []
        for row in rows:
            parsed = conflict_from_document(row)
            if parsed is not None:
                conflicts.append(parsed)
        return conflicts

    def get_conflict_scan_cursor(self, brain_id: str) -> dict[str, str] | None:
        self._ensure_conflict_scan_state_indexes(brain_id)
        collection = self.get_collection("conflict_scan_state", database=brain_id)
        row = collection.find_one({"id": "full_scan"})
        if not row:
            return None
        subject = str(row.get("after_subject") or "").strip()
        predicate = str(row.get("after_predicate") or "").strip()
        if not subject and not predicate:
            return None
        return {"after_subject": subject, "after_predicate": predicate}

    def set_conflict_scan_cursor(
        self, brain_id: str, cursor: dict[str, str] | None
    ) -> None:
        self._ensure_conflict_scan_state_indexes(brain_id)
        collection = self.get_collection("conflict_scan_state", database=brain_id)
        if not cursor:
            collection.delete_one({"id": "full_scan"})
            return
        subject = str(cursor.get("after_subject") or "").strip()
        predicate = str(cursor.get("after_predicate") or "").strip()
        if not subject and not predicate:
            collection.delete_one({"id": "full_scan"})
            return
        payload = {
            "id": "full_scan",
            "after_subject": subject,
            "after_predicate": predicate,
        }
        try:
            collection.update_one(
                {"id": "full_scan"},
                {"$set": payload},
                upsert=True,
            )
        except DuplicateKeyError:
            collection.update_one({"id": "full_scan"}, {"$set": payload})

    def get_ingest_group(
        self, brain_id: str, group_tracking: str
    ) -> Optional[dict[str, Any]]:
        from src.core.saving.ingest_groups import normalize_meter_document

        meters = self.get_collection("ingest_group_meters", database=brain_id)
        doc = meters.find_one({"_id": group_tracking})
        if not doc:
            return None
        return normalize_meter_document(doc)

    def _crawl_specs(self):
        return self.get_collection("crawl_specs", config.mongo.system_database)

    def save_crawl_spec(self, spec, brain_id: str):
        from src.core.saving.help_center_crawl import CrawlSpec, spec_from_document

        payload = spec if isinstance(spec, CrawlSpec) else spec_from_document(spec, brain_id)
        if payload is None:
            raise ValueError("Invalid crawl spec")
        payload.brain_id = brain_id
        document = payload.model_dump(mode="json")
        document["_id"] = brain_id
        collection = self._crawl_specs()
        collection.replace_one({"_id": brain_id}, document, upsert=True)
        return payload

    def get_crawl_spec(self, brain_id: str):
        from src.core.saving.help_center_crawl import spec_from_document

        row = self._crawl_specs().find_one({"_id": brain_id})
        if not row:
            return None
        return spec_from_document(row, brain_id)

    def delete_crawl_spec(self, brain_id: str) -> bool:
        result = self._crawl_specs().delete_one({"_id": brain_id})
        return result.deleted_count > 0

    def list_due_crawl_specs(self, now=None, force: bool = False):
        from src.core.saving.help_center_crawl import spec_from_document, spec_is_due
        from src.core.saving.validity import utc_now

        instant = now or utc_now()
        due = []
        for row in self._crawl_specs().find({"enabled": True}):
            spec = spec_from_document(row, row.get("brain_id") or row.get("_id"))
            if spec_is_due(spec, now=instant, force=force):
                due.append(spec)
        return due

    def claim_due_crawl_spec(
        self,
        brain_id: str,
        now=None,
        force: bool = False,
        task_id: str | None = None,
    ):
        from src.core.saving.help_center_crawl import (
            mark_started,
            spec_from_document,
            spec_is_due,
        )
        from src.core.saving.validity import utc_now

        instant = now or utc_now()
        collection = self._crawl_specs()
        row = collection.find_one({"_id": brain_id})
        spec = spec_from_document(row, brain_id) if row else None
        if not spec_is_due(spec, now=instant, force=force):
            return None
        claimed = mark_started(spec, now=instant, task_id=task_id)
        document = claimed.model_dump(mode="json")
        document["_id"] = brain_id
        result = collection.replace_one(
            {"_id": brain_id, "last_started_at": row.get("last_started_at") if row else None},
            document,
        )
        if result.matched_count == 0:
            return None
        return claimed

    def finish_crawl_spec(
        self,
        brain_id: str,
        *,
        live_source_keys,
        removed_source_keys,
        conflict_scan_task_id,
        task_id: str | None = None,
        now=None,
        error: str | None = None,
        warning: str | None = None,
    ):
        from src.core.saving.help_center_crawl import mark_finished, spec_from_document
        from src.core.saving.validity import utc_now

        collection = self._crawl_specs()
        row = collection.find_one({"_id": brain_id})
        if not row:
            return None
        spec = spec_from_document(row, brain_id)
        if spec is None:
            return None
        if task_id and spec.last_task_id and spec.last_task_id != task_id:
            return spec
        finished = mark_finished(
            spec,
            live_source_keys=live_source_keys,
            removed_source_keys=removed_source_keys,
            conflict_scan_task_id=conflict_scan_task_id,
            now=now or utc_now(),
            error=error,
            warning=warning,
        )
        document = finished.model_dump(mode="json")
        document["_id"] = brain_id
        result = collection.replace_one({"_id": brain_id}, document)
        if result.matched_count == 0:
            return None
        return finished

    def _source_sync(self):
        return self.get_collection("source_sync", config.mongo.system_database)

    def source_sync_put(self, brain_id: str, bucket: str, item_id: str, document: dict):
        payload = dict(document)
        payload["_id"] = f"{brain_id}:{bucket}:{item_id}"
        payload["_brain_id"] = brain_id
        payload["_bucket"] = bucket
        payload["_item_id"] = item_id
        self._source_sync().replace_one({"_id": payload["_id"]}, payload, upsert=True)

    def source_sync_get(self, brain_id: str, bucket: str, item_id: str):
        row = self._source_sync().find_one({"_id": f"{brain_id}:{bucket}:{item_id}"})
        if not row:
            return None
        return _public_source_sync_document(row)

    def source_sync_list(self, brain_id: str, bucket: str) -> dict[str, dict]:
        found: dict[str, dict] = {}
        for row in self._source_sync().find({"_brain_id": brain_id, "_bucket": bucket}):
            item_id = str(row.get("_item_id") or "")
            if item_id:
                found[item_id] = _public_source_sync_document(row)
        return found

    def source_sync_delete(self, brain_id: str, bucket: str, item_id: str) -> bool:
        result = self._source_sync().delete_one(
            {"_id": f"{brain_id}:{bucket}:{item_id}"}
        )
        return result.deleted_count > 0

    def _page_collection(self, name: str, brain_id: str, model, limit: int, offset: int):
        if limit <= 0:
            return []
        collection = self.get_collection(name, database=brain_id)
        cursor = collection.find({}, {"_id": 0}).sort("id", 1).skip(offset).limit(limit)
        return [model.model_validate(document) for document in cursor]

    def page_text_chunks(self, brain_id: str, *, limit: int, offset: int) -> list[TextChunk]:
        return self._page_collection("text_chunks", brain_id, TextChunk, limit, offset)

    def page_observations(self, brain_id: str, *, limit: int, offset: int) -> list[Observation]:
        return self._page_collection("observations", brain_id, Observation, limit, offset)

    def page_structured_data(
        self, brain_id: str, *, limit: int, offset: int
    ) -> list[StructuredData]:
        return self._page_collection("structured_data", brain_id, StructuredData, limit, offset)

    def page_changelogs(self, brain_id: str, *, limit: int, offset: int) -> list[KGChanges]:
        return self._page_collection("kg_changes", brain_id, KGChanges, limit, offset)


def _public_source_sync_document(row: dict) -> dict:
    payload = dict(row)
    payload.pop("_id", None)
    payload.pop("_brain_id", None)
    payload.pop("_bucket", None)
    payload.pop("_item_id", None)
    return payload


_mongo_client = MongoClient()

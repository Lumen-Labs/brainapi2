"""
File: /client.py
Created Date: Saturday October 25th 2025
Author: Christian Nonis <alch.infoemail@gmail.com>
-----
Last Modified: Wednesday May 20th 2026 8:41:53 pm
Modified By: Christian Nonis <alch.infoemail@gmail.com>
-----
"""

import re
from typing import Any, List, Optional, Tuple
from bson import ObjectId
from pymongo import MongoClient as PyMongoClient, ReturnDocument
from pymongo.database import Database
from pymongo.collection import Collection
from pymongo.errors import DuplicateKeyError
from src.adapters.interfaces.data import DataClient, SearchResult
from src.config import config
from src.constants.data import Brain, KGChanges, Observation, StructuredData, TextChunk
from src.lib.brain_credentials import PURPOSE, protected_pat, recover_pat
from src.utils.credential_cipher import CredentialCipher


class MongoClient(DataClient):
    """
    Mongo client.
    """

    def __init__(self):
        if (
            hasattr(config.mongo, "connection_string")
            and config.mongo.connection_string
        ):
            self.client = PyMongoClient(config.mongo.connection_string)
        else:
            self.client = PyMongoClient(
                config.mongo.host,
                config.mongo.port,
                username=config.mongo.username,
                password=config.mongo.password,
                authSource="admin",
            )
        self._ingest_group_ready: set[str] = set()

    def get_database(self, database: str = "default") -> Database:
        return self.client[database]

    def get_collection(self, collection: str, database: str = "default") -> Collection:
        return self.get_database(database)[collection]

    def save_text_chunk(self, text_chunk: TextChunk, brain_id: str) -> TextChunk:
        collection = self.get_collection("text_chunks", database=brain_id)
        collection.insert_one(text_chunk.model_dump(mode="json"))
        return text_chunk

    def mark_text_chunks_superseded(
        self, ids: List[str], superseded_at: str, brain_id: str
    ) -> None:
        if not ids:
            return
        collection = self.get_collection("text_chunks", database=brain_id)
        collection.update_many(
            {"id": {"$in": list(ids)}},
            {"$set": {"metadata.superseded_at": superseded_at}},
        )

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
        self,
        text: str,
        brain_id: str,
        collection: str = "*",
        limit: int = 10,
        whole_word: bool = False,
    ) -> SearchResult:
        query = (text or "").strip()
        if not query or limit <= 0:
            return SearchResult(text_chunks=[], observations=[])
        chunk_name = (
            "text_chunks" if collection in ("*", "text_chunks") else collection
        )
        chunks_collection = self.get_collection(chunk_name, database=brain_id)
        observations_collection = self.get_collection("observations", database=brain_id)
        pattern = re.escape(query)
        if whole_word:
            pattern = rf"\b{pattern}\b"
        text_chunks_results = chunks_collection.find(
            {
                "$or": [
                    {"text": {"$regex": pattern, "$options": "i"}},
                    {"metadata": {"$regex": pattern, "$options": "i"}},
                ]
            },
            limit=limit,
        )
        text_chunks = [
            TextChunk(
                id=str(result.get("id") or result.get("_id") or ""),
                text=result.get("text") or "",
                metadata=result.get("metadata", None),
            )
            for result in text_chunks_results
            if str(result.get("id") or result.get("_id") or "")
        ]
        chunk_ids = [chunk.id for chunk in text_chunks]
        observations: List[Observation] = []
        if chunk_ids:
            observations = [
                Observation(
                    id=result["id"],
                    text=result["text"],
                    metadata=result.get("metadata", None),
                    resource_id=result["resource_id"],
                )
                for result in observations_collection.find(
                    {"resource_id": {"$in": chunk_ids}}
                )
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

    def create_brain(
        self,
        name_key: str,
        ingest_node_policy: Optional[str] = None,
        ingest_pipeline_mode: Optional[str] = None,
    ) -> Brain:
        collection = self.get_collection("brains", config.mongo.system_database)
        brain = Brain(
            name_key=name_key,
            ingest_node_policy=ingest_node_policy or config.ingest_node_policy,
            ingest_pipeline_mode=ingest_pipeline_mode,
        )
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
        if not result:
            return None
        return self._brain_from_mongo(result)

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
        return self._brain_from_mongo(result)

    def update_brain_pat(self, name_key: str, pat: str) -> Brain | None:
        collection = self._brains_collection_indexed()
        current = collection.find_one({"name_key": name_key})
        if not current:
            return None
        # Authenticate the old record before replacing it, including on a misconfigured host.
        brain = self._brain_from_mongo(current)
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
        return self._brain_from_mongo(result)

    def set_brain_enabled_plugins(
        self, name_key: str, plugins: List[str]
    ) -> Brain | None:
        collection = self._brains_collection_indexed()
        result = collection.find_one_and_update(
            {"name_key": name_key},
            {"$set": {"enabled_plugins": list(plugins)}},
            return_document=ReturnDocument.AFTER,
        )
        if not result:
            return None
        return self._brain_from_mongo(result)

    def get_brains_list(self) -> List[Brain]:
        collection = self.get_collection("brains", config.mongo.system_database)
        result = collection.find()
        return [self._brain_from_mongo(row) for row in result]

    def _brain_from_mongo(self, result) -> Brain:
        # Keep the PAT out of metadata validation errors.
        brain = Brain(
            id=str(result["_id"]),
            name_key=result["name_key"],
            pat="",
            ingest_node_policy=result.get("ingest_node_policy") or "atomic",
            ingest_pipeline_mode=result.get("ingest_pipeline_mode"),
            enabled_plugins=list(result.get("enabled_plugins") or []),
        )
        brain.pat = recover_pat(
            CredentialCipher(PURPOSE),
            brain.id,
            brain.name_key,
            result,
            result.get("pat_digest"),
        )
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

    def get_ingest_group(
        self, brain_id: str, group_tracking: str
    ) -> Optional[dict[str, Any]]:
        from src.core.saving.ingest_groups import normalize_meter_document

        meters = self.get_collection("ingest_group_meters", database=brain_id)
        doc = meters.find_one({"_id": group_tracking})
        if not doc:
            return None
        return normalize_meter_document(doc)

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


_mongo_client = MongoClient()

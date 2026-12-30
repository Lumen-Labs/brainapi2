"""
File: /data.py
Created Date: Sunday October 19th 2025
Author: Christian Nonis <alch.infoemail@gmail.com>
-----
Last Modified: Wednesday May 20th 2026 8:41:53 pm
Modified By: Christian Nonis <alch.infoemail@gmail.com>
-----
"""

from datetime import datetime
from typing import Any, List, Literal, Optional, Tuple
from src.adapters.interfaces.data import DataClient, SearchResult
from src.constants.conflicts import FactConflict
from src.constants.data import Brain, KGChanges, Observation, StructuredData, TextChunk
from src.core.saving.ingest_write_buffer import capture_data_write, capture_operation


class DataAdapter:
    """
    Data adapter.
    """

    def __init__(self):
        self.data = None

    def add_client(self, client: DataClient) -> None:
        """
        Add a data client to the adapter.
        """
        self.data = client

    def save_text_chunk(
        self, text_chunk: TextChunk, brain_id: str = "default"
    ) -> TextChunk:
        """
        Save a text chunk to the data client.
        """
        if capture_data_write(brain_id, "save_text_chunk", "text_chunk", text_chunk):
            return text_chunk
        return self.data.save_text_chunk(text_chunk=text_chunk, brain_id=brain_id)

    def mark_text_chunks_superseded(
        self,
        ids: List[str],
        superseded_at: str,
        brain_id: str = "default",
        superseded_by: str | None = None,
        valid_to: str | None = None,
    ) -> None:
        if capture_operation(
            brain_id,
            {
                "adapter": "data",
                "method": "mark_text_chunks_superseded",
                "args": {
                    "ids": list(ids),
                    "superseded_at": superseded_at,
                    "superseded_by": superseded_by,
                    "valid_to": valid_to,
                },
            },
        ):
            return
        self.data.mark_text_chunks_superseded(
            ids=ids,
            superseded_at=superseded_at,
            brain_id=brain_id,
            superseded_by=superseded_by,
            valid_to=valid_to,
        )

    def reopen_text_chunks(self, ids: List[str], brain_id: str = "default") -> None:
        self.data.reopen_text_chunks(ids=list(ids), brain_id=brain_id)

    def fill_text_chunk_validity(
        self, chunk_id: str, brain_id: str = "default", patch: dict | None = None
    ) -> None:
        if not chunk_id or not patch:
            return
        self.data.fill_text_chunk_validity(
            chunk_id=chunk_id, brain_id=brain_id, patch=patch
        )

    def save_observations(
        self, observations: List[Observation], brain_id: str = "default"
    ) -> List[Observation]:
        """
        Save a list of observations to the data client.
        """
        if capture_data_write(brain_id, "save_observations", "observations", observations):
            return observations
        return self.data.save_observations(observations=observations, brain_id=brain_id)

    def search(self, text: str, brain_id: str = "default") -> SearchResult:
        """
        Search data by text and return a list of text chunks and observations.
        """
        return self.data.search(text=text, brain_id=brain_id)

    def search_bm25(
        self,
        text: str,
        brain_id: str = "default",
        limit: int = 10,
        *,
        query_match: str | None = None,
        min_should_match: int | None = None,
    ) -> List[Tuple[TextChunk, float]]:
        try:
            if query_match is None and min_should_match is None:
                return self.data.search_bm25(
                    text=text, brain_id=brain_id, limit=limit
                )
            return self.data.search_bm25(
                text=text,
                brain_id=brain_id,
                limit=limit,
                query_match=query_match,
                min_should_match=min_should_match,
            )
        except TypeError:
            return self.data.search_bm25(text=text, brain_id=brain_id, limit=limit)

    def get_text_chunks_by_ids(
        self, ids: List[str], with_observations: bool, brain_id: str = "default"
    ) -> Tuple[List[TextChunk], List[Observation]]:
        """
        Get data by their IDs.
        """
        return self.data.get_text_chunks_by_ids(
            ids=ids, with_observations=with_observations, brain_id=brain_id
        )

    def get_text_chunks(
        self,
        brain_id: str = "default",
        limit: int = 10,
        skip: int = 0,
        query_text: str = None,
        metadata_eq: dict[str, str] | None = None,
        order: Literal["asc", "desc"] = "desc",
    ) -> Tuple[List[TextChunk], int]:
        """
        Get text chunks with pagination, optional text search, and metadata equality filters.
        """
        return self.data.get_text_chunks(
            brain_id=brain_id,
            limit=limit,
            skip=skip,
            query_text=query_text,
            metadata_eq=metadata_eq,
            order=order,
        )

    def find_text_chunks(
        self,
        brain_id: str = "default",
        limit: int = 10,
        query_text: str = None,
        metadata_eq: dict[str, str] | None = None,
    ) -> List[TextChunk]:
        """
        Return matching text chunks without counting the full result set.
        """
        finder = getattr(self.data, "find_text_chunks", None)
        if finder is not None:
            return finder(
                brain_id=brain_id,
                limit=limit,
                query_text=query_text,
                metadata_eq=metadata_eq,
            )
        chunks, _total = self.get_text_chunks(
            brain_id=brain_id,
            limit=limit,
            skip=0,
            query_text=query_text,
            metadata_eq=metadata_eq,
        )
        return chunks

    def delete_text_chunks(self, ids: List[str], brain_id: str = "default") -> None:
        self.data.delete_text_chunks(ids, brain_id)

    def set_text_chunk_task_ids(self, chunk_id: str, task_ids: List[str], brain_id: str = "default") -> None:
        self.data.set_text_chunk_task_ids(chunk_id, task_ids, brain_id)

    def delete_observations(
        self, ids: List[str], brain_id: str = "default", resource_ids: Optional[List[str]] = None
    ) -> None:
        self.data.delete_observations(ids, brain_id, resource_ids)

    def delete_structured_data(self, structured_id: str, brain_id: str = "default") -> None:
        self.data.delete_structured_data(structured_id, brain_id)

    def save_structured_data(
        self, structured_data: StructuredData, brain_id: str = "default"
    ) -> StructuredData:
        """
        Save a structured data to the data client.
        """
        if capture_data_write(brain_id, "save_structured_data", "structured_data", structured_data):
            return structured_data
        return self.data.save_structured_data(
            structured_data=structured_data, brain_id=brain_id
        )

    def create_brain(self, name_key: str, pat_scopes: list[str] | None = None) -> Brain:
        """
        Create a new brain in the data client.
        """
        return self.data.create_brain(name_key=name_key, pat_scopes=pat_scopes)

    def get_brain(self, name_key: str) -> Brain:
        """
        Get a brain from the data client.
        """
        return self.data.get_brain(name_key=name_key)

    def update_brain_pat(self, name_key: str, pat: str) -> Brain | None:
        return self.data.update_brain_pat(name_key=name_key, pat=pat)

    def get_brain_by_pat(self, pat: str) -> Brain | None:
        """
        Get a brain from the data client by its PAT.
        """
        return self.data.get_brain_by_pat(pat=pat)

    def get_brains_list(self) -> List[Brain]:
        """Exclude temporary copies from discovery, backups and recovery scans."""
        from src.services.brain_merge.transfers import is_temporary_copy

        return [brain for brain in self.data.get_brains_list() if not is_temporary_copy(brain)]

    def update_brain_settings(
        self, name_key: str, *, conflict_detect: str
    ) -> Brain:
        updater = getattr(self.data, "update_brain_settings", None)
        if not callable(updater):
            raise NotImplementedError("update_brain_settings method not implemented")
        return updater(name_key, conflict_detect=conflict_detect)

    def set_conflict_keys_backfill(
        self, name_key: str, *, status: str
    ) -> Brain:
        setter = getattr(self.data, "set_conflict_keys_backfill", None)
        if not callable(setter):
            raise NotImplementedError("set_conflict_keys_backfill method not implemented")
        return setter(name_key, status=status)

    def set_brain_enabled_plugins(
        self, name_key: str, plugins: list[str]
    ) -> Brain | None:
        setter = getattr(self.data, "set_brain_enabled_plugins", None)
        if not callable(setter):
            raise NotImplementedError("set_brain_enabled_plugins method not implemented")
        return setter(name_key=name_key, plugins=plugins)

    def ping(self, timeout: float | None = None) -> None:
        ping = getattr(self.data, "ping", None)
        if not callable(ping):
            raise RuntimeError("Data store health check is unavailable")
        try:
            ping(timeout=timeout)
        except TypeError:
            ping()

    def save_kg_changes(
        self, kg_changes: KGChanges, brain_id: str = "default"
    ) -> KGChanges:
        """
        Save a KG changes to the data client.
        """
        return self.data.save_kg_changes(kg_changes=kg_changes, brain_id=brain_id)

    def get_structured_data_by_id(
        self, id: str, brain_id: str = "default"
    ) -> StructuredData:
        """
        Get structured data by ID.
        """
        return self.data.get_structured_data_by_id(id=id, brain_id=brain_id)

    def get_structured_data_list(
        self,
        brain_id: str = "default",
        limit: int = 10,
        skip: int = 0,
        types: list[str] = None,
        query_text: str = None,
    ) -> Tuple[list[StructuredData], int]:
        """
        Get a list of structured data.
        """
        return self.data.get_structured_data_list(
            brain_id=brain_id,
            limit=limit,
            skip=skip,
            types=types,
            query_text=query_text,
        )

    def get_structured_data_types(self, brain_id: str = "default") -> list[str]:
        """
        Get all unique types from structured data.
        """
        return self.data.get_structured_data_types(brain_id=brain_id)

    def get_observation_by_id(self, id: str, brain_id: str = "default") -> Observation:
        """
        Get observation by ID.
        """
        return self.data.get_observation_by_id(id=id, brain_id=brain_id)

    def get_observations_list(
        self,
        brain_id: str = "default",
        limit: int = 10,
        skip: int = 0,
        resource_id: str = None,
        labels: list[str] = None,
        query_text: str = None,
    ) -> list[Observation]:
        """
        Get a list of observations.
        """
        return self.data.get_observations_list(
            brain_id=brain_id,
            limit=limit,
            skip=skip,
            resource_id=resource_id,
            labels=labels,
            query_text=query_text,
        )

    def get_observation_labels(self, brain_id: str = "default") -> list[str]:
        """
        Get all unique observation labels for the specified brain.

        Parameters:
            brain_id (str): Identifier of the brain to query.

        Returns:
            list[str]: A list of unique observation label strings for the specified brain.
        """
        return self.data.get_observation_labels(brain_id=brain_id)

    def get_changelog_by_id(self, id: str, brain_id: str = "default") -> KGChanges:
        """
        Retrieve a changelog entry by its identifier.

        Parameters:
            id (str): Identifier of the changelog entry to retrieve.
            brain_id (str): Brain namespace key to query; defaults to "default".

        Returns:
            KGChanges: The changelog entry matching the given `id`.
        """
        return self.data.get_changelog_by_id(id=id, brain_id=brain_id)

    def get_changelogs_list(
        self,
        brain_id: str = "default",
        limit: int = 10,
        skip: int = 0,
        types: list[str] = None,
        query_text: str = None,
        since: datetime | None = None,
        until: datetime | None = None,
    ) -> list[KGChanges]:
        """
        Retrieve a paginated list of knowledge-graph changelogs for a brain.

        Parameters:
            brain_id (str): Identifier of the brain to query.
            limit (int): Maximum number of changelogs to return.
            skip (int): Number of changelogs to skip (offset).
            types (list[str] | None): If provided, restrict results to these changelog types.
            query_text (str | None): If provided, filter changelogs by matching text.

        Returns:
            list[KGChanges]: Changelogs matching the filters and pagination parameters.
        """
        return self.data.get_changelogs_list(
            brain_id=brain_id,
            limit=limit,
            skip=skip,
            types=types,
            query_text=query_text,
            since=since,
            until=until,
        )

    def get_changelog_types(self, brain_id: str = "default") -> list[str]:
        """
        Retrieve distinct changelog types for a brain.

        Parameters:
            brain_id (str): Identifier of the brain to query; defaults to "default".

        Returns:
            list[str]: List of changelog type names.
        """
        return self.data.get_changelog_types(brain_id=brain_id)

    def update_structured_data(
        self, structured_data: StructuredData, brain_id: str = "default"
    ) -> StructuredData:
        """
        Update an existing structured data entry.

        Parameters:
                structured_data (StructuredData): The structured data object with updated information.
                brain_id (str): Identifier of the brain context for the update.

        Returns:
                StructuredData: The updated structured data object.
        """
        return self.data.update_structured_data(
            structured_data=structured_data, brain_id=brain_id
        )

    def get_last_text_chunks(
        self, brain_id: str = "default", limit: int = 10
    ) -> list[TextChunk]:
        """
        Get the last text chunks from the data client.
        """
        return self.data.get_last_text_chunks(brain_id=brain_id, limit=limit)

    def get_last_structured_data(
        self, brain_id: str = "default", limit: int = 10
    ) -> list[StructuredData]:
        """
        Get the last structured data from the data client.
        """
        return self.data.get_last_structured_data(brain_id=brain_id, limit=limit)


    def credit_ingest_group(
        self,
        brain_id: str,
        group_tracking: str,
        task_id: str,
        status: str,
        cost: Optional[dict[str, Any]] = None,
    ) -> bool:
        return self.data.credit_ingest_group(
            brain_id=brain_id,
            group_tracking=group_tracking,
            task_id=task_id,
            status=status,
            cost=cost,
        )


    def get_ingest_group(
        self, brain_id: str, group_tracking: str
    ) -> Optional[dict[str, Any]]:
        return self.data.get_ingest_group(
            brain_id=brain_id, group_tracking=group_tracking
        )

    def save_conflict(
        self, conflict: FactConflict, brain_id: str = "default"
    ) -> FactConflict:
        return self.data.save_conflict(conflict=conflict, brain_id=brain_id)

    def get_conflict_by_id(
        self, id: str, brain_id: str = "default"
    ) -> Optional[FactConflict]:
        return self.data.get_conflict_by_id(id=id, brain_id=brain_id)

    def get_conflict_by_pair_key(
        self, pair_key: str, brain_id: str = "default"
    ) -> Optional[FactConflict]:
        return self.data.get_conflict_by_pair_key(pair_key=pair_key, brain_id=brain_id)

    def get_conflicts_list(
        self,
        brain_id: str = "default",
        limit: int = 10,
        skip: int = 0,
        status: str | None = None,
        source: str | None = None,
        subject: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
    ) -> Tuple[list[FactConflict], int]:
        return self.data.get_conflicts_list(
            brain_id=brain_id,
            limit=limit,
            skip=skip,
            status=status,
            source=source,
            subject=subject,
            since=since,
            until=until,
        )

    def update_conflict(
        self, conflict: FactConflict, brain_id: str = "default", **kwargs
    ) -> FactConflict:
        return self.data.update_conflict(
            conflict=conflict, brain_id=brain_id, **kwargs
        )

    def get_open_conflicts_for_facts(
        self, fact_ids: list[str], brain_id: str = "default"
    ) -> list[FactConflict]:
        return self.data.get_open_conflicts_for_facts(
            fact_ids=fact_ids, brain_id=brain_id
        )

    def save_crawl_spec(self, spec, brain_id: str = "default"):
        saver = getattr(self.data, "save_crawl_spec", None)
        if not callable(saver):
            raise NotImplementedError("save_crawl_spec method not implemented")
        return saver(spec, brain_id)

    def get_crawl_spec(self, brain_id: str = "default"):
        getter = getattr(self.data, "get_crawl_spec", None)
        if not callable(getter):
            return None
        return getter(brain_id)

    def delete_crawl_spec(self, brain_id: str = "default") -> bool:
        deleter = getattr(self.data, "delete_crawl_spec", None)
        if not callable(deleter):
            return False
        return bool(deleter(brain_id))

    def list_due_crawl_specs(self, now=None, force: bool = False):
        lister = getattr(self.data, "list_due_crawl_specs", None)
        if not callable(lister):
            return []
        return lister(now=now, force=force)

    def claim_due_crawl_spec(
        self,
        brain_id: str = "default",
        now=None,
        force: bool = False,
        task_id: str | None = None,
    ):
        claimer = getattr(self.data, "claim_due_crawl_spec", None)
        if not callable(claimer):
            return None
        return claimer(brain_id, now=now, force=force, task_id=task_id)

    def finish_crawl_spec(self, brain_id: str = "default", **kwargs):
        finisher = getattr(self.data, "finish_crawl_spec", None)
        if not callable(finisher):
            return None
        return finisher(brain_id, **kwargs)

    def source_sync_put(self, brain_id: str, bucket: str, item_id: str, document: dict):
        writer = getattr(self.data, "source_sync_put", None)
        if not callable(writer):
            raise NotImplementedError("source_sync_put method not implemented")
        return writer(brain_id, bucket, item_id, document)

    def source_sync_get(self, brain_id: str, bucket: str, item_id: str):
        getter = getattr(self.data, "source_sync_get", None)
        if not callable(getter):
            return None
        return getter(brain_id, bucket, item_id)

    def source_sync_list(self, brain_id: str, bucket: str):
        lister = getattr(self.data, "source_sync_list", None)
        if not callable(lister):
            return {}
        return lister(brain_id, bucket)

    def source_sync_delete(self, brain_id: str, bucket: str, item_id: str) -> bool:
        deleter = getattr(self.data, "source_sync_delete", None)
        if not callable(deleter):
            return False
        return bool(deleter(brain_id, bucket, item_id))

    def get_conflict_scan_cursor(self, brain_id: str = "default"):
        getter = getattr(self.data, "get_conflict_scan_cursor", None)
        if not callable(getter):
            return None
        return getter(brain_id)

    def set_conflict_scan_cursor(self, brain_id: str, cursor=None) -> None:
        setter = getattr(self.data, "set_conflict_scan_cursor", None)
        if not callable(setter):
            return
        setter(brain_id, cursor)

    def page_text_chunks(self, brain_id: str, *, limit: int, offset: int):
        return self.data.page_text_chunks(brain_id, limit=limit, offset=offset)

    def page_observations(self, brain_id: str, *, limit: int, offset: int):
        return self.data.page_observations(brain_id, limit=limit, offset=offset)

    def page_structured_data(self, brain_id: str, *, limit: int, offset: int):
        return self.data.page_structured_data(brain_id, limit=limit, offset=offset)

    def page_changelogs(self, brain_id: str, *, limit: int, offset: int):
        return self.data.page_changelogs(brain_id, limit=limit, offset=offset)

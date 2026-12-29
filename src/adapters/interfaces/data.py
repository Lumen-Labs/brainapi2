"""
File: /data.py
Created Date: Sunday October 19th 2025
Author: Christian Nonis <alch.infoemail@gmail.com>
-----
Last Modified: Wednesday May 20th 2026 8:41:53 pm
Modified By: Christian Nonis <alch.infoemail@gmail.com>
-----
"""

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, List, Literal, Optional, Tuple

from pydantic import BaseModel

from src.constants.conflicts import FactConflict
from src.constants.data import Brain, KGChanges, Observation, StructuredData, TextChunk


class SearchResult(BaseModel):
    """
    Search result model.
    """

    text_chunks: List[TextChunk]
    observations: List[Observation]


class DataClient(ABC):
    """
    Abstract base class for data clients.
    """

    @abstractmethod
    def save_text_chunk(self, text_chunk: TextChunk, brain_id: str) -> TextChunk:
        """
        Save data to the data client.
        """
        raise NotImplementedError("save method not implemented")

    @abstractmethod
    def mark_text_chunks_superseded(
        self,
        ids: List[str],
        superseded_at: str,
        brain_id: str,
        superseded_by: str | None = None,
        valid_to: str | None = None,
    ) -> None:
        raise NotImplementedError("mark_text_chunks_superseded method not implemented")

    def reopen_text_chunks(self, ids: List[str], brain_id: str) -> None:
        raise NotImplementedError("reopen_text_chunks method not implemented")

    def fill_text_chunk_validity(
        self, chunk_id: str, brain_id: str, patch: dict[str, Any]
    ) -> None:
        raise NotImplementedError("fill_text_chunk_validity method not implemented")

    @abstractmethod
    def save_observations(
        self, observations: List[Observation], brain_id: str
    ) -> List[Observation]:
        """
        Save a list of observations to the data client.
        """
        raise NotImplementedError("save_observations method not implemented")

    @abstractmethod
    def search(self, text: str, brain_id: str) -> SearchResult:
        """
        Search data by text and return a list of text chunks and observations.
        """
        raise NotImplementedError("search method not implemented")

    def search_bm25(
        self,
        text: str,
        brain_id: str,
        limit: int = 10,
        *,
        query_match: str | None = None,
        min_should_match: int | None = None,
    ) -> List[Tuple[TextChunk, float]]:
        raise NotImplementedError(
            "search_bm25 requires SEARCH_ENABLED=true and DATA_DB=postgresql"
        )

    @abstractmethod
    def get_text_chunks_by_ids(
        self, ids: List[str], with_observations: bool, brain_id: str
    ) -> Tuple[List[TextChunk], List[Observation]]:
        """
        Get data by their IDs.
        """
        raise NotImplementedError("get_by_ids method not implemented")

    @abstractmethod
    def get_text_chunks(
        self,
        brain_id: str,
        limit: int = 10,
        skip: int = 0,
        query_text: str = None,
        metadata_eq: dict[str, str] | None = None,
        order: Literal["asc", "desc"] = "desc",
    ) -> Tuple[List[TextChunk], int]:
        """
        Get text chunks with pagination, optional text search, and metadata equality filters.
        """
        raise NotImplementedError("get_text_chunks method not implemented")

    @abstractmethod
    def save_structured_data(
        self, structured_data: StructuredData, brain_id: str
    ) -> StructuredData:
        """
        Save a structured data to the data client.
        """
        raise NotImplementedError("save_structured_data method not implemented")

    @abstractmethod
    def create_brain(self, name_key: str, pat_scopes: list[str] | None = None) -> Brain:
        """
        Create a new brain in the data client.
        """
        raise NotImplementedError("create_brain method not implemented")

    @abstractmethod
    def get_brain(self, name_key: str) -> Brain:
        """
        Get a brain from the data client.
        """
        raise NotImplementedError("get_brain method not implemented")

    @abstractmethod
    def update_brain_pat(self, name_key: str, pat: str) -> Optional[Brain]:
        """Replace only the registered PAT, preserving scopes and metadata."""
        raise NotImplementedError

    @abstractmethod
    def get_brain_by_pat(self, pat: str) -> Optional[Brain]:
        """
        Get a brain from the data client by its PAT.
        """
        raise NotImplementedError("get_brain_by_pat method not implemented")

    @abstractmethod
    def get_brains_list(self) -> List[Brain]:
        """
        Get the list of brains from the data client.
        """
        raise NotImplementedError("get_brains_list method not implemented")

    def update_brain_settings(
        self, name_key: str, *, conflict_detect: str
    ) -> Brain:
        """
        Persist per-brain settings. Missing brains raise KeyError.
        """
        raise NotImplementedError("update_brain_settings method not implemented")

    def set_conflict_keys_backfill(
        self, name_key: str, *, status: str
    ) -> Brain:
        """
        Persist the name_key/pred_key backfill marker. Missing brains raise KeyError.
        """
        raise NotImplementedError("set_conflict_keys_backfill method not implemented")

    def set_brain_enabled_plugins(
        self, name_key: str, plugins: List[str]
    ) -> Brain | None:
        raise NotImplementedError("set_brain_enabled_plugins method not implemented")

    def ping(self) -> None:
        """Cheap liveness check against the backing store."""
        raise NotImplementedError("ping method not implemented")

    @abstractmethod
    def save_kg_changes(self, kg_changes: KGChanges, brain_id: str) -> KGChanges:
        """
        Save a KG changes to the data client.
        """
        raise NotImplementedError("save_kg_changes method not implemented")

    @abstractmethod
    def get_structured_data_by_id(self, id: str, brain_id: str) -> StructuredData:
        """
        Get structured data by ID.
        """
        raise NotImplementedError("get_structured_data_by_id method not implemented")

    @abstractmethod
    def get_structured_data_list(
        self,
        brain_id: str,
        limit: int = 10,
        skip: int = 0,
        types: list[str] = None,
        query_text: str = None,
    ) -> Tuple[list[StructuredData], int]:
        """
        Retrieve structured data entries for a specific brain with optional filtering and pagination.

        Parameters:
            brain_id (str): Identifier of the brain to query.
            limit (int): Maximum number of items to return.
            skip (int): Number of items to skip (offset) for pagination.
            types (list[str] | None): If provided, restrict results to these structured data types.
            query_text (str | None): If provided, filter entries that match the text query.

        Returns:
            Tuple[list[StructuredData], int]: Tuple containing the list of matching StructuredData objects and the total count of matching objects.
        """
        raise NotImplementedError("get_structured_data_list method not implemented")

    @abstractmethod
    def get_structured_data_types(self, brain_id: str) -> list[str]:
        """
        Get all unique types from structured data.
        """
        raise NotImplementedError("get_structured_data_types method not implemented")

    @abstractmethod
    def get_observation_by_id(self, id: str, brain_id: str) -> Observation:
        """
        Get observation by ID.
        """
        raise NotImplementedError("get_observation_by_id method not implemented")

    @abstractmethod
    def get_observations_list(
        self,
        brain_id: str,
        limit: int = 10,
        skip: int = 0,
        resource_id: str = None,
        labels: list[str] = None,
        query_text: str = None,
    ) -> list[Observation]:
        """
        Retrieve a filtered, paginated list of observations for a specific brain.

        Parameters:
            brain_id (str): Identifier of the brain to query.
            limit (int): Maximum number of observations to return.
            skip (int): Number of observations to skip (offset) for pagination.
            resource_id (str | None): If provided, restrict results to observations for this resource.
            labels (list[str] | None): If provided, include only observations that have at least one of these labels.
            query_text (str | None): If provided, include only observations whose text matches this query.

        Returns:
            observations (list[Observation]): A list of matching Observation objects ordered according to the backend's default sort.
        """
        raise NotImplementedError("get_observations_list method not implemented")

    @abstractmethod
    def get_observation_labels(self, brain_id: str) -> list[str]:
        """
        Retrieve all unique observation labels for the specified brain.

        Parameters:
            brain_id (str): Identifier of the brain whose observation labels should be retrieved.

        Returns:
            list[str]: Unique label strings present in the brain's observations.
        """
        raise NotImplementedError("get_observation_labels method not implemented")

    @abstractmethod
    def get_changelog_by_id(self, id: str, brain_id: str) -> KGChanges:
        """
        Retrieve a changelog entry by its identifier within a brain.

        Parameters:
            id (str): Identifier of the changelog to retrieve.
            brain_id (str): Identifier of the brain that contains the changelog.

        Returns:
            KGChanges: The changelog entry matching the provided `id` in the specified `brain_id`.
        """
        raise NotImplementedError("get_changelog_by_id method not implemented")

    @abstractmethod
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
        Retrieve a paginated list of knowledge-graph changelogs for a brain.

        Parameters:
            brain_id (str): Identifier of the brain whose changelogs to retrieve.
            limit (int): Maximum number of changelogs to return.
            skip (int): Number of changelogs to skip (offset) for pagination.
            types (list[str] | None): Optional list of changelog types to filter results by.
            query_text (str | None): Optional text to filter changelogs by relevance or content.

        Returns:
            list[KGChanges]: A list of KGChanges matching the provided filters and pagination.
        """
        raise NotImplementedError("get_changelogs_list method not implemented")

    @abstractmethod
    def get_changelog_types(self, brain_id: str) -> list[str]:
        """
        Return the unique changelog types present for the specified brain.

        Parameters:
            brain_id (str): Identifier of the brain to query.

        Returns:
            list[str]: List of unique changelog type names for the brain (order not guaranteed).
        """
        raise NotImplementedError("get_changelog_types method not implemented")

    @abstractmethod
    def update_structured_data(
        self, structured_data: StructuredData, brain_id: str
    ) -> StructuredData:
        """
        Update an existing StructuredData record for a specific brain.

        Parameters:
            structured_data (StructuredData): StructuredData object containing the updated content and identifier of the record to update.
            brain_id (str): Identifier of the brain that owns the structured data.

        Returns:
            StructuredData: The stored StructuredData after the update.
        """
        raise NotImplementedError("update_structured_data method not implemented")

    @abstractmethod
    def get_last_text_chunks(self, brain_id: str, limit: int = 10) -> list[TextChunk]:
        """
        Get the last text chunks from the data client.
        """
        raise NotImplementedError("get_last_text_chunks method not implemented")

    @abstractmethod
    def get_last_structured_data(
        self, brain_id: str, limit: int = 10
    ) -> list[StructuredData]:
        """
        Get the last structured data from the data client.
        """
        raise NotImplementedError("get_last_structured_data method not implemented")


    @abstractmethod
    def credit_ingest_group(
        self,
        brain_id: str,
        group_tracking: str,
        task_id: str,
        status: str,
        cost: Optional[dict[str, Any]] = None,
    ) -> bool:
        """
        Credit a finished ingest task into the durable per-brain group meter once.
        """
        raise NotImplementedError("credit_ingest_group method not implemented")


    @abstractmethod
    def get_ingest_group(
        self, brain_id: str, group_tracking: str
    ) -> Optional[dict[str, Any]]:
        """
        Fetch the durable ingest-group meter for a brain, or None if never credited.
        """
        raise NotImplementedError("get_ingest_group method not implemented")

    @abstractmethod
    def save_conflict(self, conflict: FactConflict, brain_id: str) -> FactConflict:
        raise NotImplementedError("save_conflict method not implemented")

    @abstractmethod
    def get_conflict_by_id(self, id: str, brain_id: str) -> Optional[FactConflict]:
        raise NotImplementedError("get_conflict_by_id method not implemented")

    @abstractmethod
    def get_conflict_by_pair_key(
        self, pair_key: str, brain_id: str
    ) -> Optional[FactConflict]:
        raise NotImplementedError("get_conflict_by_pair_key method not implemented")

    @abstractmethod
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
        raise NotImplementedError("get_conflicts_list method not implemented")

    @abstractmethod
    def update_conflict(
        self, conflict: FactConflict, brain_id: str, **kwargs
    ) -> FactConflict:
        raise NotImplementedError("update_conflict method not implemented")

    @abstractmethod
    def get_open_conflicts_for_facts(
        self, fact_ids: list[str], brain_id: str
    ) -> list[FactConflict]:
        raise NotImplementedError("get_open_conflicts_for_facts method not implemented")

    def save_crawl_spec(self, spec, brain_id: str):
        raise NotImplementedError("save_crawl_spec method not implemented")

    def get_crawl_spec(self, brain_id: str):
        return None

    def delete_crawl_spec(self, brain_id: str) -> bool:
        return False

    def list_due_crawl_specs(self, now=None, force: bool = False):
        return []

    def claim_due_crawl_spec(
        self,
        brain_id: str,
        now=None,
        force: bool = False,
        task_id: str | None = None,
    ):
        return None

    def finish_crawl_spec(self, brain_id: str, **kwargs):
        return None

    def source_sync_put(self, brain_id: str, bucket: str, item_id: str, document: dict):
        raise NotImplementedError("source_sync_put method not implemented")

    def source_sync_get(self, brain_id: str, bucket: str, item_id: str):
        return None

    def source_sync_list(self, brain_id: str, bucket: str):
        return {}

    def source_sync_delete(self, brain_id: str, bucket: str, item_id: str) -> bool:
        return False

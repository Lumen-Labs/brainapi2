"""Typed response envelopes for the public OpenAPI contract."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, JsonValue, RootModel

from src.constants.conflicts import FactConflict
from src.constants.data import KGChanges, Observation, StructuredData, TextChunk
from src.constants.embeddings import Vector
from src.constants.kg import Node, Predicate, Triple


class IngestionAcceptedResponse(BaseModel):
    message: str
    task_id: str


class CrawlSpecDeletedResponse(BaseModel):
    message: str
    brain_id: str


class CrawlSpecResponse(BaseModel):
    message: str
    brain_id: str
    url: str
    max_pages: int
    allowed_domains: list[str] = []
    allowed_path_prefixes: list[str] = []
    interval_days: int
    enabled: bool
    skip_enrichment: bool = False
    group_tracking: Optional[str] = None
    last_crawled_at: Optional[str] = None
    last_started_at: Optional[str] = None
    last_seen_source_keys: list[str] = []
    last_task_id: Optional[str] = None
    last_error: Optional[str] = None
    last_conflict_scan_task_id: Optional[str] = None
    pages_ingested: int = 0
    pages_removed: int = 0
    cadence: str = "scheduled re-crawl"


class LoginInfoResponse(BaseModel):
    is_system_pat: bool
    brain_id: str


class MergeBrainsResponse(BaseModel):
    output_brain_id: str
    pat: str
    nodes_in: int
    relationships_in: int
    passages_in: int
    nodes_out: int
    relationships_out: int
    collapsed: list[dict]
    conflicts: list[dict]
    near_misses: list[dict]
    embedding_action: Literal["copied", "reembedded"]


class MergeSourceResponse(BaseModel):
    version: Literal[1]
    revision: str
    ingest_node_policy: str | None
    embedding_model: str


class MergeCandidate(BaseModel):
    id: str
    source: Literal["a", "b"]
    value: str
    date: str | None
    passage: str | None
    relationship_id: str | None = None
    relationship_ids: list[str] | None = None


class MergeDifference(BaseModel):
    id: str
    kind: Literal["connection", "field"]
    subject: str
    field: str
    candidates: list[MergeCandidate]
    default_choice: str
    needs_review: bool
    existing: bool


class MergeFlag(MergeDifference):
    review_revision: str


class MergePreviewResponse(BaseModel):
    version: Literal[1]
    revision: str
    captured_at: str
    expires_at: str
    nodes_in: int
    relationships_in: int
    passages_in: int
    nodes_out: int
    relationships_out: int
    differences: list[MergeDifference]


class MergeExecuteResponse(MergeBrainsResponse):
    version: Literal[1]
    flags: list[MergeFlag]


class MergeStatusResponse(BaseModel):
    status: Literal["running", "completed", "failed"]
    result: MergeExecuteResponse | None = None
    code: str | None = None


class MergeReviewResponse(BaseModel):
    review_revision: str
    choice: str


class BrainLifecycleResponse(BaseModel):
    success: bool
    brain_id: str
    operation: Literal["clear", "delete"]
    existed: bool
    cleared_backends: list[str]


class RotateBrainPatResponse(BaseModel):
    id: str
    name_key: str
    pat: str
    rotated_at: str


class StringListResponse(RootModel[list[str]]):
    pass


class FlatHopNode(BaseModel):
    uuid: str
    labels: list[str]
    name: str


class FlatHopPredicate(BaseModel):
    uuid: str
    name: str
    direction: str | None = None


HopNode = Node | FlatHopNode
HopPredicate = Predicate | FlatHopPredicate
SecondDegreeHop = tuple[
    HopNode,
    list[tuple[HopPredicate, HopNode, list[tuple[HopPredicate, HopNode]]]],
]


class HopListResponse(RootModel[list[SecondDegreeHop]]):
    pass


class RelationshipListResponse(BaseModel):
    message: str
    relationships: list[Triple]
    total: int


class EntityListResponse(BaseModel):
    message: str
    entities: list[Node]
    total: int


class StructuredDataItemResponse(BaseModel):
    message: str
    data: StructuredData


class StructuredDataListResponse(BaseModel):
    message: str
    data: list[StructuredData]
    count: int
    total: int


class TypeListResponse(BaseModel):
    message: str
    types: list[str]
    count: int


class TextChunkListResponse(BaseModel):
    message: str
    data: list[TextChunk]
    total: int


class ObservationItemResponse(BaseModel):
    message: str
    observation: Observation


class ObservationListResponse(BaseModel):
    message: str
    observations: list[Observation]
    count: int


class LabelListResponse(BaseModel):
    message: str
    labels: list[str]
    count: int


class ChangelogItemResponse(BaseModel):
    message: str
    changelog: KGChanges


class ValidityChange(BaseModel):
    kind: Literal["added", "superseded", "invalidated"]
    target: Literal["chunk", "relationship", "changelog"]
    id: str
    timestamp: str
    valid_from: Optional[str] = None
    valid_to: Optional[str] = None
    superseded_by: Optional[str] = None
    source: Optional[dict[str, JsonValue]] = None
    subject: Optional[JsonValue] = None
    predicate: Optional[JsonValue] = None
    object: Optional[JsonValue] = None
    text: Optional[str] = None
    changelog: Optional[dict[str, JsonValue]] = None


class ConflictItemResponse(BaseModel):
    message: str
    conflict: FactConflict


class ConflictListResponse(BaseModel):
    message: str
    conflicts: list[FactConflict]
    count: int
    total: int


class ConflictScanAcceptedResponse(BaseModel):
    message: str
    task_id: str


class BrainSettingsResponse(BaseModel):
    message: str
    brain_id: str
    conflict_detect: Literal["off", "scan", "scan_llm"]
    backfill_status: Literal["pending", "running", "done"] = "pending"
    warning: Optional[str] = None


class ConflictKeyBackfillAcceptedResponse(BaseModel):
    message: str
    brain_id: str
    task_id: str
    backfill_status: Literal["pending", "running", "done"]


class ConflictReportResponse(BaseModel):
    message: str
    summary: dict[str, JsonValue]
    conflicts: list[FactConflict]
    markdown: Optional[str] = None


class ChangelogListResponse(BaseModel):
    message: str
    changelogs: list[KGChanges]
    count: int
    changes: Optional[list[ValidityChange]] = None
    total: Optional[int] = None
    since: Optional[str] = None
    until: Optional[str] = None


class VectorStoreInfo(BaseModel):
    name: str
    dimension: int


class VectorStoreListResponse(BaseModel):
    stores: list[VectorStoreInfo]


class VectorListResponse(BaseModel):
    message: str
    store: str
    vectors: list[Vector]
    total: int


class TaskStateResponse(BaseModel):
    """Task payload with stable state fields and pipeline-specific extensions."""

    model_config = ConfigDict(extra="allow")

    task_id: str | None = None
    id: str | None = None
    status: str
    stage: str | None = None
    error: str | None = None
    result: JsonValue | None = None


class TaskListResponse(BaseModel):
    tasks: list[TaskStateResponse]


class IngestGroupStageTotals(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    calls: int = 0



class IngestGroupMeterResponse(BaseModel):
    group_tracking: str
    task_count: int
    completed: int
    failed: int
    partial_failed: int
    total_llm_tokens: int
    total_input_tokens: int
    total_output_tokens: int
    total_cached_tokens: int = 0
    source_chars: int
    source_tokens: int
    stages: dict[str, IngestGroupStageTotals]
    updated_at: Optional[str] = None
    task_ids: list[str] = []


class IngestionCapabilitiesResponse(BaseModel):
    progressive: bool
    version: str
    concurrency: int
    url_sync: Optional[str] = None
    agent_memory: Optional[str] = None


class IngestionActivityResponse(RootModel[dict[str, JsonValue]]):
    pass


class PurgePassagesSummary(BaseModel):
    delete: int
    unlink: int
    reused: int


class PurgeNamedItems(BaseModel):
    delete: list[str]
    unlink: list[str]


class PurgeConnectionsSummary(BaseModel):
    delete: int
    unlink: int


class PurgeCompletedAction(BaseModel):
    kind: str
    id: str


class PurgeIngestionResponse(BaseModel):
    digest: str
    executed: bool
    passages: PurgePassagesSummary
    records: int
    entities: PurgeNamedItems
    connections: PurgeConnectionsSummary
    unresolved: int
    ledger_incomplete: bool = False
    ledger_error: Optional[str] = None
    partial: bool = False
    completed: Optional[list[PurgeCompletedAction]] = None
    error: Optional[str] = None
    workbooks: int = 0


class SpreadsheetSheetInfo(BaseModel):
    name: str
    columns: list[str]
    index: int
    rows: int


class SpreadsheetWorkbookResponse(BaseModel):
    id: str
    filename: str
    sheets: list[SpreadsheetSheetInfo]
    deduplicated: bool = False
    cells: Optional[int] = None


class SpreadsheetWorkbookListResponse(BaseModel):
    workbooks: list[SpreadsheetWorkbookResponse]
    next_offset: Optional[int] = None


class SpreadsheetDeleteResponse(BaseModel):
    id: str
    deleted: bool = True


class SpreadsheetCellValue(BaseModel):
    type: str
    value: JsonValue | None = None
    formula: str | None = None
    display: str | None = None
    column: str | None = None
    source: str | None = None
    sources: list[str] | None = None


class SpreadsheetRowResult(BaseModel):
    sheet: str
    row: int
    cells: list[SpreadsheetCellValue]
    calculation: SpreadsheetCellValue | None = None


class SpreadsheetGroupResult(BaseModel):
    key: list[SpreadsheetCellValue]
    value: SpreadsheetCellValue
    sources: list[str] | None = None


class SpreadsheetQueryResponse(BaseModel):
    matched: int
    value: SpreadsheetCellValue | None = None
    sources: list[str] | None = None
    rows: list[SpreadsheetRowResult] | None = None
    groups: list[SpreadsheetGroupResult] | None = None
    next_offset: int | None = None

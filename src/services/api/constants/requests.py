"""
File: /requests.py
Created Date: Monday October 20th 2025
Author: Christian Nonis <alch.infoemail@gmail.com>
-----
Last Modified: Sunday April 12th 2026 1:35:36 pm
Modified By: Christian Nonis <alch.infoemail@gmail.com>
-----
"""

from typing import Annotated, Any, Dict, List, Literal, Optional, Tuple, Union
from urllib.parse import urlparse, urlsplit

from pydantic import (
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    StringConstraints,
    ValidationInfo,
    field_serializer,
    field_validator,
    model_validator,
)

from src.constants.data import Observation, PartialNode, PartialPredicate, TextChunk
from src.constants.kg import (
    EntitySynergy,
    IdentificationParams,
    Node,
    Predicate,
    Relationship,
)
from src.constants.tasks.ingestion import (
    IngestionTaskArgs,
    IngestionTaskJsonArgs,
    IngestionTaskTextArgs,
)
from src.core.saving.ingest_groups import InvalidGroupTracking, normalize_group_tracking
from src.core.auth.scopes import extra_pat_scopes
from src.core.search.entity_info import MatchPath


def jsonable_graph_value(obj: Any) -> Any:
    try:
        from neo4j.graph import Node as NeoNode
        from neo4j.graph import Path as NeoPath
        from neo4j.graph import Relationship as NeoRel
    except Exception:
        NeoNode = NeoRel = NeoPath = tuple()
    from src.constants.kg import Node as KGNode

    if obj is None:
        return None
    if isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, KGNode):
        return obj.model_dump(mode="json")
    dump = getattr(obj, "model_dump", None)
    if callable(dump):
        try:
            return dump(mode="json")
        except Exception:
            pass
    if isinstance(obj, dict):
        return {k: jsonable_graph_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [jsonable_graph_value(v) for v in obj]
    if NeoNode and isinstance(obj, NeoNode):
        d = dict(obj)
        labels = getattr(obj, "labels", None)
        if labels is not None:
            d["_labels"] = list(labels)
        return d
    if NeoRel and isinstance(obj, NeoRel):
        d = dict(obj)
        rel_type = getattr(obj, "type", None)
        if rel_type is not None:
            d["_type"] = rel_type
        try:
            nodes_attr = getattr(obj, "nodes", None)
            if nodes_attr:
                d["_start_id"] = getattr(nodes_attr[0], "id", None)
                d["_end_id"] = getattr(nodes_attr[1], "id", None)
        except Exception:
            pass
        return d
    if NeoPath and isinstance(obj, NeoPath):
        return {
            "nodes": [jsonable_graph_value(n) for n in obj.nodes],
            "relationships": [
                jsonable_graph_value(r) for r in obj.relationships
            ],
        }
    return str(obj)


class IngestionRequestBody(IngestionTaskArgs):
    """
    Request body for the ingestion endpoint.
    """

    model_config = ConfigDict(extra="allow")
    data: Optional[
        Annotated[
            Union[IngestionTaskJsonArgs, IngestionTaskTextArgs],
            Discriminator("data_type"),
        ]
    ] = None
    status: Optional[str] = None
    error: Optional[str] = None
    page_index: Optional[int] = Field(
        default=None,
        ge=0,
        description="0-based page index from a document-parser callback.",
    )
    total_pages: Optional[int] = Field(
        default=None,
        ge=1,
        description="Total pages in the document-parser job.",
    )

    @model_validator(mode="after")
    def require_data_unless_failed_callback(self):
        if self.data is not None:
            return self
        if str(self.status or "").lower() == "failed":
            return self
        raise ValueError("data is required")


class IngestionUrlRequestBody(BaseModel):
    progressive: bool = False
    sync: bool = Field(
        default=False,
        description="Compare the site with the last synced version and ingest only what changed. Requires progressive and source_id.",
    )
    source_id: Optional[str] = Field(
        default=None, min_length=1, max_length=200, pattern=r"^[A-Za-z0-9._:-]+$",
        description="Stable identifier of the website being synced. One brain can hold several.",
    )
    approved_change: Optional[str] = Field(
        default=None, pattern=r"^[0-9a-f]{64}$",
        description="change_hash of a held sync run that the owner approved.",
    )

    url: str = Field(description="Public https URL to crawl.")
    max_pages: int = Field(
        default=10,
        ge=1,
        le=999,
        description="Maximum pages to crawl. Each cleaned page becomes one ingest job.",
    )
    allowed_domains: List[str] = Field(
        default_factory=list,
        description="Extra eTLD+1 hosts to include, max 20.",
    )
    allowed_path_prefixes: list[
        Annotated[str, StringConstraints(strip_whitespace=True, max_length=2048)]
    ] = Field(
        default_factory=list,
        max_length=20,
        description="Case-sensitive pathname prefixes. The seed must match a prefix when provided.",
    )
    group_tracking: Optional[str] = Field(
        default=None,
        description="Optional ingest-cost rollup key for this request (1-128 chars, [A-Za-z0-9._:-]).",
    )
    skip_enrichment: bool = Field(
        default=False,
        description="Persist cleaned page text and embeddings only. Skip Scout/Architect.",
    )

    @model_validator(mode="after")
    def require_sync_identity(self):
        if self.sync and not (self.progressive and self.source_id):
            raise ValueError("sync requires progressive and source_id")
        return self

    @field_validator("url")
    @classmethod
    def require_https_url(cls, value: str) -> str:
        parsed = urlparse((value or "").strip())
        if parsed.scheme != "https" or not parsed.netloc:
            raise ValueError("url must be a public https URL")
        return (value or "").strip()

    @field_validator("allowed_domains")
    @classmethod
    def validate_allowed_domains(cls, value: List[str]) -> List[str]:
        if value is None:
            return []
        if len(value) > 20:
            raise ValueError("allowed_domains accepts at most 20 hosts")
        return [item.strip() for item in value if item and str(item).strip()]

    @field_validator("allowed_path_prefixes")
    @classmethod
    def validate_allowed_path_prefixes(
        cls, value: list[str], info: ValidationInfo
    ) -> list[str]:
        for prefix in value:
            if not prefix.startswith("/") or any(char in prefix for char in "?#\\"):
                raise ValueError("Use path prefixes like /docs without a host, query, or fragment")
        if value and (url := info.data.get("url")):
            path = urlsplit(url).path or "/"
            prefixes = [prefix.rstrip("/") for prefix in value]
            if not any(path == prefix or path.startswith(prefix + "/") for prefix in prefixes):
                raise ValueError("The seed URL must match one allowed path prefix")
        return value

    @field_validator("group_tracking", mode="before")
    @classmethod
    def _normalize_group_tracking(cls, value: Any) -> Optional[str]:
        try:
            return normalize_group_tracking(value, strict=True)
        except InvalidGroupTracking as exc:
            raise ValueError(str(exc)) from exc


class CrawlSpecRequestBody(BaseModel):
    url: str = Field(description="Public https help-center root URL to re-crawl.")
    max_pages: int = Field(
        default=10,
        ge=1,
        le=999,
        description="Maximum pages to crawl. Each cleaned page becomes one ingest job.",
    )
    allowed_domains: List[str] = Field(
        default_factory=list,
        description="Extra eTLD+1 hosts to include, max 20.",
    )
    allowed_path_prefixes: list[
        Annotated[str, StringConstraints(strip_whitespace=True, max_length=2048)]
    ] = Field(
        default_factory=list,
        max_length=20,
        description="Case-sensitive pathname prefixes. The seed must match a prefix when provided.",
    )
    interval_days: int = Field(
        default=7,
        ge=1,
        le=365,
        description="Agreed re-crawl cadence in days. Default weekly.",
    )
    enabled: bool = True
    skip_enrichment: bool = False
    group_tracking: Optional[str] = Field(
        default=None,
        description="Optional ingest-cost rollup key for scheduled runs (1-128 chars, [A-Za-z0-9._:-]).",
    )

    @field_validator("url")
    @classmethod
    def require_https_url(cls, value: str) -> str:
        return IngestionUrlRequestBody.require_https_url(value)

    @field_validator("allowed_domains")
    @classmethod
    def validate_allowed_domains(cls, value: List[str]) -> List[str]:
        return IngestionUrlRequestBody.validate_allowed_domains(value)

    @field_validator("allowed_path_prefixes")
    @classmethod
    def validate_allowed_path_prefixes(
        cls, value: list[str], info: ValidationInfo
    ) -> list[str]:
        return IngestionUrlRequestBody.validate_allowed_path_prefixes(value, info)

    @field_validator("group_tracking", mode="before")
    @classmethod
    def _normalize_group_tracking(cls, value: Any) -> Optional[str]:
        return IngestionUrlRequestBody._normalize_group_tracking(value)


class IngestionStructuredDataElement(BaseModel):
    """
    Element for the structured ingestion endpoint.
    """

    json_data: dict = Field(
        default={},
        description="The data rapresenting the structured element.",
    )
    metadata: Optional[dict] = Field(
        default={},
        description="The metadata of the structured element. The information here will be appended to the entity but not analyzed.",
    )
    types: List[str] = Field(
        default=[],
        description="A list of types, used to categorize the data.",
    )
    identification_params: Optional[IdentificationParams] = Field(
        default=None,
        description="The parameters used to identify the structured element.",
    )
    textual_data: Optional[dict] = Field(
        default={},
        description="The textual descriptive data rapresenting the structured element. Could be a description, a summary, some notes, etc.",
    )


class RequestPartialNode(PartialNode):
    uuid: Optional[str] = Field(None, description="The id of the node.")
    type: str = Field(description="The type of the node.")
    labels: Optional[List[str]] = Field(
        default=None,
        description="Optional labels; defaults to [type] when omitted.",
    )
    description: Optional[str] = Field(
        default=None,
        description="The description of the node.",
    )
    properties: Optional[dict] = Field(
        default_factory=dict,
        description="The properties of the node.",
    )
    happened_at: Optional[str] = Field(
        None,
        description="The date and time the node happened at if known otherwise None. Mostly used for event nodes.",
    )

    @model_validator(mode="after")
    def default_labels_from_type(self):
        if not self.labels:
            self.labels = [self.type]
        if self.properties is None:
            self.properties = {}
        return self


class RequestPartialPredicate(PartialPredicate):
    uuid: Optional[str] = Field(None, description="The id of the relationship.")
    description: Optional[str] = Field(
        default=None,
        description="The description of the relationship.",
    )
    amount: Optional[Union[int, float]] = Field(
        None,
        description="The amount of the relationship, if it is a quantitative relationship.",
    )


class IngestionTripleSet(BaseModel):
    subject: Optional[RequestPartialNode] = Field(
        None,
        description="The optional actor of the triple.",
    )
    subj_event: Optional[RequestPartialPredicate] = Field(
        None,
        description="The optional event predicate of the triple.",
    )
    event: Optional[RequestPartialNode] = Field(
        None,
        description="The optional event node. Omit for a direct subject-predicate-object edge.",
    )
    event_obj: Optional[RequestPartialPredicate] = Field(
        None,
        description="The optional event-to-object predicate. Paired with event when present.",
    )
    object: RequestPartialNode

    @model_validator(mode="after")
    def require_event_pair_or_direct_edge(self):
        has_event = self.event is not None
        has_event_obj = self.event_obj is not None
        if has_event != has_event_obj:
            raise ValueError("event and event_obj must both be set or both omitted")
        if has_event:
            return self
        if not self.subject or not self.subj_event:
            raise ValueError(
                "direct triples require subject, subj_event, and object"
            )
        return self


class PartialNodeFilter(BaseModel):
    """
    Partial node filter model.
    """

    name: Optional[str] = Field(
        None,
        description="The name of the node to filter by.",
    )
    type: Optional[str] = Field(
        None,
        description="The type of the node to filter by.",
    )
    uuid: Optional[str] = Field(
        None,
        description="The uuid of the node to filter by.",
    )
    meta_description: Optional[str] = Field(
        None,
        description="An extra description that explains what this node is about, helpful for entity resolution.",
    )

    @model_validator(mode="after")
    def require_uuid_or_name_and_type(self):
        if self.uuid:
            return self
        if self.name and self.type:
            return self
        raise ValueError(
            "Anchor must include either uuid, or both name and type."
        )


class IngestionStructuredRequestBody(BaseModel):
    """
    Request body for the structured ingestion endpoint.
    """

    data: List[IngestionTripleSet] = Field(
        ...,
        description="The list of event-centric information triples to ingest.",
    )
    anchor: Optional[PartialNodeFilter] = Field(
        None,
        description="The related information to connect the structured data to.",
    )
    text: Optional[str] = Field(
        default=None,
        description="Additional text context for the structured data.",
    )
    mode: Optional[Literal["deterministic", "hybrid", "enrich"]] = Field(
        default=None,
        description=(
            "Ingest mode. deterministic: no LLM (triples only; UUID anchor or "
            "exact name+type match). hybrid: persist submitted triples then "
            "optionally enrich from text. enrich: same as hybrid with LLM "
            "backfill. When omitted, inferred as hybrid if text is set else "
            "deterministic."
        ),
    )
    brain_id: str = Field(
        default="default", description="The brain identifier to store the data in."
    )
    group_tracking: Optional[str] = Field(
        default=None,
        description="Optional ingest-cost rollup key for this request (1-128 chars, [A-Za-z0-9._:-]).",
    )

    @field_validator("group_tracking", mode="before")
    @classmethod
    def _normalize_group_tracking(cls, value):
        try:
            return normalize_group_tracking(value, strict=True)
        except InvalidGroupTracking as exc:
            raise ValueError(str(exc)) from exc

    @field_validator("anchor", mode="before")
    @classmethod
    def reject_string_anchor(cls, value):
        if isinstance(value, str):
            raise ValueError(
                "Anchor must be an object with uuid or name+type, not a string."
            )
        return value

    def resolved_mode(self) -> Literal["deterministic", "hybrid", "enrich"]:
        if self.mode is not None:
            return self.mode
        return "hybrid" if self.text else "deterministic"



class RetrieveRequestResponse(BaseModel):
    """
    Response for the retrieve endpoint.
    """

    data: List[TextChunk]
    observations: List[Observation]
    relationships: List[dict]
    no_match: bool | None = Field(None, description="True when no candidates survive filtering; see /retrieve/recall for ranked evidence.")
    validity_unknown_count: Optional[int] = None
    validity_unknown: Optional[List[dict[str, Any]]] = None

    @field_serializer("relationships", when_used="json")
    def _serialize_relationships(self, value: List[Any]):
        return [jsonable_graph_value(v) for v in value] if value is not None else []

    @field_serializer("validity_unknown", when_used="json")
    def _serialize_validity_unknown(self, value: Optional[List[Any]]):
        return [jsonable_graph_value(v) for v in value] if value is not None else value


class RetrievedNeighborNode(BaseModel):
    """
    Node model for the retrieve neighbors endpoint.
    """

    neighbor: Node
    relationship: Predicate
    most_common: Node
    similarity_score: float = Field(
        0.0, description="The similarity score of the neighbor to the main node."
    )


class RetrieveNeighborsRequestResponse(BaseModel):
    """
    Response for the retrieve neighbors endpoint.
    """

    count: int = Field(0, description="The number of neighbors found.")
    main_node: Node = Field(..., description="The main node of the neighbors.")
    neighbors: List[RetrievedNeighborNode]


class RetrieveNeighborsAiModeRequestBody(BaseModel):
    """
    Request body for the retrieve neighbors AI mode endpoint.
    """

    identification_params: IdentificationParams = Field(
        ...,
        description="The identification parameters of the entity to get neighbors for.",
    )
    limit: int = Field(10, description="The number of neighbors to return.")
    looking_for: Optional[list[str]] = Field(
        ...,
        description="The description of the neighbors to look for.",
    )
    brain_id: str = Field(
        default="default", description="The brain identifier to store the data in."
    )


class RetrieveNeighborsWithIdentificationParamsRequestBody(BaseModel):
    """
    Request body for the retrieve neighbors with identification params endpoint.
    """

    identification_params: IdentificationParams = Field(
        ...,
        description="The identification parameters of the entity to get neighbors for.",
    )
    limit: int = Field(10, description="The number of neighbors to return.")
    brain_id: str = Field(
        default="default", description="The brain identifier to store the data in."
    )
    look_for: Optional[str] = Field(
        None, description="Optional filter for what type of neighbors to look for."
    )
    include_rejected: bool = Field(
        False,
        description="If true, include expert-rejected facts.",
    )


class MergeBrainsRequest(BaseModel):
    brain_a: str
    brain_b: str
    output_brain_id: str


MergeOperationId = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9_-]{8,100}$")]
MergeChoice = Annotated[str, StringConstraints(min_length=1, max_length=128)]


class MergeSourceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    brain_id: str


class MergePreviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    brain_a: str
    brain_b: str


class MergeExecuteRequest(MergePreviewRequest):
    output_brain_id: str
    operation_id: MergeOperationId
    revision: MergeChoice
    preferred: Literal["a", "b"] = "a"
    decisions: dict[MergeChoice, MergeChoice] = Field(default_factory=dict)


class MergeReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    output_brain_id: str
    operation_id: MergeOperationId
    difference_id: MergeChoice
    review_revision: MergeChoice
    choice: MergeChoice


class CreateBrainRequest(BaseModel):
    """
    Request body for the create brain endpoint.
    """

    brain_id: str
    pat_scopes: list[str] = Field(default_factory=list)

    @field_validator("pat_scopes")
    @classmethod
    def _known_pat_scopes(cls, value: list[str]) -> list[str]:
        return extra_pat_scopes(value)


class AddEntityRequest(BaseModel):
    """Request model for adding a new entity to the graph."""

    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    brain_id: str = "default"
    labels: list[str] = Field(default_factory=list)
    description: Optional[str] = None
    properties: Optional[dict] = None
    identification_params: Optional[dict] = None
    metadata: Optional[dict] = None


class UpdateEntityRequest(BaseModel):
    """Request model for updating an existing entity in the graph."""

    uuid: str
    brain_id: str = "default"
    new_name: Optional[str] = None
    new_description: Optional[str] = None
    new_labels: Optional[list[str]] = None
    new_properties: Optional[dict] = None
    properties_to_remove: Optional[list[str]] = None


class AddRelationshipRequest(BaseModel):
    """Request model for adding a new relationship between two entities."""

    subject_uuid: str
    predicate_name: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1)
    ]
    predicate_description: str
    object_uuid: str
    brain_id: str = "default"


class UpdateRelationshipRequest(BaseModel):
    """Request model for updating an existing relationship's properties."""

    uuid: str
    brain_id: str = "default"
    new_properties: Optional[dict] = None
    properties_to_remove: Optional[list[str]] = None


class FactVerificationInfo(BaseModel):
    """Expert verification provenance for a retrieved fact."""

    state: Literal["unverified", "verified", "rejected"] = "unverified"
    verified_by: Optional[str] = None
    verified_at: Optional[str] = None
    verification_source: Optional[str] = None
    note: Optional[str] = None
    fact_id: Optional[str] = None
    kind: Optional[Literal["relationship", "node"]] = None


class VerifyFactRequest(BaseModel):
    """Request body for verify, reject, or reset of a fact."""

    verified_by: Optional[str] = Field(
        default=None,
        description=(
            "Ignored. Actor identity is taken from the authenticated token "
            "principal, or from a valid signed X-Usage-Context actorUserId/"
            "userId when the caller is the system PAT. Caller-supplied "
            "verified_by is not stored."
        ),
    )
    verification_source: Optional[str] = Field(
        default=None,
        description="Source, document, or reference id supporting the action.",
    )
    note: Optional[str] = Field(
        default=None,
        description="Optional note stored on the fact and in the audit history.",
    )


class FactVerificationHistoryEntry(BaseModel):
    id: str
    from_state: Literal["unverified", "verified", "rejected"]
    to_state: Literal["unverified", "verified", "rejected"]
    verified_by: Optional[str] = None
    verified_at: str
    verification_source: Optional[str] = None
    note: Optional[str] = None


class FactVerificationRecord(BaseModel):
    kind: Literal["relationship", "node"]
    fact_id: str
    name: str = ""
    description: str = ""
    verification: FactVerificationInfo
    history: List[FactVerificationHistoryEntry] = Field(default_factory=list)
    subject_uuid: Optional[str] = None
    subject_name: Optional[str] = None
    subject_labels: List[str] = Field(default_factory=list)
    object_uuid: Optional[str] = None
    object_name: Optional[str] = None
    object_labels: List[str] = Field(default_factory=list)
    labels: List[str] = Field(default_factory=list)
    interview_id: Optional[str] = None
    topic_id: Optional[str] = None
    source_key: Optional[str] = None
    source_chunk_id: Optional[str] = None
    source: Optional[str] = None
    meta_keys: dict[str, str] = Field(default_factory=dict)


class FactVerificationListResponse(BaseModel):
    facts: List[FactVerificationRecord]
    total: int
    filteredTotal: int = 0


class GetEntityInfoResponse(BaseModel):
    """Response model for the get entity info endpoint."""

    target_node: Optional[Node] = None
    path: MatchPath


class GetEntityContextResponse(BaseModel):
    """Response model for the get entity context endpoint."""

    neighborhood: list[dict]
    target_node: Optional[Node] = None
    text_contexts: list[str] = []
    natural_language_web: list[dict] = []


class GetEntitySibilingsResponse(BaseModel):
    """Response model for the get entity siblings endpoint."""

    target_node: Node
    synergies: List[EntitySynergy]
    anchors: Optional[List[Node]] = None
    potential_anchors: Optional[List[Node]] = None


class RecommendRequestBody(BaseModel):
    """Request body for event-graph recommendations."""

    target: str
    brain_id: str = "default"
    polarity: Literal["same", "opposite"] = "same"
    top_k: int = Field(20, ge=1, le=200)
    labels: Optional[List[str]] = None
    include_asymmetric: bool = True
    include_multi_interest: bool = True
    include_attribute_pref: bool = False
    diversify: bool = True
    asymmetric_direction: Literal["outbound", "inbound", "both"] = "outbound"
    exclude_seen: bool = False
    recency_half_life_days: Optional[float] = Field(None, ge=0)
    dampen_degree: bool = False
    behavior_weights: Optional[Dict[str, float]] = None


class RecommendItem(BaseModel):
    node: Node
    score: float
    connected_by: List[Node]
    channel: str


class RecommendResponse(BaseModel):
    target_node: Node
    recommendations: List[RecommendItem]


class GetEntityStatusResponse(BaseModel):
    """Response model for the get entity status endpoint."""

    node: Optional[Node] = None
    exists: bool
    has_relationships: bool
    relationships: List[Tuple[Predicate, Node]]
    observations: List[Observation]


class GetContextRequestBody(BaseModel):
    """Request body for the get context endpoint."""

    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    brain_id: str = "default"
    as_of: Optional[str] = Field(
        default=None,
        description="ISO-8601 datetime. When set, return the knowledge state valid at that instant.",
    )
    include_validity_unknown: bool = Field(
        default=False,
        description="When as_of is set, include undated facts in validity_unknown.",
    )
    annotate_conflicts: bool = Field(
        default=False,
        description="When true, mark retrieved facts that are in an open cross-source conflict.",
    )
    include_history: Optional[bool] = None
    historical_limit: int = 10
    max_facts: int = Field(40, ge=0)
    max_passages: int = 8
    context_format: Literal["full", "compact"] = Field(
        "full",
        description="Compact mode shortens only the rendered text_context.",
    )
    token_budget: int | None = Field(
        None,
        ge=1,
        le=32768,
        strict=True,
        description="Compact text_context token cap (default 3000, cl100k_base).",
    )
    compact_query_expansion: bool = Field(
        True,
        description="Enable deterministic keyword expansion for compact ranking.",
    )
    apply_fact_filter: bool = True
    use_ppr: bool = True
    sufficiency_retry: bool = False
    profile_stages: bool = False
    cross_event_bridges: int = Field(3, ge=0)
    include_rejected: bool = Field(
        False,
        description="If true, include expert-rejected facts in the response.",
    )


class GetContextTriple(BaseModel):
    """Triple for the get context endpoint."""

    identified_entity: str
    triple: Tuple[Node, Predicate, Node, Predicate, Node]
    source_chunk_ids: Optional[List[str]] = None
    source_session_ids: Optional[List[str]] = None
    open_conflicts: Optional[List[dict[str, Any]]] = None
    verification: Optional[FactVerificationInfo] = None


class GetContextResponse(BaseModel):
    """Response for the get context endpoint."""

    text_context: str
    triples: List[GetContextTriple]
    historical_context: List[str] = []
    source_passages: List[str] = []
    no_match: bool | None = Field(None, description="True when retrieval found no context; null if an incomplete search found none.")
    graph_session_ids: Optional[List[str]] = None
    temporal_conflicts: Optional[List[dict[str, Any]]] = None
    paths: Optional[List[dict[str, Any]]] = None
    topics: Optional[List[dict[str, Any]]] = None
    stage_timings: Optional[dict[str, Any]] = None
    degraded: Optional[List[str]] = None
    validity_unknown_count: Optional[int] = None
    validity_unknown: Optional[List[dict[str, Any]]] = None

    @field_serializer("validity_unknown", when_used="json")
    def _serialize_validity_unknown(self, value: Optional[List[Any]]):
        return [jsonable_graph_value(v) for v in value] if value is not None else value


class ConflictResolveRequest(BaseModel):
    winning_fact_id: Optional[str] = None
    notes: Optional[str] = None
    method: Optional[str] = "manual"


class ConflictDismissRequest(BaseModel):
    notes: Optional[str] = None


class ConflictReopenRequest(BaseModel):
    notes: Optional[str] = None


class ConflictScanRequest(BaseModel):
    use_llm: bool = False


class BrainSettingsUpdateRequest(BaseModel):
    conflict_detect: Literal["off", "scan", "scan_llm"] = Field(
        description=(
            "Ingest-time conflict detection: off (skip), scan (rule-based), "
            "or scan_llm (scan plus leftover-pair adjudication). scan_llm "
            "requires the conflicts-llm scope; the system PAT is always allowed."
        )
    )


class SearchRequestBody(BaseModel):
    query: str
    brain_id: str = "default"
    as_of: Optional[str] = Field(
        default=None,
        description="ISO-8601 datetime. When set, search the knowledge state valid at that instant.",
    )
    include_validity_unknown: bool = Field(
        default=False,
        description="When as_of is set, include undated hits in validity_unknown.",
    )
    k: int = Field(10, ge=1, le=200)
    channels: List[str] = Field(default_factory=lambda: ["passages"])
    node_labels: Optional[List[str]] = None
    community_labels: Optional[List[str]] = None
    expand: Literal["none", "neighbors"] = "none"
    fusion: Optional[Literal["rrf", "cc"]] = None
    fusion_alpha: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    rerank: Optional[str] = Field(
        default=None,
        description="none or plugin:<name>. Unknown plugin names return 400.",
    )
    mode: Literal["default", "catalog", "evidence"] = Field(
        "default",
        description="Evidence ranks current PostgreSQL passages only (up to 20 results, 4000 query characters).",
    )
    profile_stages: bool = False
    extras: Optional[Dict[str, str]] = None
    target: Optional[str] = None
    include_rejected: bool = Field(
        False,
        description="If true, include expert-rejected facts in search hits.",
    )

    @field_validator("target", mode="before")
    @classmethod
    def empty_target(cls, value):
        if value is None:
            return None
        text = str(value).strip()
        return text or None

    @field_validator("extras", mode="before")
    @classmethod
    def coerce_extras_filter(cls, value):
        if value is None or value == {}:
            return None
        if not isinstance(value, dict):
            raise ValueError("extras must be an object of string keys and values")
        return {
            str(key): str(item)
            for key, item in value.items()
            if item is not None
        } or None

    @model_validator(mode="before")
    @classmethod
    def check_evidence_keys(cls, value):
        # A misspelled filter must not silently broaden an evidence request.
        if isinstance(value, dict) and value.get("mode") == "evidence":
            if value.keys() - cls.model_fields.keys():
                raise ValueError("Unknown evidence search option.")
        return value

    @model_validator(mode="after")
    def validate_evidence(self):
        if self.mode != "evidence":
            return self
        if not self.query.strip() or len(self.query) > 4000:
            raise ValueError("Evidence queries require 1 to 4000 characters.")
        if self.k > 20:
            raise ValueError("Evidence search allows at most 20 results.")
        if (
            self.channels != ["passages"]
            or self.as_of is not None
            or self.include_validity_unknown
            or self.include_rejected
            or self.node_labels is not None
            or self.community_labels is not None
            or self.expand != "none"
            or self.fusion is not None
            or self.fusion_alpha is not None
            or self.rerank not in (None, "none")
            or self.extras is not None
            or self.target is not None
        ):
            raise ValueError("Evidence search supports only current passages without filters.")
        return self


class SearchHitScores(BaseModel):
    bm25: Optional[float] = None
    dense: Optional[float] = None
    rrf: Optional[float] = None
    cc: Optional[float] = None
    rerank: Optional[float] = None
    plugin: Optional[dict[str, float]] = None
    graph: Optional[float] = None
    personalize: Optional[float] = None


class SearchHit(BaseModel):
    id: str
    channel: str
    score: float
    scores: SearchHitScores
    snippet: str
    labels: List[str] = Field(default_factory=list)
    extras: Optional[dict[str, Any]] = None
    node_id: Optional[str] = None


class SearchResponse(BaseModel):
    hits: List[SearchHit]
    no_match: bool | None = Field(
        None, description="True for a complete search with no hits; null if a backend was partial."
    )
    stage_timings: Optional[dict[str, Any]] = None
    channel_lists: Optional[dict[str, list[str]]] = None
    facets: Optional[dict[str, dict[str, int]]] = None
    node_ids: List[str] = Field(default_factory=list)
    validity_unknown_count: Optional[int] = None
    validity_unknown: Optional[List[dict[str, Any]]] = None

    @field_serializer("validity_unknown", when_used="json")
    def _serialize_validity_unknown(self, value: Optional[List[Any]]):
        return [jsonable_graph_value(v) for v in value] if value is not None else value

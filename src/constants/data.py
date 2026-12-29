"""
File: /data.py
Created Date: Saturday October 25th 2025
Author: Christian Nonis <alch.infoemail@gmail.com>
-----
Last Modified: Sunday April 12th 2026 1:35:36 pm
Modified By: Christian Nonis <alch.infoemail@gmail.com>
-----
"""

import tomllib
import uuid
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Annotated, Any, List, Literal, Optional, Union

from pydantic import BaseModel, Field, field_validator

from src.utils.tokens import generate_pat

_PYPROJECT_PATH = Path(__file__).resolve().parent.parent.parent / "pyproject.toml"
with _PYPROJECT_PATH.open("rb") as _f:
    BRAIN_VERSION = tomllib.load(_f)["project"]["version"]


class TextChunk(BaseModel):
    """
    Text chunk model.
    """

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    text: str = Field(description="The text of the chunk.")
    metadata: Optional[dict] = None
    inserted_at: datetime = Field(
        default_factory=datetime.now,
        description="The date and time the chunk was inserted.",
    )
    brain_version: str = Field(
        description="The version of the brain when the chunk was inserted.",
        default="0.0.0",
    )


class StructuredData(BaseModel):
    """
    Structured data model.
    """

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    data: dict = Field(description="The json data rapresenting the structured element.")
    types: List[str] = Field(
        description="A list of types, used to categorize the data."
    )
    metadata: Optional[dict] = None
    inserted_at: datetime = Field(
        default_factory=datetime.now,
        description="The date and time the structured data was inserted.",
    )
    brain_version: str = Field(
        description="The version of the brain when the structured data was inserted.",
        default="0.0.0",
    )


class Observation(BaseModel):
    """
    Observation model.
    """

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    text: str = Field(description="The text of the observation.")
    metadata: Optional[dict] = None
    resource_id: str = Field(
        description="The id of the resource the observation is about."
    )
    inserted_at: datetime = Field(
        default_factory=datetime.now,
        description="The date and time the observation was inserted.",
    )


class KGChangesType(Enum):
    """
    KG changes type.
    """

    RELATIONSHIP_CREATED = "relationship_created"
    RELATIONSHIP_DEPRECATED = "relationship_deprecated"
    NODE_PROPERTIES_UPDATED = "node_properties_updated"
    RELATIONSHIP_PROPERTIES_UPDATED = "relationship_properties_updated"


class PartialNode(BaseModel):
    """
    Partial node model.
    """

    uuid: str = Field(description="The id of the node.")
    name: str = Field(description="The name of the node.")
    labels: List[str] = Field(description="The labels of the node.")
    description: Optional[str] = Field(description="The description of the node.")
    properties: dict = Field(description="The properties of the node.")


class PartialPredicate(BaseModel):
    """
    Partial relationship model.
    """

    uuid: str = Field(description="The id of the relationship.")
    name: str = Field(description="The name of the relationship.")
    description: Optional[str] = Field(
        description="The description of the relationship."
    )
    properties: Optional[dict] = Field(
        default=None, description="The properties of the relationship."
    )
    amount: Optional[Union[int, float]] = Field(
        default=None,
        description="The amount of the relationship, if it is a quantitative relationship.",
    )


class KGChangeLogRelationshipCreated(BaseModel):
    """
    KG change log relationship created model.
    """

    type: Literal[KGChangesType.RELATIONSHIP_CREATED] = Field(
        default=KGChangesType.RELATIONSHIP_CREATED,
        description="The type of the change.",
    )
    subject: PartialNode = Field(description="The subject of the relationship.")
    predicate: PartialPredicate = Field(
        description="The predicate of the relationship."
    )
    object: PartialNode = Field(description="The object of the relationship.")


class KGChangeLogRelationshipDeprecated(BaseModel):
    """
    KG change log relationship deprecated model.
    """

    type: Literal[KGChangesType.RELATIONSHIP_DEPRECATED] = Field(
        default=KGChangesType.RELATIONSHIP_DEPRECATED,
        description="The type of the change.",
    )
    subject: PartialNode = Field(description="The subject of the relationship.")
    predicate: PartialPredicate = Field(
        description="The predicate of the relationship."
    )
    object: PartialNode = Field(description="The object of the relationship.")
    new_predicate: Optional[PartialPredicate] = Field(
        description="The new predicate of the relationship."
    )


class KGChangeLogPredicateUpdatedProperty(BaseModel):
    """
    KG change log relationship updated property model.
    """

    property: str = Field(description="The property that was updated.")
    previous_value: Any = Field(description="The previous value of the property.")
    new_value: Any = Field(description="The new value of the property.")


class KGChangeLogNodePropertiesUpdated(BaseModel):
    """
    KG change log node properties updated model.
    """

    type: Literal[KGChangesType.NODE_PROPERTIES_UPDATED] = Field(
        default=KGChangesType.NODE_PROPERTIES_UPDATED,
        description="The type of the change.",
    )
    node: PartialNode = Field(description="The node that was updated.")
    properties: List[KGChangeLogPredicateUpdatedProperty] = Field(
        description="The properties that were updated."
    )


class KGChangeLogPredicatePropertiesUpdated(BaseModel):
    """
    KG change log relationship properties updated model.
    """

    type: Literal[KGChangesType.RELATIONSHIP_PROPERTIES_UPDATED] = Field(
        default=KGChangesType.RELATIONSHIP_PROPERTIES_UPDATED,
        description="The type of the change.",
    )
    predicate: PartialPredicate = Field(description="The predicate that was updated.")
    properties: List[KGChangeLogPredicateUpdatedProperty] = Field(
        description="The properties that were updated."
    )


class KGChanges(BaseModel):
    """
    KG changes model.
    """

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    type: KGChangesType = Field(description="The type of the changes.")
    change: Annotated[
        Union[
            KGChangeLogRelationshipCreated,
            KGChangeLogRelationshipDeprecated,
            KGChangeLogNodePropertiesUpdated,
            KGChangeLogPredicatePropertiesUpdated,
        ],
        Field(discriminator="type"),
    ] = Field(description="The change data, discriminated by type.")
    timestamp: datetime = Field(
        default_factory=datetime.now,
        description="The timestamp of the changes.",
    )


class Brain(BaseModel):
    """
    Model for a single brain, stored into data db
    """

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name_key: str = Field(description="The key used to identify the brain.")

    pat: str = Field(
        description="The personal access token for the brain.",
        default_factory=generate_pat,
        repr=False,
    )
    pat_scopes: list[str] = Field(
        default_factory=list,
        description=(
            "Optional extra scopes for this brain's PAT. Empty means the default "
            "brainapi scope only; verification and conflicts-llm are never implied."
        ),
    )
    conflict_detect: Literal["off", "scan", "scan_llm"] = Field(
        default="off",
        description=(
            "Ingest-time cross-source conflict detection for this brain. "
            "off: skip (default). scan: rule-based scan only. "
            "scan_llm: scan plus leftover-pair adjudication."
        ),
    )
    conflict_keys_backfill: Literal["pending", "running", "done"] = Field(
        default="pending",
        description=(
            "Persisted name_key/pred_key backfill marker for this brain. "
            "pending: not completed. running: job in progress. "
            "done: every node and relationship has a stored key."
        ),
    )
    enabled_plugins: List[str] = Field(
        default_factory=list,
        description="Plugin names this brain opted in to use. Enforced when PLUGIN_BRAIN_OPT_IN is on.",
    )
    ingest_node_policy: str = Field(
        default="atomic",
        description="Pinned ingest node policy. Immutable after brain creation.",
    )

    @field_validator("conflict_detect", mode="before")
    @classmethod
    def _normalize_conflict_detect(cls, value):
        from src.constants.conflicts import normalize_conflict_detect_mode

        return normalize_conflict_detect_mode(value)

    @field_validator("conflict_keys_backfill", mode="before")
    @classmethod
    def _normalize_conflict_keys_backfill(cls, value):
        from src.constants.conflicts import normalize_conflict_keys_backfill

        return normalize_conflict_keys_backfill(value)

from __future__ import annotations

from contextvars import ContextVar
from typing import Literal, Optional

from src.config import config

NodePolicy = Literal["atomic", "concept"]
PipelineMode = Literal["accurate", "lightweight"]

_active_node_policy: ContextVar[NodePolicy] = ContextVar(
    "ingest_node_policy", default="atomic"
)
_active_pipeline_mode: ContextVar[Optional[PipelineMode]] = ContextVar(
    "ingest_pipeline_mode", default=None
)


def validate_node_policy(value: str | None) -> NodePolicy:
    normalized = (value or "atomic").strip().lower()
    if normalized not in ("atomic", "concept"):
        raise ValueError(
            f"Invalid INGEST_NODE_POLICY: {value!r}. Expected 'atomic' or 'concept'."
        )
    return normalized  # type: ignore[return-value]


def validate_optional_pipeline_mode(value: str | None) -> Optional[PipelineMode]:
    if value is None or str(value).strip() == "":
        return None
    from src.config import validate_pipeline_mode

    return validate_pipeline_mode(str(value).strip().lower())


def get_active_node_policy() -> NodePolicy:
    return _active_node_policy.get()


def get_active_pipeline_mode() -> PipelineMode:
    pinned = _active_pipeline_mode.get()
    if pinned in ("accurate", "lightweight"):
        return pinned
    return config.pipeline_mode


def bind_ingest_policies(
    *,
    node_policy: NodePolicy = "atomic",
    pipeline_mode: Optional[PipelineMode] = None,
):
    policy_token = _active_node_policy.set(validate_node_policy(node_policy))
    pipeline_token = _active_pipeline_mode.set(
        validate_optional_pipeline_mode(pipeline_mode)
    )
    return policy_token, pipeline_token


def reset_ingest_policies(policy_token, pipeline_token) -> None:
    _active_node_policy.reset(policy_token)
    _active_pipeline_mode.reset(pipeline_token)


def resolve_brain_ingest_policies(brain) -> tuple[NodePolicy, Optional[PipelineMode]]:
    if brain is None:
        return validate_node_policy(config.ingest_node_policy), None
    node_policy = validate_node_policy(
        getattr(brain, "ingest_node_policy", None) or "atomic"
    )
    pipeline_mode = validate_optional_pipeline_mode(
        getattr(brain, "ingest_pipeline_mode", None)
    )
    return node_policy, pipeline_mode


def bind_brain_ingest_policies(brain_id: str):
    brain = None
    try:
        from src.services.data.main import data_adapter

        brain = data_adapter.get_brain(brain_id)
    except Exception:
        brain = None
    node_policy, pipeline_mode = resolve_brain_ingest_policies(brain)
    return bind_ingest_policies(node_policy=node_policy, pipeline_mode=pipeline_mode)

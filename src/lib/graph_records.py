from typing import Any, Optional

from src.constants.kg import Node


def node_from_parts(
    *,
    uuid: str,
    name: Any,
    labels: Any,
    description: Any,
    happened_at: Any,
    properties: Optional[dict],
) -> Node:
    payload = dict(properties or {})
    payload.pop("brain_id", None)
    label_list = [
        str(label)
        for label in (labels or payload.get("labels") or [])
        if str(label).strip()
    ]
    polarity = payload.get("polarity")
    extras = {}
    if polarity in ("positive", "negative", "neutral"):
        extras["polarity"] = polarity
    happened = happened_at if happened_at is not None else payload.get("happened_at")
    if happened is not None:
        happened = str(happened)
    metadata = payload.get("metadata")
    return Node(
        uuid=str(uuid),
        name=str(name if name is not None else payload.get("name") or ""),
        labels=label_list,
        description=None if description is None else str(description),
        properties={key: value for key, value in payload.items() if key != "labels"},
        happened_at=happened,
        metadata=metadata if isinstance(metadata, dict) else None,
        **extras,
    )


def relationship_from_parts(
    *,
    uuid: str,
    name: Any,
    source_uuid: str,
    target_uuid: str,
    description: Any,
    flow_key: Any,
    properties: Optional[dict],
) -> dict:
    payload = dict(properties or {})
    nested = payload.get("properties")
    props = dict(nested) if isinstance(nested, dict) else {}
    for key, value in payload.items():
        if key in {"properties", "name", "uuid", "description", "flow_key"}:
            continue
        props.setdefault(key, value)
    resolved_flow = flow_key if flow_key is not None else props.get("flow_key")
    resolved_description = description if description is not None else props.get("description")
    return {
        "uuid": str(uuid),
        "name": str(name or props.get("rel_type") or props.get("name") or ""),
        "source_uuid": str(source_uuid),
        "target_uuid": str(target_uuid),
        "description": None if resolved_description is None else str(resolved_description),
        "flow_key": None if resolved_flow is None else str(resolved_flow),
        "properties": props,
    }

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_GROUP_TRACKING_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")


def group_tracking_from_run_id(run_id: str, default: str = "bench") -> str:
    key = re.sub(r"[^A-Za-z0-9._:-]+", "-", str(run_id or "")).strip("-._:")[:128]
    return key or default


def sanitize_group_tracking(value: str | None) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if not _GROUP_TRACKING_RE.fullmatch(text):
        raise SystemExit(
            "group_tracking must be 1-128 characters matching [A-Za-z0-9._:-]"
        )
    return text


def sanitize_brain_prefix(value: str | None) -> str | None:
    if value is None:
        return None
    text = re.sub(r"[^a-zA-Z0-9]", "", str(value).strip())
    if not text:
        return None
    if not text[0].isalpha():
        raise SystemExit("brain prefix must start with a letter")
    if len(text) > 32:
        raise SystemExit("brain prefix must be at most 32 alphanumeric characters")
    return text.lower()


def reject_brain_override_with_prefix(
    override: str | None, prefix: str | None
) -> None:
    if override and prefix:
        raise SystemExit("--brain and --brain-prefix cannot be combined")


def write_group_cost(
    client: Any,
    *,
    run_dir: Path,
    group_tracking: str,
    brain_ids: list[str],
) -> Path | None:
    if not group_tracking or not brain_ids:
        return None
    payload: dict[str, Any] = {
        "group_tracking": group_tracking,
        "brains": {},
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    for brain_id in dict.fromkeys(brain_ids):
        try:
            result = client.get_ingest_group(group_tracking, brain_id)
            payload["brains"][brain_id] = result.data
        except Exception as exc:
            payload["brains"][brain_id] = {"error": str(exc)}
    path = run_dir / "group_cost.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path

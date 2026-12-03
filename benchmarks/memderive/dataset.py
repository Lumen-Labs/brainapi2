from __future__ import annotations

import json
import os
import shutil
import tarfile
import zipfile
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

from memderive.config import DATASET_SOURCE, Settings
from memderive.mock_world import mock_world

USER_AGENT = "brainapi2-memderive-harness/0.1"
WORLD_HINTS = ("chronicle.jsonl", "queries.jsonl", "gold.json")


def dataset_present(root: Path) -> bool:
    if not root.exists():
        return False
    for dirpath, _dirnames, filenames in os.walk(root):
        names = set(filenames)
        if all(name in names for name in WORLD_HINTS):
            return True
    return False


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    request = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=60) as response, dest.open("wb") as handle:
        shutil.copyfileobj(response, handle)


def _extract_archive(archive: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(dest)
        return
    if tarfile.is_tarfile(archive):
        with tarfile.open(archive) as tf:
            tf.extractall(dest)
        return
    raise RuntimeError(f"Unrecognized archive: {archive}")


def download_dataset(settings: Settings, *, dest: Path | None = None) -> Path:
    target = dest or settings.dataset_dir
    if dataset_present(target):
        return target
    target.mkdir(parents=True, exist_ok=True)
    urls = []
    if settings.dataset_url:
        urls.append(settings.dataset_url)
    source = settings.dataset_url or DATASET_SOURCE
    if source.rstrip("/").endswith(".zip") or source.rstrip("/").endswith(".tar.gz"):
        pass
    else:
        urls.extend(
            [
                source.rstrip("/") + "/archive/refs/heads/main.zip",
                source.rstrip("/") + "/archive/main.zip",
                "https://anonymous.4open.science/api/repo/DeriveMem-67C6/zip",
            ]
        )
    errors: list[str] = []
    for url in urls:
        if "anonymous.4open.science/r/DeriveMem-67C6" == url.rstrip("/"):
            continue
        archive = target / "_download.bin"
        try:
            _download(url, archive)
            _extract_archive(archive, target)
            archive.unlink(missing_ok=True)
            if dataset_present(target):
                return target
            errors.append(f"{url}: extracted but world files not found")
        except Exception as exc:
            errors.append(f"{url}: {exc}")
            archive.unlink(missing_ok=True)
    raise RuntimeError(
        "Could not download DeriveMem from the original source. "
        "The anonymous mirror is often behind a browser challenge. "
        f"Download {DATASET_SOURCE} yourself, then set MEMDERIVE_DATASET_DIR "
        "to the extracted tree (worlds under benchmark/data/<world>/ with "
        "chronicle.jsonl, queries.jsonl, gold.json). "
        "This harness does not vendor the release. Attempts: "
        + "; ".join(errors)
    )


def load_official_world(root: Path, world_id: str) -> dict[str, Any]:
    world_dir = None
    for dirpath, _dirnames, filenames in os.walk(root):
        if Path(dirpath).name == world_id and "chronicle.jsonl" in filenames:
            world_dir = Path(dirpath)
            break
    if world_dir is None:
        raise FileNotFoundError(f"World {world_id!r} not found under {root}")
    events = _read_jsonl(world_dir / "chronicle.jsonl")
    queries = _read_jsonl(world_dir / "queries.jsonl")
    gold = _read_json(world_dir / "gold.json")
    checkpoints_path = world_dir / "checkpoints.jsonl"
    checkpoints = _read_jsonl(checkpoints_path) if checkpoints_path.exists() else []
    return normalize_world(
        {
            "world_id": world_id,
            "source": str(world_dir),
            "events": events,
            "queries": queries,
            "gold": gold,
            "checkpoints": checkpoints,
        }
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _event_from_raw(raw: dict[str, Any], index: int) -> dict[str, Any]:
    event_id = str(raw.get("id") or raw.get("event_id") or f"e{index}")
    timestamp = str(
        raw.get("t")
        or raw.get("time")
        or raw.get("timestamp")
        or raw.get("observation_time")
        or ""
    )
    text = str(raw.get("text") or raw.get("record") or raw.get("r") or "")
    return {"id": event_id.lower(), "t": timestamp, "text": text, "raw": raw}


def _query_from_raw(raw: dict[str, Any], gold: dict[str, Any] | None) -> dict[str, Any]:
    query_id = str(raw.get("id") or raw.get("query_id") or "")
    gold_row = (gold or {}).get(query_id) if isinstance(gold, dict) else None
    if gold_row is None and isinstance(gold, dict):
        gold_row = gold.get("queries", {}).get(query_id) if isinstance(gold.get("queries"), dict) else raw
    payload = dict(raw)
    if isinstance(gold_row, dict):
        payload.update({k: v for k, v in gold_row.items() if k not in payload or payload.get(k) in (None, "")})
    answer = payload.get("gold_answer")
    if answer is None:
        answer = payload.get("answer") or payload.get("y")
    label = payload.get("gold_label") or payload.get("label") or payload.get("l") or "answerable"
    support = payload.get("support") or payload.get("S") or []
    witnesses = payload.get("witnesses") or payload.get("W") or []
    if witnesses and witnesses and not isinstance(witnesses[0], list):
        witnesses = [witnesses]
    return {
        "id": query_id,
        "question": str(payload.get("question") or payload.get("text") or ""),
        "as_of": payload.get("as_of") or payload.get("tau") or payload.get("cutoff"),
        "gold_label": label,
        "gold_answer": answer,
        "gold_type": payload.get("gold_type") or payload.get("type") or "entity",
        "aliases": list(payload.get("aliases") or []),
        "support": [str(item).lower() for item in support],
        "witnesses": [[str(item).lower() for item in group] for group in witnesses],
        "family": payload.get("family") or payload.get("query_family") or "",
        "kind": payload.get("change_kind") or payload.get("kind"),
        "raw": raw,
    }


def normalize_world(raw: dict[str, Any]) -> dict[str, Any]:
    gold = raw.get("gold") if isinstance(raw.get("gold"), dict) else {}
    events = [_event_from_raw(item, i) for i, item in enumerate(raw.get("events") or [], start=1)]
    queries = [_query_from_raw(item, gold) for item in (raw.get("queries") or [])]
    return {
        "suite_version": raw.get("suite_version") or "official",
        "world_id": raw.get("world_id") or "world",
        "source": raw.get("source") or DATASET_SOURCE,
        "events": events,
        "queries": queries,
        "checkpoints": raw.get("checkpoints") or [],
        "transitions": raw.get("transitions") or [],
        "license": raw.get("license"),
    }


def load_world(settings: Settings, *, mock: bool, world_id: str | None = None) -> dict[str, Any]:
    if mock:
        return mock_world()
    root = settings.dataset_dir
    if not dataset_present(root):
        raise FileNotFoundError(
            f"DeriveMem data not found at {root}. Run: python -m memderive download"
        )
    chosen = world_id or "tripops_w1"
    return load_official_world(root, chosen)

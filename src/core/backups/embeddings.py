from __future__ import annotations

import inspect
import json
import sqlite3
import statistics
from contextlib import closing
from itertools import islice
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from brain_archive import Repository

from src.config import config
from src.constants.embeddings import EMBEDDING_STORES_SIZES, Vector
from src.core.backups.errors import BackupError
from src.core.backups.jobs import RunningJob

PROBE_SAMPLE = 16
PROBE_MIN_COSINE = 0.9
BATCH = 128
OWNER_STREAMS = {
    "vectors.nodes": "nodes",
    "vectors.relationships": "edges",
    "vectors.data": "chunks",
}
FALLBACK_KEYS = {
    "vectors.nodes": ("name",),
    "vectors.relationships": ("predicate",),
    "vectors.data": ("text",),
    "vectors.triplets": ("description", "text", "predicate"),
    "vectors.observations": ("text",),
}


def current_embedding_model() -> str:
    settings = {
        "ollama": lambda: config.embeddings.local_model,
        "azure": lambda: config.azure.embedding_model,
        "openai": lambda: config.openai.embedding_model,
        "gcp_vertex": lambda: config.gcp.embedding_model,
        "amazon_bedrock": lambda: config.bedrock.embedding_model,
        "gemini": lambda: config.gemini.embedding_model,
        "voyage": lambda: config.voyage.embedding_model,
        "cohere": lambda: config.cohere.embedding_model,
    }
    return settings[config.embeddings_provider]() or "unknown"


def _first_text(*values: Any) -> str:
    return next((str(value).strip() for value in values if str(value or "").strip()), "")


def _owner_text(stream: str, record: dict) -> str:
    if stream == "chunks":
        return record["text"]
    data = record["props"]["data"]
    nested = data.get("properties")
    nested = nested if isinstance(nested, dict) else {}
    if stream == "nodes":
        return _first_text(data.get("search_text"), nested.get("search_text"), record["name"])
    return _first_text(data.get("description"), nested.get("description"), record["type"])


class SourceTexts:
    def __init__(self, repository: Repository, snapshot_id: str, streams: set[str]) -> None:
        self.repository = repository
        self.snapshot_id = snapshot_id
        self.streams = streams
        self.path = Path(repository.root) / "texts.sqlite"

    def __enter__(self) -> "SourceTexts":
        self.path.unlink(missing_ok=True)
        self.database = sqlite3.connect(self.path)
        self.database.execute("PRAGMA journal_mode = OFF")
        self.database.execute(
            "CREATE TABLE texts (stream TEXT, id TEXT, text TEXT, PRIMARY KEY (stream, id)) "
            "WITHOUT ROWID"
        )
        for stream in sorted(set(OWNER_STREAMS.values()) & self.streams):
            self.database.executemany(
                "INSERT INTO texts VALUES (?, ?, ?)",
                (
                    (stream, record["id"], _owner_text(stream, record))
                    for record in self.repository.read(self.snapshot_id, stream)
                ),
            )
        if "edges" in self.streams:
            self.database.executemany(
                "INSERT OR IGNORE INTO texts VALUES ('endpoints', ?, ?)",
                (
                    (
                        json.dumps([record["source"], record["target"], record["type"]]),
                        _owner_text("edges", record),
                    )
                    for record in self.repository.read(self.snapshot_id, "edges")
                ),
            )
        return self

    def __exit__(self, *_: Any) -> None:
        self.database.close()
        self.path.unlink(missing_ok=True)

    def _lookup(self, stream: str, identity: str) -> str:
        with closing(
            self.database.execute(
                "SELECT text FROM texts WHERE stream = ? AND id = ?", (stream, identity)
            )
        ) as rows:
            row = rows.fetchone()
        return row[0] if row and row[0].strip() else ""

    def find(self, stream: str, record: dict) -> str:
        owner = OWNER_STREAMS.get(stream)
        text = self._lookup(owner, record["owner"]) if owner and record["owner"] else ""
        if text:
            return text
        data = record["props"]["data"]
        data = data if isinstance(data, dict) else {}
        nodes = data.get("node_ids")
        if stream in {"vectors.relationships", "vectors.triplets"} and isinstance(nodes, list):
            if len(nodes) >= 2:
                endpoints = json.dumps([nodes[0], nodes[1], data.get("predicate")])
                text = self._lookup("endpoints", endpoints)
                if text:
                    return text
        return _first_text(*(data.get(key) for key in FALLBACK_KEYS[stream]))


def embed_for_store(texts: list[str], store: str) -> list[Vector]:
    from src.core.instances import embeddings_adapter

    client = embeddings_adapter.embeddings
    if "store" in inspect.signature(client.embed_texts).parameters:
        return [
            Vector(id="", embeddings=values, metadata={})
            for values in client.embed_texts(texts, store=store)
        ]
    return embeddings_adapter.embed_texts(texts)


def _embed(texts: list[str], stream: str, dimensions: int) -> dict[str, np.ndarray]:
    unique = list(dict.fromkeys(texts))
    result = embed_for_store(unique, stream.removeprefix("vectors."))
    vectors = [np.asarray(item.embeddings or [], dtype="<f4") for item in result]
    if len(vectors) != len(unique) or any(
        vector.shape != (dimensions,) or not np.isfinite(vector).all() for vector in vectors
    ):
        raise BackupError(
            "EMBEDDING_FAILED",
            "The embedding provider did not return usable vectors.",
            "Check the embedding provider settings and quota, then retry the import.",
            status_code=502,
        )
    return dict(zip(unique, vectors))


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    size = float(np.linalg.norm(left) * np.linalg.norm(right))
    return float(np.dot(left, right)) / size if size else 0.0


def _probe(
    repository: Repository, snapshot_id: str, spaces: list[dict]
) -> float | None:
    streams = {item["name"] for item in repository.manifest(snapshot_id)["streams"]}
    with SourceTexts(repository, snapshot_id, streams) as texts:
        for space in spaces:
            stream = space["stream"]
            found = ((texts.find(stream, r), r) for r in repository.read(snapshot_id, stream))
            sample = list(islice(((text, r) for text, r in found if text), PROBE_SAMPLE))
            if not sample:
                continue
            try:
                fresh = _embed([text for text, _ in sample], stream, space["dimensions"])
            except BackupError:
                return None
            return statistics.median(
                _cosine(np.asarray(record["embedding"], dtype="<f4"), fresh[text])
                for text, record in sample
            )
    return None


def _reembedded(
    texts: SourceTexts, stream: str, dimensions: int, skipped: dict
) -> Iterator[dict]:
    records = texts.repository.read(texts.snapshot_id, stream)
    while batch := list(islice(records, BATCH)):
        found = [(record, texts.find(stream, record)) for record in batch]
        usable = [(record, text) for record, text in found if text]
        skipped[stream] = skipped.get(stream, 0) + len(batch) - len(usable)
        if not usable:
            continue
        fresh = _embed([text for _, text in usable], stream, dimensions)
        for record, text in usable:
            yield {**record, "embedding": fresh[text]}


def match_embeddings(
    repository: Repository,
    snapshot_id: str,
    *,
    reembed: bool,
    job: RunningJob,
) -> tuple[str, dict]:
    manifest = repository.manifest(snapshot_id)
    counts = {item["name"]: item["count"] for item in manifest["streams"]}
    spaces = [space for space in manifest["spaces"] if counts[space["stream"]]]
    model = current_embedding_model()
    source_models = sorted({space["model"] for space in spaces})
    report: dict[str, Any] = {
        "action": "copied",
        "source_models": source_models,
        "model": model,
        "count": sum(counts[space["stream"]] for space in spaces),
    }
    if not spaces:
        return snapshot_id, {**report, "action": "none"}

    sizes = {space["stream"]: EMBEDDING_STORES_SIZES[space["stream"][8:]] for space in spaces}
    same_size = all(space["dimensions"] == sizes[space["stream"]] for space in spaces)
    if same_size and source_models == [model] and model != "unknown":
        return snapshot_id, report
    similarity = None
    if same_size:
        job.update(stage="comparing embedding models")
        similarity = _probe(repository, snapshot_id, spaces)
        if similarity is not None and similarity >= PROBE_MIN_COSINE:
            return snapshot_id, {**report, "similarity": round(similarity, 4)}
    if not reembed:
        raise BackupError(
            "EMBEDDING_MODEL_MISMATCH",
            "The archive was made with another embedding model, so its vectors "
            "cannot be searched here.",
            "Use the archive's model on this server, or import again with reembed=true. "
            "That embeds every text again, and your embedding provider charges for it.",
            details={
                "source": {space["stream"][8:]: space["dimensions"] for space in spaces},
                "source_models": source_models,
                "target": {stream[8:]: size for stream, size in sizes.items()},
                "target_model": model,
                "similarity": similarity,
                "vectors_to_embed": report["count"],
            },
        )

    skipped: dict[str, int] = {}
    vector_streams = {space["stream"] for space in spaces}

    def source(name: str) -> Iterator[dict]:
        if name not in vector_streams:
            return repository.read(snapshot_id, name)
        job.update(stage=f"embedding {name}")
        records = _reembedded(texts, name, sizes[name], skipped)
        return job.count(f"embedded {name[8:]}", records)

    with SourceTexts(repository, snapshot_id, set(counts)) as texts:
        renewed = repository.write_brain(
            {
                item["name"]: (item["kind"], lambda name=item["name"]: source(name))
                for item in manifest["streams"]
            },
            source=manifest["source"],
            brain=manifest["brain"],
            consistency=manifest["consistency"],
            excluded=manifest["excluded"],
            parent=snapshot_id,
            spaces=[
                {**space, "model": model, "dimensions": sizes.get(space["stream"], space["dimensions"])}
                for space in manifest["spaces"]
            ],
        )
    written = {item["name"]: item["count"] for item in repository.manifest(renewed)["streams"]}
    return renewed, {
        **report,
        "action": "reembedded",
        "count": sum(written[name] for name in vector_streams),
        "skipped_without_text": sum(skipped.values()),
    }

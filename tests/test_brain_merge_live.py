from __future__ import annotations

import asyncio
import os
import socket
from pathlib import Path

import pytest

BRAIN_A = "mergefixa"
BRAIN_B = "mergefixb"
BRAIN_OUT = "mergefixout"
FIXTURE_IDS = (BRAIN_A, BRAIN_B, BRAIN_OUT)
ALPHA_TEXT = "alpha memory"
BETA_TEXT = "beta memory"
SHARED_PERSON = "known person"


def _env_values() -> dict[str, str]:
    root = Path(__file__).resolve().parents[1]
    env_name = os.getenv("ENV")
    path = root / (f".env.{env_name}" if env_name else ".env")
    values: dict[str, str] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            key, raw = stripped.split("=", 1)
            values[key] = raw.strip().strip('"').strip("'")
    if os.getenv("ENV"):
        return {**os.environ, **values}
    return {**values, **dict(os.environ)}


def _open(host: str | None, port: str | None) -> bool:
    if not host or not port:
        return False
    sock = socket.socket()
    sock.settimeout(1.5)
    try:
        sock.connect((host, int(port)))
        return True
    except OSError:
        return False
    finally:
        sock.close()


def _unreachable(env: dict[str, str]) -> list[str]:
    graph_db = env.get("GRAPH_DB", "neo4j")
    data_db = env.get("DATA_DB", "mongo")
    vector_db = env.get("VECTOR_DB", "milvus")
    checks = [("redis", env.get("REDIS_HOST"), env.get("REDIS_PORT"))]
    if graph_db == "neo4j":
        checks.append(("neo4j", env.get("NEO4J_HOST"), env.get("NEO4J_PORT")))
    else:
        checks.append(("postgres", env.get("POSTGRES_HOST"), env.get("POSTGRES_PORT")))
    if data_db == "mongo":
        checks.append(("mongo", env.get("MONGO_HOST"), env.get("MONGO_PORT")))
    elif data_db == "postgresql":
        checks.append(("postgres", env.get("POSTGRES_HOST"), env.get("POSTGRES_PORT")))
    if vector_db == "milvus":
        checks.append(("milvus", env.get("MILVUS_HOST"), env.get("MILVUS_PORT")))
    elif vector_db == "postgresql":
        checks.append(("postgres", env.get("POSTGRES_HOST"), env.get("POSTGRES_PORT")))
    missing = []
    seen = set()
    for name, host, port in checks:
        if (name, host, port) in seen:
            continue
        seen.add((name, host, port))
        if not _open(host, port):
            missing.append(f"{name} at {host or '?'}:{port or '?'}")
    if env.get("MODELS_MODE") not in {"local", "remote"}:
        missing.append("MODELS_MODE is not set to local or remote")
    elif env.get("MODELS_MODE") == "local" and not _open(
        env.get("OLLAMA_HOST"), env.get("OLLAMA_PORT")
    ):
        missing.append(
            f"ollama at {env.get('OLLAMA_HOST') or '?'}:{env.get('OLLAMA_PORT') or '?'}"
        )
    return missing


def _page(method, brain_id: str) -> list:
    rows = []
    offset = 0
    while True:
        page = list(method(brain_id, limit=200, offset=offset) or [])
        if not page:
            break
        rows.extend(page)
        if len(page) < 200:
            break
        offset += len(page)
    return rows


def _embed_map(embeddings, texts: list[str]) -> dict[str, list[float]]:
    vectors = embeddings.embed_texts(texts)
    mapped = {}
    for text, vector in zip(texts, vectors):
        floats = list(getattr(vector, "embeddings", None) or [])
        if not floats:
            raise RuntimeError(f"The embedding provider returned an empty vector for {text}")
        mapped[text] = floats
    return mapped


def _node(uuid: str, name: str, labels: list[str], description: str, happened_at=None, **properties):
    from src.constants.kg import Node

    return Node(
        uuid=uuid,
        name=name,
        labels=labels,
        description=description,
        happened_at=happened_at,
        properties=properties,
    )


def _vector(uuid: str, embeddings: list[float], **metadata):
    from src.constants.embeddings import Vector

    return Vector(
        id=uuid,
        embeddings=embeddings,
        metadata={"uuid": uuid, **metadata},
    )


def _write_brain(data, graph, vectors, embeddings, brain_id: str, passage: str, nodes, edges):
    from src.constants.data import TextChunk
    from src.constants.kg import Predicate

    chunk = TextChunk(id=f"chunk-{brain_id}", text=passage)
    data.save_text_chunk(chunk, brain_id)
    graph.add_nodes(nodes, brain_id)
    by_uuid = {node.uuid: node for node in nodes}
    for source_uuid, name, target_uuid, description in edges:
        graph.add_relationship(
            by_uuid[source_uuid],
            Predicate(name=name, description=description),
            by_uuid[target_uuid],
            brain_id,
        )
    texts = []
    for node in nodes:
        if node.labels == ["event"]:
            continue
        texts.append(node.properties.get("search_text") or node.name)
    texts.append(passage)
    embedded = _embed_map(embeddings, texts)
    node_vectors = []
    for node in nodes:
        if node.labels == ["event"]:
            continue
        text = node.properties.get("search_text") or node.name
        node_vectors.append(_vector(node.uuid, embedded[text], name=node.name))
    vectors.add_vectors(node_vectors, "nodes", brain_id)
    vectors.add_vectors(
        [_vector(chunk.id, embedded[passage], resource_id=chunk.id)],
        "data",
        brain_id,
    )
    _flush_vectors(vectors)


def _flush_vectors(vectors) -> None:
    store = getattr(vectors, "vector_store", None)
    clients = getattr(store, "_clients", None) or {}
    for client in clients.values():
        flush = getattr(client, "flush", None)
        if flush is None:
            continue
        for name in ("nodes", "data"):
            try:
                flush(collection_name=name)
            except TypeError:
                try:
                    flush(name)
                except Exception:
                    return
            except Exception:
                return


def _delete_fixtures(lifecycle) -> None:
    for brain_id in FIXTURE_IDS:
        try:
            lifecycle.delete(brain_id)
        except Exception:
            continue


def _run() -> dict:
    from src.core.instances import embeddings_adapter, graph_adapter, vector_store_adapter
    from src.services.api.controllers.retrieve import retrieve_data
    from src.services.api.controllers.system import (
        get_brain_lifecycle_service,
        get_brain_merge_service,
    )
    from src.services.data.main import data_adapter

    lifecycle = get_brain_lifecycle_service()
    _delete_fixtures(lifecycle)
    try:
        data_adapter.create_brain(BRAIN_A, "atomic", None)
        data_adapter.create_brain(BRAIN_B, "atomic", None)
        alice_a = _node("a-alice", "Alice", ["person"], "from a", source_chunk_ids=["chunk-mergefixa"])
        bob = _node("a-bob", "Bob", ["person"], "bob", search_text=SHARED_PERSON)
        purchase_a = _node("e1", "Purchase", ["event"], "january", happened_at="2024-01-01")
        alice_b = _node("b-alice", "alice", ["person"], "from b", source_chunk_ids=["chunk-mergefixb"])
        robert = _node("b-robert", "Robert", ["person"], "robert", search_text=SHARED_PERSON)
        purchase_b = _node("e2", "Purchase", ["event"], "february", happened_at="2024-02-01")
        _write_brain(
            data_adapter,
            graph_adapter,
            vector_store_adapter,
            embeddings_adapter,
            BRAIN_A,
            ALPHA_TEXT,
            [alice_a, bob, purchase_a],
            [("a-alice", "KNOWS", "a-bob", "knows")],
        )
        _write_brain(
            data_adapter,
            graph_adapter,
            vector_store_adapter,
            embeddings_adapter,
            BRAIN_B,
            BETA_TEXT,
            [alice_b, robert, purchase_b],
            [("b-alice", "LIKES", "b-robert", "likes")],
        )
        source_uuids = {
            BRAIN_A: {node.uuid for node in _page(graph_adapter.page_nodes, BRAIN_A)},
            BRAIN_B: {node.uuid for node in _page(graph_adapter.page_nodes, BRAIN_B)},
        }
        report = get_brain_merge_service().merge(BRAIN_A, BRAIN_B, BRAIN_OUT)
        output_nodes = _page(graph_adapter.page_nodes, BRAIN_OUT)
        output_edges = _page(graph_adapter.page_relationships, BRAIN_OUT)
        alpha = asyncio.run(retrieve_data(ALPHA_TEXT, 10, "", BRAIN_OUT))
        beta = asyncio.run(retrieve_data(BETA_TEXT, 10, "", BRAIN_OUT))
        return {
            "lifecycle": lifecycle,
            "data": data_adapter,
            "report": report,
            "output_nodes": output_nodes,
            "output_edges": output_edges,
            "source_uuids": source_uuids,
            "alpha_texts": [chunk.text for chunk in alpha.data],
            "beta_texts": [chunk.text for chunk in beta.data],
            "sources_present": (
                data_adapter.get_brain(BRAIN_A) is not None
                and data_adapter.get_brain(BRAIN_B) is not None
            ),
        }
    finally:
        _delete_fixtures(lifecycle)


@pytest.mark.live
def test_live_merge_unifies_the_graph_and_returns_both_passages():
    missing = _unreachable(_env_values())
    if missing:
        pytest.skip("live merge did not run: " + "; ".join(missing))

    result = _run()
    report = result["report"]
    nodes = {node.uuid: node for node in result["output_nodes"]}
    purchases = [node for node in nodes.values() if "event" in {label.lower() for label in node.labels}]
    alice_edges = {
        edge["name"]
        for edge in result["output_edges"]
        if edge["source_uuid"] == "a-alice"
    }
    near = {
        (item["brain_a_uuid"], item["brain_b_uuid"])
        for item in report["near_misses"]
    }
    collapse = next(item for item in report["collapsed"] if item["name"].lower() == "alice")

    assert report["nodes_out"] == report["nodes_in"] - 1
    assert collapse["survivor_uuid"] == "a-alice"
    assert {item["uuid"] for item in collapse["sources"]} == {"a-alice", "b-alice"}
    assert nodes["a-alice"].uuid == "a-alice"
    assert "b-alice" not in nodes
    assert {node.uuid for node in purchases} == {"e1", "e2"}
    assert {"KNOWS", "LIKES"} <= alice_edges
    assert ("a-bob", "b-robert") in near
    assert "a-bob" in nodes and "b-robert" in nodes
    assert result["source_uuids"][BRAIN_A] == {"a-alice", "a-bob", "e1"}
    assert result["source_uuids"][BRAIN_B] == {"b-alice", "b-robert", "e2"}
    assert result["sources_present"] is True
    assert report["embedding_action"] == "copied"
    assert ALPHA_TEXT in result["alpha_texts"]
    assert BETA_TEXT in result["beta_texts"]
    for brain_id in FIXTURE_IDS:
        assert result["data"].get_brain(brain_id) is None

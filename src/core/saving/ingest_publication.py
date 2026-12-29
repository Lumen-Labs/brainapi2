"""Replay a staged unit after the caller has acquired the brain publication gate."""

import base64
import hashlib
import json
import logging
import struct

from src.constants.data import Observation, StructuredData, TextChunk
from src.constants.embeddings import Vector
from src.constants.kg import Node, Predicate
from src.core.saving import ingest_cancellation, ingest_staging
from src.core.saving.batch_resolve_lock import identity_checkpoint
from src.core.saving.identity import merge_source_chunk_ids
from src.core.saving.ingest_batch import ingest_phase
from src.core.saving.ingest_staged_output import (
    discard_outputs,
    load_output,
    replace_output_operations,
)
from src.core.saving.ingest_staging import (
    abort_publish_rollback,
    advance_publication,
    finish_publication,
    graph_touch,
    graph_touches,
    mark_rollback_done,
    next_publication_unit,
    publication_operation_id,
    record_graph_touch,
    record_revision_publication_check,
    rollback_done_ids,
    set_rollback_reason,
    units_to_unpublish,
    update_graph_touch,
)


logger = logging.getLogger(__name__)

_DATA_OPERATIONS = {
    "save_text_chunk": ("text_chunks", "text_chunk", TextChunk),
    "save_observations": ("observations", "observations", Observation),
    "save_structured_data": ("structured_data", "structured_data", StructuredData),
}
_DATA_TABLES = {
    "text_chunks": "data_text_chunks",
    "observations": "data_observations",
    "structured_data": "data_structured_data",
}
_GRAPH_INDEX_METHODS = {
    "refresh_hub_bridges_for_entities",
    "rebuild_hub_bridge_index",
    "rebuild_topic_index",
}


def replay_data_operation(client, brain_id, operation):
    """Replay supported data writes using stable document identities."""
    method = operation["method"]
    if method == "mark_text_chunks_superseded":
        args = operation["args"]
        client.mark_text_chunks_superseded(
            args["ids"],
            args["superseded_at"],
            brain_id,
            superseded_by=args.get("superseded_by"),
            valid_to=args.get("valid_to"),
        )
        return
    name, argument, model = _DATA_OPERATIONS[method]
    value = operation["args"][argument]
    records = (
        [model.model_validate(item) for item in value]
        if method == "save_observations"
        else [model.model_validate(value)]
    )
    mongo_collection = getattr(client, "get_collection", None)
    if callable(mongo_collection):
        collection = mongo_collection(name, database=brain_id)
        for record in records:
            document = record.model_dump(mode="json")
            collection.update_one(
                {"_id": record.id}, {"$setOnInsert": document}, upsert=True
            )
            stored = collection.find_one({"_id": record.id})
            if stored is None or any(stored.get(key) != value for key, value in document.items()):
                raise ValueError("Staged data conflicts with an existing record")
        return
    getattr(client, method)(
        brain_id=brain_id,
        **{argument: records if method == "save_observations" else records[0]},
    )


def _record_matches(stored, document):
    return stored is not None and all(stored.get(key) == value for key, value in document.items())


def _rollback_postgres_data(client, brain_id, table, records):
    with client._brain_connection(brain_id) as conn:
        with conn.cursor() as cur:
            for record in records:
                document = record.model_dump(mode="json")
                cur.execute(f"SELECT document FROM {table} WHERE id = %s", (record.id,))
                row = cur.fetchone()
                stored = None if row is None else row[0]
                if isinstance(stored, str):
                    stored = json.loads(stored)
                if not _record_matches(stored, document):
                    continue
                cur.execute(f"DELETE FROM {table} WHERE id = %s", (record.id,))
        conn.commit()


def rollback_data_operation(client, brain_id, operation):
    method = operation["method"]
    if method == "mark_text_chunks_superseded":
        raise ValueError("Staged supersession has no safe inverse")
    name, argument, model = _DATA_OPERATIONS[method]
    value = operation["args"][argument]
    records = (
        [model.model_validate(item) for item in value]
        if method == "save_observations"
        else [model.model_validate(value)]
    )
    mongo_collection = getattr(client, "get_collection", None)
    if callable(mongo_collection):
        collection = mongo_collection(name, database=brain_id)
        for record in records:
            document = record.model_dump(mode="json")
            stored = collection.find_one({"_id": record.id})
            if not _record_matches(stored, document):
                continue
            collection.delete_one({"_id": record.id})
        return
    if callable(getattr(client, "_brain_connection", None)) and name in _DATA_TABLES:
        _rollback_postgres_data(client, brain_id, _DATA_TABLES[name], records)
        return
    raise ValueError("Staged data rollback requires a collection or SQL data client")


def assign_publication_ids(operation_id, operations):
    from src.core.saving.identity import publication_item_id

    assigned = []
    item_index = 0
    for operation in operations:
        if not isinstance(operation, dict):
            assigned.append(operation)
            continue
        args = dict(operation.get("args") or {})
        if operation.get("adapter") == "vector" and operation.get("method") == "add_vectors":
            vectors = []
            for vector in args.get("vectors") or []:
                vector = dict(vector)
                if not vector.get("id"):
                    vector["id"] = publication_item_id("vector", operation_id, item_index)
                item_index += 1
                vectors.append(vector)
            args["vectors"] = vectors
            operation = {**operation, "args": args}
        elif operation.get("adapter") == "graph" and operation.get("method") == "add_nodes":
            nodes = []
            for node in args.get("nodes") or []:
                node = dict(node)
                if not node.get("uuid"):
                    node["uuid"] = publication_item_id("node", operation_id, item_index)
                item_index += 1
                nodes.append(node)
            args["nodes"] = nodes
            operation = {**operation, "args": args}
        assigned.append(operation)
    return assigned


def replay_vector_operation(client, brain_id, operation):
    args = operation["args"]
    if operation["method"] == "remove_vectors":
        client.remove_vectors(args["ids"], args["store"], brain_id)
        return
    if operation["method"] != "add_vectors":
        raise ValueError("Unsupported staged vector operation")
    vectors = [Vector.model_validate(item) for item in args["vectors"]]
    upsert = getattr(client, "upsert_staged_vectors", client.add_vectors)
    upsert(vectors, args["store"], brain_id)


def _vector_store_key(vector_id):
    from src.lib.postgresql.vectors import string_to_int64

    text = str(vector_id)
    return int(text) if text.lstrip("-").isdigit() else string_to_int64(text)


def _embedding_values(embeddings):
    if embeddings is None:
        return None
    if hasattr(embeddings, "tolist"):
        embeddings = embeddings.tolist()
    return [float(value) for value in embeddings]


def _pack_embeddings(embeddings):
    values = _embedding_values(embeddings)
    if values is None:
        return None
    return base64.b64encode(struct.pack(f"{len(values)}f", *values)).decode("ascii")


def _unpack_embeddings(prior):
    packed = (prior or {}).get("embeddings_f32")
    if packed:
        raw = base64.b64decode(packed)
        return list(struct.unpack(f"{len(raw) // 4}f", raw))
    return _embedding_values((prior or {}).get("embeddings"))


def _vector_fields(vector):
    if hasattr(vector, "model_dump"):
        dump = vector.model_dump(mode="json")
    elif isinstance(vector, dict):
        dump = dict(vector)
    else:
        return None, None, None
    return dump.get("id"), dump.get("embeddings"), dict(dump.get("metadata") or {})


def _canonical_metadata(metadata):
    cleaned = {
        key: value
        for key, value in dict(metadata or {}).items()
        if key not in {"id", "embeddings", "distance"}
    }
    return _jsonable(cleaned)


def _vector_content_hash(vector):
    _vector_id, embeddings, metadata = _vector_fields(vector)
    values = _embedding_values(embeddings) or []
    packed = struct.pack(f"{len(values)}f", *values)
    payload = json.dumps(_canonical_metadata(metadata), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(packed + payload.encode("utf-8")).hexdigest()


def _vector_snapshot(vector):
    vector_id, embeddings, metadata = _vector_fields(vector)
    if vector_id is None and embeddings is None and not metadata:
        if not hasattr(vector, "model_dump") and not isinstance(vector, dict):
            return None
    snapshot = {"id": vector_id, "metadata": _canonical_metadata(metadata)}
    packed = _pack_embeddings(embeddings)
    if packed is not None:
        snapshot["embeddings_f32"] = packed
    return snapshot


def _restore_vector(prior):
    payload = {
        "id": prior.get("id"),
        "embeddings": _unpack_embeddings(prior),
        "metadata": dict(prior.get("metadata") or {}),
    }
    return Vector.model_validate(payload)


def _existing_vectors(client, brain_id, store, ids):
    getter = getattr(client, "get_by_ids", None)
    if not callable(getter) or not ids:
        return {}
    found = {}
    for vector in getter(ids, store, brain_id, consistency_level="Strong") or []:
        vector_id = getattr(vector, "id", None)
        if vector_id is None and isinstance(vector, dict):
            vector_id = vector.get("id")
        if vector_id is None:
            continue
        found[_vector_store_key(vector_id)] = vector
    return found


def _touches_for_vector_operation(client, brain_id, operation):
    if operation.get("method") != "add_vectors":
        return []
    args = operation.get("args") or {}
    store = args.get("store")
    vectors = args.get("vectors") or []
    existing_ids = [vector["id"] for vector in vectors if vector.get("id") is not None]
    existing = _existing_vectors(client, brain_id, store, existing_ids)
    touches = []
    for vector in vectors:
        vector_id = vector.get("id")
        prior = existing.get(_vector_store_key(vector_id)) if vector_id is not None else None
        touches.append({
            "kind": "vector",
            "id": vector_id,
            "created": prior is None,
            "prior": None if prior is None else _vector_snapshot(prior),
            "published_hash": _vector_content_hash(vector),
        })
    return touches


def rollback_vector_operation(client, brain_id, operation, touches=None):
    if operation["method"] != "add_vectors":
        raise ValueError("Unsupported staged vector rollback")

    args = operation["args"]
    if touches is None:
        ids = [_vector_store_key(vector["id"]) for vector in args["vectors"]]
        if ids:
            client.remove_vectors(ids, args["store"], brain_id)
        return

    created_ids = []
    restore = []
    for touch in touches:
        if touch.get("created"):
            created_ids.append(_vector_store_key(touch["id"]))
        elif touch.get("prior"):
            restore.append(_restore_vector(touch["prior"]))
    if created_ids:
        client.remove_vectors(created_ids, args["store"], brain_id)
    if restore:
        upsert = getattr(client, "upsert_staged_vectors", client.add_vectors)
        upsert(restore, args["store"], brain_id)


class GraphRollbackUnsafe(ValueError):
    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


def _precheck_vector_removals(steps):
    def key(store, vector_id):
        return store, _vector_store_key(vector_id)

    added = set()
    for operation, _touches, _operation_id in reversed(steps):
        if operation["adapter"] != "vector":
            continue
        args = operation["args"]
        if operation["method"] == "add_vectors":
            added.update(key(args["store"], vector["id"]) for vector in args["vectors"])
        elif operation["method"] == "remove_vectors" and any(
            key(args["store"], vector_id) not in added for vector_id in args["ids"]
        ):
            raise GraphRollbackUnsafe("A vector removed by this import cannot be restored")


def _vector_touches(touches):
    return [
        touch for touch in (touches or [])
        if isinstance(touch, dict) and touch.get("kind") == "vector"
    ]


def _published_hash(touch, payload):
    if touch.get("published_hash"):
        return touch["published_hash"]
    if payload:
        return _vector_content_hash(payload)
    return None


def _remember_published_add(expected, store, vectors, touches):
    marked = _vector_touches(touches)
    if not marked:
        return False
    published = {_vector_store_key(vector["id"]): vector for vector in vectors}
    for touch in marked:
        expected[(store, _vector_store_key(touch["id"]))] = {
            "removed": False,
            "id": touch["id"],
            "hash": _published_hash(
                touch, published.get(_vector_store_key(touch["id"])),
            ),
        }
    return True


def _published_vector_state(steps):
    expected = {}
    saw_vectors = False
    snapshotted = False
    unsnapshotted = False
    for operation, touches, _operation_id in reversed(steps):
        if operation.get("adapter") != "vector":
            continue
        args = operation.get("args") or {}
        store = args.get("store")
        if operation.get("method") == "add_vectors":
            vectors = [
                vector for vector in args.get("vectors") or []
                if vector.get("id") is not None
            ]
            if not vectors:
                continue
            saw_vectors = True
            if _remember_published_add(expected, store, vectors, touches):
                snapshotted = True
            else:
                unsnapshotted = True
        elif operation.get("method") == "remove_vectors":
            saw_vectors = True
            for vector_id in args.get("ids") or []:
                key = (store, _vector_store_key(vector_id))
                if key in expected:
                    expected[key] = {
                        "removed": True, "id": vector_id, "hash": None,
                    }
    return (
        expected,
        unsnapshotted and not snapshotted,
        unsnapshotted and snapshotted,
        saw_vectors,
    )


def _current_vectors_by_store(vector_client, brain_id, expected):
    getter = getattr(vector_client, "get_by_ids", None)
    if not callable(getter):
        raise GraphRollbackUnsafe("Staged vector rollback requires get_by_ids")
    by_store = {}
    for store, vector_id in expected:
        by_store.setdefault(store, []).append(vector_id)
    found = {}
    for store, ids in by_store.items():
        found[store] = _existing_vectors(vector_client, brain_id, store, ids)
    return found


def _precheck_vector_writes(steps, vector_client, brain_id, root_id):
    expected, missing_snapshots, mixed_snapshots, saw_vectors = (
        _published_vector_state(steps)
    )
    if mixed_snapshots:
        raise GraphRollbackUnsafe(
            "A vector written by this import no longer matches the published value"
        )
    if missing_snapshots:
        logger.warning(
            "Staged vector undo for import %s has no pre-overwrite snapshots; "
            "rolling back without checking later writes",
            root_id,
        )
        return
    if not saw_vectors or not expected or vector_client is None:
        return
    current = _current_vectors_by_store(vector_client, brain_id, expected)
    mismatch = "A vector written by this import no longer matches the published value"
    for (store, key), state in expected.items():
        live = current.get(store, {}).get(key)
        if state["removed"]:
            if live is not None:
                raise GraphRollbackUnsafe(f"{mismatch}: {state['id']}")
            continue
        if live is None or _vector_content_hash(live) != state["hash"]:
            raise GraphRollbackUnsafe(f"{mismatch}: {state['id']}")


_ENTITY_FIELDS = (
    "name", "description", "polarity", "metadata", "observations", "happened_at", "last_updated",
)


def _jsonable(value):
    return json.loads(json.dumps(value, default=str))


def _entity_snapshot(entity):
    if entity is None:
        return None
    if hasattr(entity, "model_dump"):
        dump = entity.model_dump(mode="json")
    elif isinstance(entity, dict):
        dump = dict(entity)
    else:
        return None
    uuid = dump.get("uuid") or (dump.get("properties") or {}).get("uuid")
    if uuid:
        dump["uuid"] = uuid
    return _jsonable(dump)


def _changed_keys(entity):
    keys = []
    if hasattr(entity, "model_dump"):
        payload = entity.model_dump(mode="json")
    else:
        payload = dict(entity or {})
    for field in _ENTITY_FIELDS:
        if payload.get(field) not in (None, "", [], {}):
            keys.append(field)
    for key in (payload.get("properties") or {}):
        if key != "uuid":
            keys.append(key)
    return list(dict.fromkeys(keys))


def _as_list(value):
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return []


def _existing_nodes(client, brain_id, uuids, *, unique=False):
    found = {}
    wanted = [str(item) for item in uuids if item]
    if not wanted:
        return found
    getter = getattr(client, "get_by_uuids", None)
    nodes = None
    if callable(getter):
        nodes = getter(wanted, brain_id)
    else:
        getter = getattr(client, "get_by_uuid", None)
        if callable(getter):
            nodes = [getter(uuid, brain_id) for uuid in wanted]
    for node in _as_list(nodes):
        if node is None:
            continue
        uuid = getattr(node, "uuid", None) or (getattr(node, "properties", None) or {}).get("uuid")
        if uuid:
            if unique and str(uuid) in found:
                raise ValueError('Multiple stored nodes share a batch UUID')
            found[str(uuid)] = node
    return found


def _existing_edges(client, brain_id, uuids, *, unique=False):
    found = {}
    wanted = [str(item) for item in uuids if item]
    if not wanted:
        return found
    getter = getattr(client, "get_triples_by_uuid", None)
    if not callable(getter):
        return found
    for triple in _as_list(getter(wanted, brain_id)):
        predicate = triple[1]
        uuid = getattr(predicate, "uuid", None) or (getattr(predicate, "properties", None) or {}).get("uuid")
        if uuid:
            if unique and str(uuid) in found:
                raise ValueError('Multiple stored relationships share a batch UUID')
            found[str(uuid)] = predicate
    return found


def _predicate_uuid(predicate, fallback=""):
    if predicate is None:
        return fallback
    uuid = getattr(predicate, "uuid", None)
    if uuid:
        return str(uuid)
    if isinstance(predicate, dict):
        return str(predicate.get("uuid") or (predicate.get("properties") or {}).get("uuid") or fallback)
    props = getattr(predicate, "properties", None) or {}
    return str(props.get("uuid") or fallback)


def _touches_for_graph_operation(client, brain_id, operation):
    method = operation["method"]
    args = operation["args"]
    if method == "add_nodes":
        nodes = [Node.model_validate(node) for node in args.get("nodes") or []]
        existing = _existing_nodes(client, brain_id, [node.uuid for node in nodes], unique=bool(args.get('batch')))
        return [
            {
                "kind": "node",
                "uuid": node.uuid,
                "created": node.uuid not in existing,
                "prior": _entity_snapshot(existing.get(node.uuid)),
                "changed": list(dict.fromkeys([
                *_changed_keys(node), *(
                    ["name_key", "original_type", "original_types", "ckey", "aliases_norm"]
                    if args.get("batch") else []
                ),
            ])),
            }
            for node in nodes
        ]
    if method == "add_relationships":
        triples = args["relationships"]
        existing = _existing_edges(
            client, brain_id, [row["predicate"]["uuid"] for row in triples], unique=True
        )
        return [
            {
                "kind": "edge",
                "uuid": row["predicate"]["uuid"],
                "created": row["predicate"]["uuid"] not in existing,
                "prior": _entity_snapshot(existing.get(row["predicate"]["uuid"])),
                "changed": list(dict.fromkeys([
                    *_changed_keys(row["predicate"]),
                    "pred_key", "weight", "corroboration", "source_chunk_ids",
                ])),
                **row,
            }
            for row in triples
        ]
    if method == "add_relationship":
        predicate = Predicate.model_validate(args["predicate"])
        uuid = _predicate_uuid(predicate)
        existing = _existing_edges(client, brain_id, [uuid])
        return [
            {
                "kind": "edge",
                "uuid": uuid,
                "created": uuid not in existing,
                "prior": _entity_snapshot(existing.get(uuid)),
                "changed": _changed_keys(predicate),
                "subject": args.get("subject"),
                "predicate": args.get("predicate"),
                "to_object": args.get("to_object"),
            }
        ]
    if method == "deprecate_relationship":
        predicate = Predicate.model_validate(args["predicate"])
        uuid = _predicate_uuid(predicate)
        existing = _existing_edges(client, brain_id, [uuid])
        return [
            {
                "kind": "edge",
                "uuid": uuid,
                "created": False,
                "prior": _entity_snapshot(existing.get(uuid)),
                "changed": ["deprecated", "valid_to", "invalid_at"],
            }
        ]
    if method == "update_properties":
        uuid = str(args.get("uuid") or "")
        kind = "edge" if args.get("updating") == "relationship" else "node"
        existing = (
            _existing_edges(client, brain_id, [uuid])
            if kind == "edge"
            else _existing_nodes(client, brain_id, [uuid])
        )
        changed = list((args.get("new_properties") or {}).keys())
        changed.extend(args.get("properties_to_remove") or [])
        return [
            {
                "kind": kind,
                "uuid": uuid,
                "created": False,
                "prior": _entity_snapshot(existing.get(uuid)),
                "changed": list(dict.fromkeys(changed)),
            }
        ]
    if method == "set_fact_verification":
        uuid = str(args.get("fact_id") or "")
        kind = "edge" if args.get("kind") == "relationship" else "node"
        existing = (
            _existing_edges(client, brain_id, [uuid])
            if kind == "edge"
            else _existing_nodes(client, brain_id, [uuid])
        )
        return [
            {
                "kind": kind,
                "uuid": uuid,
                "created": False,
                "prior": _entity_snapshot(existing.get(uuid)),
                "changed": list((args.get("properties") or {}).keys()),
            }
        ]
    return []


def replay_graph_operation(client, brain_id, operation, *, record_touch=None):
    method = operation["method"]
    args = operation["args"]
    if record_touch is not None and method not in _GRAPH_INDEX_METHODS:
        record_touch(_touches_for_graph_operation(client, brain_id, operation))
    if method == "add_nodes":
        nodes = [Node.model_validate(node) for node in args["nodes"]]
        writer = (
            getattr(client, "add_nodes_batch", client.add_nodes)
            if args.get("batch") else client.add_nodes
        )
        result = writer(nodes, brain_id, args["identification_params"], args["metadata"])
        if isinstance(result, str):
            raise RuntimeError("Staged graph nodes could not be applied")
    elif method == "add_relationships":
        rows = [
            (Node.model_validate(row["subject"]), Predicate.model_validate(row["predicate"]),
             Node.model_validate(row["to_object"]))
            for row in args["relationships"]
        ]
        writer = getattr(client, "add_relationships_batch", None)
        if callable(writer):
            writer(rows, brain_id)
        else:
            existing = _existing_edges(client, brain_id, [predicate.uuid for _, predicate, _ in rows])
            for subject, predicate, tip in rows:
                identity_checkpoint()
                prior = existing.get(predicate.uuid)
                prior_properties = (prior.get("properties") if isinstance(prior, dict)
                                    else getattr(prior, "properties", None)) or {}
                sources = merge_source_chunk_ids(
                    prior_properties.get("source_chunk_ids"), predicate.properties.get("source_chunk_ids"),
                )
                predicate.properties = {
                    **predicate.properties, "source_chunk_ids": sources,
                    "weight": len(sources), "corroboration": len(sources),
                }
                client.add_relationship(subject, predicate, tip, brain_id)
    elif method in {"add_relationship", "deprecate_relationship"}:
        getattr(client, method)(
            Node.model_validate(args["subject"]),
            Predicate.model_validate(args["predicate"]),
            Node.model_validate(args["to_object"]),
            brain_id,
        )
    elif method == "update_properties":
        client.update_properties(
            args["uuid"], args["updating"], brain_id,
            args["new_properties"], args["properties_to_remove"],
        )
    elif method == "set_fact_verification":
        client.set_fact_verification(
            args["fact_id"],
            brain_id,
            kind=args["kind"],
            properties=args["properties"],
            history_entry=args.get("history_entry"),
        )
    elif method == "refresh_hub_bridges_for_entities":
        refresh = getattr(client, method, None)
        if refresh is None:
            client.rebuild_hub_bridge_index(brain_id)
        else:
            refresh(brain_id, args["entity_uuids"])
    elif method == "rebuild_topic_index":
        rebuild = getattr(client, method, None)
        if rebuild is not None:
            from src.core.saving.topic_index_debounce import schedule_topic_index_rebuild

            schedule_topic_index_rebuild(brain_id, rebuild)
    elif method == "rebuild_hub_bridge_index":
        rebuild = getattr(client, method, None)
        if rebuild is not None:
            rebuild(brain_id)
    else:
        raise ValueError("Unsupported staged graph operation")


def _incident_edge_uuids(client, node_uuid, brain_id):
    lister = getattr(type(client), "list_incident_relationship_uuids", None)
    if callable(lister):
        result = lister(client, [node_uuid], brain_id)
        if isinstance(result, dict):
            return [str(item) for item in (result.get(node_uuid) or []) if item]
        if isinstance(result, (list, tuple, set)):
            return [str(item) for item in result if item]
    if getattr(client, "graphdb_type", None) == "neo4j" and callable(getattr(type(client), "_run_query", None)):
        result = client._run_query(
            "MATCH (n) WHERE n['uuid'] = $uuid "
            "OPTIONAL MATCH (n)-[r]-() "
            "RETURN collect(DISTINCT r['uuid']) AS uuids",
            brain_id,
            {"uuid": node_uuid},
        )
        records = getattr(result, "records", None) or []
        if not records:
            return []
        return [str(item) for item in (records[0].get("uuids") or []) if item]
    store = (getattr(client, "__dict__", None) or {}).get("_store")
    get_brain = getattr(store, "get_brain", None) if store is not None else None
    if not callable(get_brain):
        return None
    brain = get_brain(brain_id)
    edges = getattr(getattr(brain, "graph", None), "edges", None)
    if not callable(edges):
        return None
    found = []
    for source, target, key, data in edges(keys=True, data=True):
        if source == node_uuid or target == node_uuid:
            found.append(str((data or {}).get("uuid") or key))
    return found


def _flat_prior(prior):
    if not prior:
        return {}
    flat = dict(prior.get("properties") or {})
    for field in _ENTITY_FIELDS:
        if field in prior and prior[field] is not None:
            flat[field] = prior[field]
    flat.pop("uuid", None)
    return flat


def _restore_entity(client, brain_id, kind, uuid, prior, changed):
    updater = getattr(client, "update_properties", None)
    if not callable(updater):
        raise GraphRollbackUnsafe("Staged graph property rollback requires update_properties")
    prior_flat = _flat_prior(prior)
    restore = {}
    remove = []
    for key in changed or []:
        if key == "uuid":
            continue
        if key in prior_flat and prior_flat[key] is not None:
            restore[key] = prior_flat[key]
        else:
            remove.append(key)
    updater(uuid, "relationship" if kind == "edge" else "node", brain_id, restore, remove)


def _owned_created_edge_uuids(ledger):
    owned = set()
    for touches in (ledger or {}).values():
        for touch in touches or []:
            if touch.get("kind") == "edge" and touch.get("created") and touch.get("uuid"):
                owned.add(str(touch["uuid"]))
    return owned


def _touch_item_id(touch, operation_id=None):
    kind = touch.get("kind") or "node"
    uuid = touch.get("uuid")
    if operation_id:
        return f"{operation_id}:{kind}:{uuid}"
    return f"{kind}:{uuid}"


def _require_touches(operation, touches):
    method = operation["method"]
    if method in _GRAPH_INDEX_METHODS:
        return []
    if touches:
        return touches
    raise GraphRollbackUnsafe(
        f"Staged graph {method} cannot be rolled back without created/reused markers"
    )


def _precheck_graph_step(client, operation, touches):
    method = operation["method"]
    if method in _GRAPH_INDEX_METHODS:
        return
    marked = _require_touches(operation, touches)
    created = [touch for touch in marked if touch.get("created")]
    reused = [touch for touch in marked if not touch.get("created")]
    if created and method == "add_nodes" and not callable(getattr(client, "remove_nodes", None)):
        raise GraphRollbackUnsafe("Staged graph node rollback requires remove_nodes")
    if created and method in {"add_relationship", "add_relationships"} and not callable(getattr(client, "remove_relationships", None)):
        raise GraphRollbackUnsafe("Staged graph relationship rollback requires remove_relationships")
    if reused and not callable(getattr(client, "update_properties", None)):
        raise GraphRollbackUnsafe("Staged graph property rollback requires update_properties")
    if method == "add_nodes":
        nodes = operation.get("args", {}).get("nodes") or []
        if any(not node.get("uuid") for node in nodes):
            raise GraphRollbackUnsafe("Staged graph nodes cannot be rolled back without uuids")
    if method not in {
        "add_nodes", "add_relationship", "add_relationships", "update_properties",
        "set_fact_verification", "deprecate_relationship",
    } | _GRAPH_INDEX_METHODS:
        raise GraphRollbackUnsafe(f"Unsupported staged graph rollback {method}")


def rollback_graph_operation(
    client,
    brain_id,
    operation,
    touches=None,
    *,
    owned_edge_uuids=None,
    done=None,
    mark_done=None,
    operation_id=None,
):
    method = operation["method"]
    args = operation["args"]
    if method in _GRAPH_INDEX_METHODS:
        return []
    marked = _require_touches(operation, touches if touches is not None else operation.get("touches"))
    completed = []
    skipped = set(done or [])

    def finish(item_id):
        completed.append(item_id)
        skipped.add(item_id)
        if mark_done is not None:
            mark_done([item_id])

    def item_id_for(touch):
        return _touch_item_id(touch, operation_id)

    owned = set(owned_edge_uuids or [])
    if method == "add_nodes":
        created = []
        for touch in marked:
            item_id = item_id_for(touch)
            if item_id in skipped:
                continue
            if touch.get("created"):
                created.append(touch)
            else:
                _restore_entity(client, brain_id, "node", touch["uuid"], touch.get("prior"), touch.get("changed"))
                finish(item_id)
        for touch in created:
            item_id = item_id_for(touch)
            incident = _incident_edge_uuids(client, touch["uuid"], brain_id)
            foreign = [
                edge for edge in (incident or [])
                if edge not in owned
            ] if incident is not None else []
            if incident is not None and foreign:
                finish(item_id)
                continue
            remove_nodes = getattr(client, "remove_nodes", None)
            if not callable(remove_nodes):
                raise GraphRollbackUnsafe("Staged graph node rollback requires remove_nodes")
            remove_nodes([touch["uuid"]], brain_id)
            finish(item_id)
        return completed
    if method in {"add_relationship", "add_relationships"}:
        created = []
        for touch in marked:
            item_id = item_id_for(touch)
            if item_id in skipped:
                continue
            if touch.get("created"):
                created.append(touch)
            else:
                _restore_entity(client, brain_id, "edge", touch["uuid"], touch.get("prior"), touch.get("changed"))
                finish(item_id)
        if created:
            remove_relationships = getattr(client, "remove_relationships", None)
            if not callable(remove_relationships):
                raise GraphRollbackUnsafe("Staged graph relationship rollback requires remove_relationships")
            for touch in created:
                remove_relationships(
                    [(
                        touch.get("subject") or args["subject"],
                        touch.get("predicate") or args["predicate"],
                        touch.get("to_object") or args["to_object"],
                    )],
                    brain_id,
                )
                finish(item_id_for(touch))
        return completed
    if method in {"update_properties", "set_fact_verification", "deprecate_relationship"}:
        for touch in marked:
            item_id = item_id_for(touch)
            if item_id in skipped:
                continue
            _restore_entity(
                client, brain_id, touch.get("kind") or "node",
                touch["uuid"], touch.get("prior"), touch.get("changed"),
            )
            finish(item_id)
        return completed
    raise GraphRollbackUnsafe(f"Unsupported staged graph rollback {method}")


def _starts_with_revision_check(operations):
    return bool(operations and isinstance(operations[0], dict)
                and operations[0].get("adapter") == "revision")


def _graph_client_can_resolve(graph_client):
    return graph_client is not None and callable(
        getattr(type(graph_client), "get_by_identification_params", None)
    )


def _identity_key(node):
    labels = tuple(
        sorted(str(label).strip().lower() for label in (node.get("labels") or []) if label)
    )
    happened = ""
    if "event" in labels:
        happened = str(node.get("happened_at") or "")
    return ((node.get("name") or "").strip().lower(), labels, happened)


def _predicate_amount(predicate):
    if not isinstance(predicate, dict):
        return getattr(predicate, "amount", None)
    if predicate.get("amount") is not None:
        return predicate.get("amount")
    return (predicate.get("properties") or {}).get("amount")


def _open_relationship_uuid(graph_client, brain_id, subject_uuid, tip_uuid, predicate):
    getter = getattr(graph_client, "get_neighbors", None)
    if not callable(getter) or not subject_uuid or not tip_uuid:
        return None
    try:
        neighbors = getter([subject_uuid], brain_id=brain_id) or {}
    except Exception:
        return None
    from src.core.saving.numeric_literals import amounts_differ
    from src.core.saving.validity import is_valid_at

    name = (predicate.get("name") or "").strip().upper()
    flow = predicate.get("flow_key")
    amount = _predicate_amount(predicate)
    for existing, neighbor in neighbors.get(subject_uuid) or []:
        if (getattr(existing, "direction", None) or "").strip().lower() != "out":
            continue
        if getattr(neighbor, "uuid", None) != tip_uuid:
            continue
        if (getattr(existing, "name", None) or "").strip().upper() != name:
            continue
        existing_flow = getattr(existing, "flow_key", None)
        if flow and existing_flow and flow != existing_flow:
            continue
        if amounts_differ(_predicate_amount(existing), amount):
            continue
        props = getattr(existing, "properties", None) or {}
        if is_valid_at(props, None, deprecated=bool(getattr(existing, "deprecated", False))):
            return getattr(existing, "uuid", None)
    return None


def _supersession_updates(graph_client, brain_id, args, already_closed):
    getter = getattr(graph_client, "get_neighbors", None)
    subject = args.get("subject") or {}
    target = args.get("to_object") or {}
    predicate = args.get("predicate") or {}
    if not callable(getter) or not subject.get("uuid"):
        return []
    try:
        neighbors = getter([subject["uuid"]], brain_id=brain_id) or {}
    except Exception:
        return []
    from src.core.saving.numeric_literals import amounts_differ
    from src.core.saving.validity import close_validity, format_instant, parse_instant, utc_now
    from src.core.saving.validity_cardinality import should_close_outgoing_edge

    name = (predicate.get("name") or "").strip().upper()
    incoming_amount = _predicate_amount(predicate)
    props = predicate.get("properties") or {}
    valid_at = props.get("valid_at") or props.get("source_timestamp") or props.get("valid_from")
    incoming_key = str(props.get("source_key") or "").strip()
    updates = []
    for existing, neighbor in neighbors.get(subject["uuid"]) or []:
        existing_uuid = getattr(existing, "uuid", None)
        if not existing_uuid or existing_uuid in already_closed:
            continue
        if (getattr(existing, "direction", None) or "").strip().lower() != "out":
            continue
        if (getattr(existing, "name", None) or "").strip().upper() != name:
            continue
        existing_props = getattr(existing, "properties", None) or {}
        if amounts_differ(_predicate_amount(existing), incoming_amount):
            continue
        if getattr(neighbor, "uuid", None) == target.get("uuid"):
            continue
        if existing_uuid == predicate.get("uuid"):
            continue
        if existing_props.get("invalid_at") or existing_props.get("valid_to"):
            continue
        if not should_close_outgoing_edge(
            relationship_name=predicate.get("name"),
            existing_properties=existing_props,
            incoming_source_key=incoming_key or None,
            require_same_source=True,
        ):
            continue
        closed_at = valid_at or format_instant(utc_now())
        closed = close_validity(
            existing_props,
            closed_at=closed_at,
            superseded_by=predicate.get("uuid"),
            reason="single-valued predicate replaced",
        )
        already_closed.add(existing_uuid)
        updates.append({
            "adapter": "graph",
            "method": "update_properties",
            "args": {
                "uuid": existing_uuid,
                "updating": "relationship",
                "new_properties": {
                    "invalid_at": closed.get("invalid_at") or closed_at,
                    "deprecated": True,
                    "valid_to": closed.get("valid_to")
                    or format_instant(parse_instant(closed_at) or utc_now()),
                    "superseded_by": closed.get("superseded_by") or predicate.get("uuid"),
                    "retired_reason": closed.get("retired_reason")
                    or "single-valued predicate replaced",
                },
                "properties_to_remove": [],
                "expected_open": True,
            },
        })
    return updates


def resolve_operations_at_publish(brain_id, operations, graph_client):
    """Rewrite staged node identities against the graph already published."""
    if not _graph_client_can_resolve(graph_client):
        return operations
    if not operations or not all(isinstance(operation, dict) for operation in operations):
        return operations
    from src.constants.kg import IdentificationParams
    from src.core.saving.identity import stable_relationship_id

    remap = {}
    seen = {}
    already_closed = {
        str((operation.get("args") or {}).get("uuid"))
        for operation in operations
        if operation.get("adapter") == "graph"
        and operation.get("method") == "update_properties"
        and (operation.get("args") or {}).get("updating") == "relationship"
    }

    def canonical(node):
        if not isinstance(node, dict):
            return node
        name = node.get("name")
        labels = node.get("labels") or []
        happened_at = node.get("happened_at")
        label_set = {str(label).strip().lower() for label in labels}
        existing = None
        if name and labels:
            try:
                existing = graph_client.get_by_identification_params(
                    IdentificationParams(name=name, entity_types=list(labels)),
                    brain_id=brain_id,
                    entity_types=list(labels),
                )
            except Exception:
                existing = None
        if existing and getattr(existing, "uuid", None):
            if "event" in label_set:
                existing_date = getattr(existing, "happened_at", None)
                if happened_at and existing_date and str(happened_at) != str(existing_date):
                    existing = None
            if existing is not None:
                remap[str(node.get("uuid"))] = existing.uuid
                seen[_identity_key(node)] = existing.uuid
                node = dict(node)
                node["uuid"] = existing.uuid
                return node
        key = _identity_key(node) if name and labels else None
        if key and key in seen:
            remap[str(node.get("uuid"))] = seen[key]
            node = dict(node)
            node["uuid"] = seen[key]
            return node
        node_uuid = str(node.get("uuid") or "")
        if node_uuid in remap:
            node = dict(node)
            node["uuid"] = remap[node_uuid]
            return node
        if key and node_uuid:
            seen[key] = node_uuid
        return node

    rewritten = []
    for operation in operations:
        if operation.get("adapter") == "graph":
            args = dict(operation.get("args") or {})
            if operation.get("method") == "add_nodes":
                args["nodes"] = [canonical(node) for node in args.get("nodes") or []]
            elif operation.get("method") in {"add_relationship", "deprecate_relationship"}:
                args["subject"] = canonical(args.get("subject"))
                args["to_object"] = canonical(args.get("to_object"))
                predicate = dict(args.get("predicate") or {})
                subject = args.get("subject") or {}
                target = args.get("to_object") or {}
                endpoints_changed = (
                    str((operation.get("args") or {}).get("subject", {}).get("uuid"))
                    != str(subject.get("uuid"))
                    or str((operation.get("args") or {}).get("to_object", {}).get("uuid"))
                    != str(target.get("uuid"))
                )
                if (
                    endpoints_changed
                    and subject.get("uuid")
                    and target.get("uuid")
                    and predicate.get("name")
                ):
                    predicate["uuid"] = stable_relationship_id(
                        subject["uuid"],
                        predicate.get("name"),
                        target["uuid"],
                        predicate.get("flow_key"),
                        predicate.get("amount"),
                    )
                if operation.get("method") == "add_relationship":
                    open_uuid = _open_relationship_uuid(
                        graph_client,
                        brain_id,
                        subject.get("uuid"),
                        target.get("uuid"),
                        predicate,
                    )
                    if open_uuid:
                        predicate["uuid"] = open_uuid
                    args["predicate"] = predicate
                    rewritten.extend(
                        _supersession_updates(
                            graph_client, brain_id, {**args, "predicate": predicate}, already_closed
                        )
                    )
                args["predicate"] = predicate
            operation = {**operation, "args": args}
        elif operation.get("adapter") == "vector":
            args = dict(operation.get("args") or {})
            vectors = []
            for vector in args.get("vectors") or []:
                vector = dict(vector)
                metadata = dict(vector.get("metadata") or {})
                if str(metadata.get("uuid") or "") in remap:
                    metadata["uuid"] = remap[str(metadata.get("uuid"))]
                node_ids = []
                for node_id in metadata.get("node_ids") or []:
                    node_ids.append(remap.get(str(node_id), node_id))
                if node_ids:
                    metadata["node_ids"] = node_ids
                vector["metadata"] = metadata
                vectors.append(vector)
            args["vectors"] = vectors
            operation = {**operation, "args": args}
        rewritten.append(operation)
    return rewritten


def _unit_node_uuids(operations):
    found = []
    for operation in operations:
        if not isinstance(operation, dict) or operation.get("adapter") != "graph":
            continue
        args = operation.get("args") or {}
        if operation.get("method") == "add_nodes":
            for node in args.get("nodes") or []:
                if node.get("uuid"):
                    found.append(node["uuid"])
        for key in ("subject", "to_object"):
            node = args.get(key) or {}
            if isinstance(node, dict) and node.get("uuid"):
                found.append(node["uuid"])
    return found


def _record_pending_vector_touches(brain_id, root_id, unit, pending_vectors, vector_client):
    if vector_client is None or not root_id:
        return
    for items in pending_vectors.values():
        for index, operation in items:
            operation_id = f'{unit["operation_id"]}:{index}'
            if graph_touch(brain_id, root_id, operation_id) is not None:
                continue
            record_graph_touch(
                brain_id, root_id, operation_id,
                _touches_for_vector_operation(vector_client, brain_id, operation),
            )


def _stamp_vector_operation_hash(
    brain_id, root_id, operation_id, operation, vector_client,
):
    marked = _vector_touches(graph_touch(brain_id, root_id, operation_id))
    if not marked:
        return
    store = (operation.get("args") or {}).get("store")
    ids = [touch["id"] for touch in marked if touch.get("id") is not None]
    current = _existing_vectors(vector_client, brain_id, store, ids)
    updated = []
    for touch in marked:
        item = dict(touch)
        live = None
        if touch.get("id") is not None:
            live = current.get(_vector_store_key(touch["id"]))
        if live is not None:
            item["published_hash"] = _vector_content_hash(live)
        updated.append(item)
    update_graph_touch(brain_id, root_id, operation_id, updated)


def _stamp_published_vector_hashes(
    brain_id, root_id, unit, pending_vectors, vector_client,
):
    if vector_client is None or not root_id:
        return
    for items in pending_vectors.values():
        for index, operation in items:
            _stamp_vector_operation_hash(
                brain_id, root_id, f'{unit["operation_id"]}:{index}',
                operation, vector_client,
            )


def _replay_unit_writes(
    brain_id,
    unit,
    operations,
    replay_operation,
    graph_client,
    start_index=0,
    source_revision=False,
):
    from contextlib import nullcontext

    prefetch = getattr(type(graph_client), "prefetch_unit", None) if graph_client is not None else None
    if callable(prefetch):
        graph_client.prefetch_unit(brain_id, _unit_node_uuids(operations))
    batch = getattr(type(graph_client), "batch_writes", None) if graph_client is not None else None
    context = graph_client.batch_writes(brain_id) if callable(batch) else nullcontext()
    pending_vectors = {}
    with context:
        for offset, operation in enumerate(operations):
            index = start_index + offset
            identity_checkpoint()
            if source_revision:
                from src.core.saving.source_revision_lock import source_revision_checkpoint

                source_revision_checkpoint()
            if (
                isinstance(operation, dict)
                and operation.get("adapter") == "vector"
                and operation.get("method") == "add_vectors"
            ):
                store = (operation.get("args") or {}).get("store")
                pending_vectors.setdefault(store, []).append((index, operation))
                continue
            if pending_vectors:
                _record_pending_vector_touches(
                    brain_id, getattr(replay_operation, "root_id", None), unit,
                    pending_vectors, getattr(replay_operation, "vector_client", None),
                )
                _flush_vector_batches(brain_id, unit, pending_vectors, replay_operation)
                _stamp_published_vector_hashes(
                    brain_id, getattr(replay_operation, "root_id", None), unit,
                    pending_vectors, getattr(replay_operation, "vector_client", None),
                )
                pending_vectors = {}
            replay_operation(brain_id, f'{unit["operation_id"]}:{index}', operation)
        if pending_vectors:
            _record_pending_vector_touches(
                brain_id, getattr(replay_operation, "root_id", None), unit,
                pending_vectors, getattr(replay_operation, "vector_client", None),
            )
            _flush_vector_batches(brain_id, unit, pending_vectors, replay_operation)
            _stamp_published_vector_hashes(
                brain_id, getattr(replay_operation, "root_id", None), unit,
                pending_vectors, getattr(replay_operation, "vector_client", None),
            )


def _flush_vector_batches(brain_id, unit, pending_vectors, replay_operation):
    for store, items in pending_vectors.items():
        vectors = []
        for _index, operation in items:
            vectors.extend((operation.get("args") or {}).get("vectors") or [])
        replay_operation(
            brain_id,
            f'{unit["operation_id"]}:vectors:{store}',
            {
                "adapter": "vector",
                "method": "add_vectors",
                "args": {"vectors": vectors, "store": store},
            },
        )


def publish_next_unit(brain_id, root_id, replay_operation):
    """Advance the cursor only after all replay handlers report durable success."""
    unit = next_publication_unit(brain_id, root_id)
    if unit is None:
        return False
    operations = load_output(brain_id, root_id, unit["output_ref"])
    graph_client = getattr(replay_operation, "graph_client", None)
    replay_operation.root_id = root_id
    resolved = resolve_operations_at_publish(brain_id, operations, graph_client)
    resolved = assign_publication_ids(unit["operation_id"], resolved)
    if resolved != operations:
        replace_output_operations(brain_id, root_id, unit["output_ref"], resolved)
    operations = resolved
    if not _starts_with_revision_check(operations):
        _replay_unit_writes(brain_id, unit, operations, replay_operation, graph_client)
        identity_checkpoint()
        advance_publication(brain_id, root_id, unit["cursor"])
        from src.core.read_replica.revision import bump_published_revision

        bump_published_revision(brain_id)
        return True

    from src.core.saving.ingest_access_gate import BrainPublicationBusy
    from src.core.saving.source_revision_lock import (
        SourceRevisionLockUnavailable,
        source_revision_checkpoint,
        source_revision_guard,
    )

    marker = operations[0]
    try:
        # Keep the Redis lease through the check, replay and cursor commit.
        # The legacy brain gate alone does not serialize workers across volumes.
        with source_revision_guard(brain_id, marker["args"]["source_key"]):
            identity_checkpoint()
            if next_publication_unit(brain_id, root_id) != unit:
                return True  # A publisher on another host advanced while we waited.
            outcome = replay_operation(
                brain_id, f'{unit["operation_id"]}:0', {**marker, "unit": unit},
            )
            if outcome == "approved":
                _replay_unit_writes(
                    brain_id,
                    unit,
                    operations[1:],
                    replay_operation,
                    graph_client,
                    start_index=1,
                    source_revision=True,
                )
            identity_checkpoint()
            source_revision_checkpoint()
            advance_publication(brain_id, root_id, unit["cursor"])
            from src.core.read_replica.revision import bump_published_revision

            bump_published_revision(brain_id)
    except SourceRevisionLockUnavailable as exc:
        if next_publication_unit(brain_id, root_id) != unit:
            return True
        identity_checkpoint()
        outcome = record_revision_publication_check(
            brain_id, root_id, unit["cursor"], unit["unit_id"], exc.code,
        )
        if outcome == "approved":
            # Never fail/skip an attempt that may already have written data.
            # The durable brain reservation remains until replay/recovery.
            raise BrainPublicationBusy from exc
        logger.warning("Staged source lease not acquired task=%s code=%s", root_id, exc.code)
        advance_publication(brain_id, root_id, unit["cursor"])
        from src.core.read_replica.revision import bump_published_revision

        bump_published_revision(brain_id)
    return True


def _conflict_touches(operation):
    if operation.get("adapter") != "graph":
        return None, None
    if operation.get("method") not in {"add_relationship", "deprecate_relationship"}:
        return None, None
    args = operation.get("args") or {}
    predicate = args.get("predicate") or {}
    subject = args.get("subject") or {}
    fact_id = predicate.get("uuid") if isinstance(predicate, dict) else None
    subject_uuid = subject.get("uuid") if isinstance(subject, dict) else None
    return fact_id, subject_uuid


def _record_conflict_scope(operation, fact_ids, subject_uuids):
    if operation.get("adapter") == "graph" and operation.get("method") == "add_relationships":
        for row in operation["args"]["relationships"]:
            _record_conflict_scope({"adapter": "graph", "method": "add_relationship", "args": row},
                                   fact_ids, subject_uuids)
        return
    fact_id, subject_uuid = _conflict_touches(operation)
    if fact_id:
        fact_ids.append(str(fact_id))
    if subject_uuid:
        subject_uuids.append(str(subject_uuid))


def _collect_prior_conflict_touches(brain_id, root_id, fact_ids, subject_uuids):
    """Add already-published units to ingest conflict scope. True if a read failed."""
    incomplete = False
    for unit in ingest_staging.published_units_before_cursor(brain_id, root_id):
        if unit.get("revision_publication_check") not in {None, "approved"}:
            continue
        try:
            prior = load_output(brain_id, root_id, unit["output_ref"])
        except Exception:
            logger.exception(
                "failed to load prior staged output for conflict scope brain_id=%s root_id=%s ref=%s",
                brain_id,
                root_id,
                unit.get("output_ref"),
            )
            incomplete = True
            continue
        for operation in prior:
            _record_conflict_scope(operation, fact_ids, subject_uuids)
    return incomplete


def publish_staged_run(brain_id, root_id, acquire_gate, data_client, vector_client, graph_client=None):
    """Apply staged units while the caller's exclusive brain gate is held."""
    fact_ids = []
    subject_uuids = []

    def replay(target, operation_id, operation):
        identity_checkpoint()
        if operation["adapter"] == "revision":
            from src.core.saving.source_passages import current_revision_ids
            from src.core.saving.source_revision_lock import source_revision_checkpoint

            if operation["method"] != "check_basis":
                raise ValueError("Unsupported staged source revision operation")
            unit = operation["unit"]
            run = ingest_cancellation._runs(brain_id).find_one({"_id": root_id})
            previous = (run or {}).get("units", {}).get(unit["unit_id"], {})
            decided = previous.get("revision_publication_check")
            if decided is not None:
                return decided
            args = operation["args"]
            live = current_revision_ids(data_client, brain_id, args["source_key"])
            outcome = (
                "approved" if not operation.get("resolution_skip") and live == args["chunk_ids"]
                else "skipped_ambiguous"
            )
            source_revision_checkpoint()
            decided = record_revision_publication_check(
                brain_id, root_id, unit["cursor"], unit["unit_id"], outcome,
            )
            if decided != "approved":
                logger.warning(
                    "Staged source changed before publication task=%s revision_status=%s",
                    root_id, decided,
                )
            return decided
        _record_conflict_scope(operation, fact_ids, subject_uuids)
        adapter = operation["adapter"]
        if adapter == "data":
            replay_data_operation(data_client, target, operation)
        elif adapter == "vector":
            replay_vector_operation(vector_client, target, operation)
        elif adapter == "graph" and graph_client is not None:
            recorded = graph_touch(brain_id, root_id, operation_id)
            def persist(touches):
                record_graph_touch(brain_id, root_id, operation_id, touches)
            replay_graph_operation(
                graph_client, target, operation,
                record_touch=None if recorded is not None else persist,
            )
        else:
            raise ValueError(f"Unsupported staged operation {operation_id}")

    replay.__dict__.update(
        graph_client=graph_client, vector_client=vector_client, root_id=root_id,
    )

    with acquire_gate(brain_id, root_id):
        identity_checkpoint()
        ingest_staging.move_graph_touches(brain_id, root_id)
        prior_incomplete = _collect_prior_conflict_touches(
            brain_id, root_id, fact_ids, subject_uuids
        )
        while publish_next_unit(brain_id, root_id, replay):
            pass
        run = ingest_cancellation._runs(brain_id).find_one({"_id": root_id})
        if not run or ingest_phase(run) != "publishing":
            return
        identity_checkpoint()
        finished = finish_publication(brain_id, root_id)
        if finished is None:
            return
        discard_outputs(brain_id, root_id)
        ingest_staging.discard_graph_touches(brain_id, root_id)
        ingest_staging.mark_cleanup_complete(brain_id, root_id)
        _request_site_sync_finalize(brain_id, root_id)
        if prior_incomplete:
            logger.warning(
                "skipping ingest conflict scan after incomplete prior-unit read brain_id=%s root_id=%s",
                brain_id,
                root_id,
            )
            return finished
        try:
            from src.core.saving.conflicts import maybe_detect_after_ingest

            maybe_detect_after_ingest(brain_id, fact_ids, subject_uuids=subject_uuids)
        except Exception:
            logger.exception(
                "conflict detection after staged publish failed brain_id=%s root_id=%s",
                brain_id,
                root_id,
            )
        return finished


def _request_site_sync_finalize(brain_id, root_id):
    try:
        from src.core.saving.url_sync import request_finalize

        request_finalize(brain_id, root_id)
    except Exception:
        logger.warning(
            "Could not queue website sync settlement brain_id=%s root_id=%s",
            brain_id, root_id, exc_info=True,
        )


def _rollback_steps(brain_id, root_id):
    ledger = graph_touches(brain_id, root_id)
    steps = []
    for cursor, unit in reversed(list(enumerate(units_to_unpublish(brain_id, root_id)))):
        operations = load_output(brain_id, root_id, unit["output_ref"])
        if (
            _starts_with_revision_check(operations)
            and unit.get("revision_publication_check") != "approved"
        ):
            continue  # This unit never started applying writes.
        base = publication_operation_id(root_id, cursor)
        for index, operation in reversed(list(enumerate(operations))):
            if operation["adapter"] == "revision":
                continue
            operation_id = f"{base}:{index}"
            steps.append((operation, ledger.get(operation_id), operation_id))
    return steps


def rollback_published_run(brain_id, root_id, data_client, vector_client, graph_client=None):
    steps = _rollback_steps(brain_id, root_id)
    ledger = graph_touches(brain_id, root_id)
    owned_edges = _owned_created_edge_uuids(ledger)
    try:
        for operation, touches, _operation_id in steps:
            if operation.get("adapter") != "graph":
                continue
            if graph_client is None:
                raise GraphRollbackUnsafe("Staged graph rollback requires a graph client")
            _precheck_graph_step(graph_client, operation, touches)
        _precheck_vector_removals(steps)
        _precheck_vector_writes(steps, vector_client, brain_id, root_id)
    except GraphRollbackUnsafe as exc:
        abort_publish_rollback(brain_id, root_id, str(exc))
        return

    done = set(rollback_done_ids(brain_id, root_id))

    def persist(item_ids):
        mark_rollback_done(brain_id, root_id, item_ids)
        done.update(item_ids)

    for operation, touches, operation_id in steps:
        adapter = operation["adapter"]
        try:
            if adapter == "data":
                if operation_id in done:
                    continue
                rollback_data_operation(data_client, brain_id, operation)
                persist([operation_id])
            elif adapter == "vector" and vector_client is not None:
                if operation_id in done:
                    continue
                if operation["method"] != "remove_vectors":
                    rollback_vector_operation(vector_client, brain_id, operation, touches)
                persist([operation_id])
            elif adapter == "graph" and graph_client is not None:
                rollback_graph_operation(
                    graph_client, brain_id, operation, touches,
                    owned_edge_uuids=owned_edges, done=done, mark_done=persist,
                    operation_id=operation_id,
                )
            else:
                raise ValueError(f"Unsupported staged rollback {adapter}")
        except GraphRollbackUnsafe as exc:
            set_rollback_reason(brain_id, root_id, str(exc))
            raise
        except Exception:
            set_rollback_reason(brain_id, root_id, "rollback_apply_failed")
            raise

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.constants.kg import Node, Predicate
from src.core.saving import ingest_cancellation as cancellation

pytestmark = pytest.mark.usefixtures("memory_graph_touches", "run")


class _MemoryCollection:
    def __init__(self, documents):
        self.documents = documents

    def find_one(self, query):
        row = self.documents.get(query.get("_id"))
        if row is None:
            return None
        if any(row.get(key) != value for key, value in query.items() if key != "_id"):
            return None
        return row.copy()

    def update_one(self, query, update, upsert=False):
        task_id = query["_id"]
        if upsert:
            self.documents.setdefault(task_id, {"_id": task_id, **update.get("$setOnInsert", {})})
        row = self.documents[task_id]
        if "revision" in query and row.get("revision") != query["revision"]:
            return SimpleNamespace(modified_count=0)
        row.update(update.get("$set", {}))
        return SimpleNamespace(modified_count=1)

    def find(self, query):
        return [row.copy() for row in self.documents.values()]


@pytest.fixture
def run(monkeypatch):
    documents = {}
    store = _MemoryCollection(documents)
    monkeypatch.setenv("INGESTION_CANCELLATION_ENABLED", "1")
    monkeypatch.setattr(
        cancellation, "_runs",
        lambda brain_id: store if brain_id == "brain" else Mock(
            find_one=Mock(return_value=None), find=Mock(return_value=[]),
        ),
    )
    cancellation.register("brain", "root")
    return documents


class FakeGraph:
    """In-memory graph with Neo4j MERGE/DELETE semantics and JSON-string observations."""

    def __init__(self):
        self.nodes = {}
        self.edges = {}
        self.remove_nodes_calls = 0
        self.fail_remove_nodes_on = None

    def _shape_observations(self, value):
        if value is None:
            return None
        if isinstance(value, str):
            return value
        return json.dumps(value, default=str)

    def _store_node(self, node):
        payload = node.model_dump(mode="json") if hasattr(node, "model_dump") else dict(node)
        uuid = payload["uuid"]
        observations = self._shape_observations(payload.get("observations"))
        properties = dict(payload.get("properties") or {})
        if observations is not None:
            properties["observations"] = observations
        stored = {
            "uuid": uuid,
            "name": payload.get("name") or "",
            "labels": list(payload.get("labels") or []),
            "description": payload.get("description") or "",
            "properties": properties,
            "polarity": payload.get("polarity") or "neutral",
            "metadata": payload.get("metadata"),
            "happened_at": payload.get("happened_at"),
            "last_updated": payload.get("last_updated"),
            "observations": observations,
        }
        existing = self.nodes.get(uuid)
        if existing is None:
            self.nodes[uuid] = stored
            return stored
        merged_props = dict(existing.get("properties") or {})
        merged_props.update(stored["properties"])
        for key in ("source_chunk_ids", "aliases", "ingest_task_ids"):
            previous = existing.get("properties", {}).get(key) or existing.get(key)
            incoming = stored["properties"].get(key)
            if isinstance(previous, list) or isinstance(incoming, list):
                merged_props[key] = list(dict.fromkeys([*(previous or []), *(incoming or [])]))
        stored["properties"] = merged_props
        if stored.get("description") and existing.get("description") and stored["description"] != existing["description"]:
            stored["description"] = existing["description"] + " | " + stored["description"]
        elif not stored.get("description"):
            stored["description"] = existing.get("description") or ""
        for field in ("name", "polarity", "metadata", "happened_at", "last_updated", "observations"):
            if stored.get(field) in (None, "", []):
                stored[field] = existing.get(field)
        self.nodes[uuid] = stored
        return stored

    def add_nodes(self, nodes, brain_id, identification_params=None, metadata=None):
        return [self._store_node(node) and node for node in nodes]

    def add_relationship(self, subject, predicate, to_object, brain_id):
        pred = predicate.model_dump(mode="json") if hasattr(predicate, "model_dump") else dict(predicate)
        uuid = pred["uuid"]
        stored = {
            "uuid": uuid,
            "name": pred.get("name") or "",
            "description": pred.get("description") or "",
            "properties": dict(pred.get("properties") or {}),
            "subject": getattr(subject, "uuid", None) or subject.get("uuid"),
            "object": getattr(to_object, "uuid", None) or to_object.get("uuid"),
        }
        existing = self.edges.get(uuid)
        if existing:
            props = dict(existing.get("properties") or {})
            props.update(stored["properties"])
            stored["properties"] = props
            stored["subject"] = existing["subject"]
            stored["object"] = existing["object"]
            if not stored.get("description"):
                stored["description"] = existing.get("description") or ""
        self.edges[uuid] = stored
        return "ok"

    def get_by_uuid(self, uuid, brain_id):
        nodes = self.get_by_uuids([uuid], brain_id)
        return nodes[0] if nodes else None

    def get_by_uuids(self, uuids, brain_id):
        found = []
        for uuid in uuids:
            stored = self.nodes.get(uuid)
            if stored is None:
                continue
            observations = stored.get("observations")
            if isinstance(observations, str):
                observations = json.loads(observations)
            kwargs = {
                "uuid": stored["uuid"],
                "name": stored["name"],
                "labels": stored["labels"],
                "description": stored.get("description") or "",
                "properties": dict(stored.get("properties") or {}),
                "polarity": stored.get("polarity") or "neutral",
            }
            if observations is not None:
                kwargs["observations"] = observations
            if stored.get("metadata") is not None:
                kwargs["metadata"] = stored["metadata"]
            found.append(Node(**kwargs))
        return found

    def get_triples_by_uuid(self, uuids, brain_id):
        triples = []
        for uuid in uuids:
            edge = self.edges.get(uuid)
            if edge is None:
                continue
            subject = self.get_by_uuid(edge["subject"], brain_id) or Node(
                uuid=edge["subject"], name="", labels=["ENTITY"],
            )
            obj = self.get_by_uuid(edge["object"], brain_id) or Node(
                uuid=edge["object"], name="", labels=["ENTITY"],
            )
            triples.append((
                subject,
                Predicate(
                    uuid=edge["uuid"],
                    name=edge["name"],
                    description=edge.get("description") or "",
                    properties=dict(edge.get("properties") or {}),
                ),
                obj,
            ))
        return triples

    def list_incident_relationship_uuids(self, uuids, brain_id):
        found = {uuid: [] for uuid in uuids}
        for edge_id, edge in self.edges.items():
            for uuid in uuids:
                if edge["subject"] == uuid or edge["object"] == uuid:
                    found[uuid].append(edge_id)
        return found

    def remove_nodes(self, uuids, brain_id):
        self.remove_nodes_calls += 1
        if self.fail_remove_nodes_on == self.remove_nodes_calls:
            raise RuntimeError("injected remove_nodes failure")
        removed = []
        for uuid in uuids:
            if uuid not in self.nodes:
                continue
            if self.list_incident_relationship_uuids([uuid], brain_id).get(uuid):
                raise ValueError(f"Cannot delete node {uuid} with remaining relationships")
            removed.append(self.nodes.pop(uuid))
        return removed

    def remove_relationships(self, relationships, brain_id):
        deleted = []
        for _subject, pred, _obj in relationships:
            uuid = pred.get("uuid") if isinstance(pred, dict) else getattr(pred, "uuid", None)
            if uuid and uuid in self.edges:
                deleted.append(self.edges.pop(uuid))
        return deleted

    def update_properties(self, uuid, updating, brain_id, new_properties, properties_to_remove):
        target = self.nodes if updating == "node" else self.edges
        stored = target.get(uuid)
        if stored is None:
            return None
        props = dict(stored.get("properties") or {})
        for key, value in (new_properties or {}).items():
            if key in ("name", "description", "polarity", "metadata", "observations", "happened_at", "last_updated"):
                stored[key] = value
                if key == "observations":
                    stored["observations"] = self._shape_observations(value)
                    props["observations"] = stored["observations"]
            else:
                props[key] = value
        for key in properties_to_remove or []:
            if key in ("name", "description", "polarity", "metadata", "observations", "happened_at", "last_updated"):
                stored[key] = "" if key in {"name", "description"} else None
            props.pop(key, None)
        stored["properties"] = props
        return stored


def _person(uuid, name, **kwargs):
    return Node(uuid=uuid, name=name, labels=["PERSON"], **kwargs)


def _rel(uuid, name="KNOWS", **kwargs):
    kwargs.setdefault("description", "")
    return Predicate(uuid=uuid, name=name, **kwargs)


def _node_op(*nodes):
    return {
        "adapter": "graph",
        "method": "add_nodes",
        "args": {
            "nodes": [node.model_dump(mode="json") for node in nodes],
            "identification_params": None,
            "metadata": None,
        },
    }


def _rel_op(subject, predicate, obj):
    return {
        "adapter": "graph",
        "method": "add_relationship",
        "args": {
            "subject": subject.model_dump(mode="json"),
            "predicate": predicate.model_dump(mode="json"),
            "to_object": obj.model_dump(mode="json"),
        },
    }


def _update_op(uuid, updating, new_properties, properties_to_remove=None):
    return {
        "adapter": "graph",
        "method": "update_properties",
        "args": {
            "uuid": uuid,
            "updating": updating,
            "new_properties": new_properties,
            "properties_to_remove": properties_to_remove or [],
        },
    }


def _publish_graph(monkeypatch, tmp_path, operations, graph, root_id="staged"):
    from src.core.saving import (
        ingest_access_gate as gate, ingest_publication, ingest_staging as staging,
    )

    monkeypatch.setenv("INGEST_PUBLICATION_LOCK_DIR", str(tmp_path))
    monkeypatch.setattr(gate, "_gates", cancellation._runs)
    outputs = getattr(ingest_publication.load_output, "outputs", None)
    if not isinstance(outputs, dict):
        outputs = {}
        def load_output(_brain, root, _ref):
            return outputs[root]
        load_output.outputs = outputs
        monkeypatch.setattr(ingest_publication, "load_output", load_output)
        monkeypatch.setattr(ingest_publication, "finish_publication", lambda *args, **kwargs: None)
    outputs[root_id] = operations
    staging.create_run("brain", root_id)
    unit = staging.register_unit("brain", root_id, "unit-0", {"payload": {}})
    claim = staging.claim_unit("brain", root_id, unit)
    assert staging.complete_unit("brain", root_id, unit, claim, "graph-ops")
    staging.seal_units("brain", root_id)
    assert staging.close_staging("brain", root_id)["status"] == "publishing"
    ingest_publication.publish_staged_run(
        "brain", root_id, gate.publication_gate, Mock(), Mock(), graph,
    )
    cancellation._runs("brain").update_one(
        {"_id": root_id},
        {"$set": {"status": "publish_partial"}},
    )
    return graph


def test_rollback_created_only_nodes_and_edges(monkeypatch, tmp_path):
    from src.core.saving import ingest_publication, ingest_staging as staging

    alice = _person("alice-1", "Alice")
    bob = _person("bob-1", "Bob")
    knows = _rel("rel-1", properties={"note": "new"})
    graph = FakeGraph()
    _publish_graph(monkeypatch, tmp_path, [_node_op(alice, bob), _rel_op(alice, knows, bob)], graph)
    assert set(graph.nodes) == {"alice-1", "bob-1"}
    assert set(graph.edges) == {"rel-1"}
    ledger = staging.graph_touches("brain", "staged")
    assert any(touch["created"] for touches in ledger.values() for touch in touches)

    ingest_publication.rollback_published_run("brain", "staged", Mock(), Mock(), graph)
    staging.finish_publish_rollback("brain", "staged")
    assert graph.nodes == {}
    assert graph.edges == {}
    stored = cancellation._runs("brain").find_one({"_id": "staged"})
    assert stored["status"] == "failed"
    assert stored["pending_cleanup"] is True


def test_rollback_reused_node_restores_prior_properties(monkeypatch, tmp_path):
    from src.core.saving import ingest_publication, ingest_staging as staging

    graph = FakeGraph()
    graph.add_nodes([_person("alice-1", "Alice", properties={"note": "old", "keep": "yes"})], "brain")
    updated = _person("alice-1", "Alice", properties={"note": "new", "keep": "yes", "extra": "added"})
    _publish_graph(monkeypatch, tmp_path, [_node_op(updated)], graph)
    assert graph.nodes["alice-1"]["properties"]["note"] == "new"
    assert graph.nodes["alice-1"]["properties"]["extra"] == "added"
    touches = [touch for touches in staging.graph_touches("brain", "staged").values() for touch in touches]
    assert touches[0]["created"] is False
    assert touches[0]["prior"]["properties"]["note"] == "old"

    ingest_publication.rollback_published_run("brain", "staged", Mock(), Mock(), graph)
    staging.finish_publish_rollback("brain", "staged")
    assert "alice-1" in graph.nodes
    assert graph.nodes["alice-1"]["properties"]["note"] == "old"
    assert graph.nodes["alice-1"]["properties"]["keep"] == "yes"
    assert "extra" not in graph.nodes["alice-1"]["properties"]


def test_rollback_reused_node_keeps_foreign_edges(monkeypatch, tmp_path):
    from src.core.saving import ingest_publication, ingest_staging as staging

    graph = FakeGraph()
    alice = _person("alice-1", "Alice", properties={"note": "old"})
    bob = _person("bob-1", "Bob")
    carol = _person("carol-1", "Carol")
    graph.add_nodes([alice, bob, carol], "brain")
    graph.add_relationship(alice, _rel("foreign-1", "KNOWS", properties={"owned": "other"}), carol, "brain")
    published_alice = _person("alice-1", "Alice", properties={"note": "new"})
    our_rel = _rel("rel-1", "KNOWS", properties={"owned": "this-run"})
    _publish_graph(
        monkeypatch, tmp_path,
        [_node_op(published_alice), _rel_op(alice, our_rel, bob)],
        graph,
    )
    assert set(graph.edges) == {"foreign-1", "rel-1"}
    assert graph.nodes["alice-1"]["properties"]["note"] == "new"

    ingest_publication.rollback_published_run("brain", "staged", Mock(), Mock(), graph)
    staging.finish_publish_rollback("brain", "staged")
    assert "alice-1" in graph.nodes
    assert "bob-1" in graph.nodes
    assert "carol-1" in graph.nodes
    assert "rel-1" not in graph.edges
    assert "foreign-1" in graph.edges
    assert graph.nodes["alice-1"]["properties"]["note"] == "old"


def test_rollback_created_node_with_foreign_edges_is_kept(monkeypatch, tmp_path):
    from src.core.saving import ingest_publication, ingest_staging as staging

    graph = FakeGraph()
    alice = _person("alice-1", "Alice")
    bob = _person("bob-1", "Bob")
    _publish_graph(
        monkeypatch, tmp_path,
        [_node_op(alice), _rel_op(alice, _rel("rel-1"), bob)],
        graph,
    )
    graph.add_nodes([bob], "brain")
    graph.add_relationship(alice, _rel("foreign-1", "KNOWS"), bob, "brain")

    ingest_publication.rollback_published_run("brain", "staged", Mock(), Mock(), graph)
    staging.finish_publish_rollback("brain", "staged")
    assert "alice-1" in graph.nodes
    assert "rel-1" not in graph.edges
    assert "foreign-1" in graph.edges


def test_rollback_failure_midway_is_retryable(monkeypatch, tmp_path):
    from src.core.saving import ingest_publication, ingest_staging as staging

    graph = FakeGraph()
    alice = _person("alice-1", "Alice")
    bob = _person("bob-1", "Bob")
    _publish_graph(monkeypatch, tmp_path, [_node_op(alice, bob)], graph)
    graph.fail_remove_nodes_on = 2

    with pytest.raises(RuntimeError, match="injected remove_nodes failure"):
        ingest_publication.rollback_published_run("brain", "staged", Mock(), Mock(), graph)
    stored = cancellation._runs("brain").find_one({"_id": "staged"})
    assert stored["status"] == "publish_partial"
    assert stored["rollback_reason"] == "rollback_apply_failed"
    assert cancellation.public_state("brain", "staged", {})["rollback_reason"] == "rollback_apply_failed"
    remaining = set(graph.nodes)
    assert remaining in ({"alice-1"}, {"bob-1"})
    assert stored.get("rollback_done")

    graph.fail_remove_nodes_on = None
    cancellation._runs("brain").update_one(
        {"_id": "staged"},
        {"$set": {"status": "rollback_failed", "pending_cleanup": False}},
    )
    ingest_publication.rollback_published_run("brain", "staged", Mock(), Mock(), graph)
    staging.finish_publish_rollback("brain", "staged")
    assert graph.nodes == {}
    stored = cancellation._runs("brain").find_one({"_id": "staged"})
    assert stored["status"] == "failed"
    assert stored["pending_cleanup"] is True


def test_rollback_precheck_aborts_without_partial_state(monkeypatch, tmp_path):
    from src.core.saving import ingest_publication, ingest_staging as staging

    graph = FakeGraph()
    alice = _person("alice-1", "Alice")
    _publish_graph(monkeypatch, tmp_path, [_node_op(alice)], graph)
    staging.discard_graph_touches("brain", "staged")

    ingest_publication.rollback_published_run("brain", "staged", Mock(), Mock(), graph)
    stored = cancellation._runs("brain").find_one({"_id": "staged"})
    assert stored["status"] == "rollback_failed"
    assert stored["pending_cleanup"] is False
    assert "created/reused markers" in stored["rollback_reason"]
    assert "alice-1" in graph.nodes
    assert cancellation.public_state("brain", "staged", {})["status"] == "rollback_failed"

    ingest_publication.rollback_published_run("brain", "staged", Mock(), Mock(), graph)
    stored = cancellation._runs("brain").find_one({"_id": "staged"})
    assert stored["status"] == "rollback_failed"
    assert "alice-1" in graph.nodes


def test_rollback_deletes_created_node_after_later_update(monkeypatch, tmp_path):
    from src.core.saving import ingest_publication, ingest_staging as staging

    alice = _person("alice-1", "Alice", properties={"note": "created"})
    graph = FakeGraph()
    _publish_graph(
        monkeypatch, tmp_path,
        [_node_op(alice), _update_op("alice-1", "node", {"note": "updated"})],
        graph,
    )
    assert graph.nodes["alice-1"]["properties"]["note"] == "updated"

    ingest_publication.rollback_published_run("brain", "staged", Mock(), Mock(), graph)
    staging.finish_publish_rollback("brain", "staged")
    assert graph.nodes == {}
    stored = cancellation._runs("brain").find_one({"_id": "staged"})
    node_done = [item for item in (stored.get("rollback_done") or []) if item.endswith(":node:alice-1")]
    assert len(node_done) >= 2


def test_rollback_deletes_created_node_after_later_add_nodes_retouch(monkeypatch, tmp_path):
    from src.core.saving import ingest_publication, ingest_staging as staging

    created = _person("alice-1", "Alice", properties={"note": "created"})
    retouch = _person("alice-1", "Alice", properties={"note": "retouched"})
    graph = FakeGraph()
    _publish_graph(monkeypatch, tmp_path, [_node_op(created), _node_op(retouch)], graph)
    assert graph.nodes["alice-1"]["properties"]["note"] == "retouched"
    touches = [touch for values in staging.graph_touches("brain", "staged").values() for touch in values]
    created_flags = [touch["created"] for touch in touches if touch["uuid"] == "alice-1"]
    assert created_flags == [True, False]

    ingest_publication.rollback_published_run("brain", "staged", Mock(), Mock(), graph)
    staging.finish_publish_rollback("brain", "staged")
    assert graph.nodes == {}


def test_rollback_deletes_created_edge_after_later_update(monkeypatch, tmp_path):
    from src.core.saving import ingest_publication, ingest_staging as staging

    alice = _person("alice-1", "Alice")
    bob = _person("bob-1", "Bob")
    knows = _rel("rel-1", properties={"note": "created"})
    graph = FakeGraph()
    _publish_graph(
        monkeypatch, tmp_path,
        [
            _node_op(alice, bob),
            _rel_op(alice, knows, bob),
            _update_op("rel-1", "relationship", {"note": "updated"}),
        ],
        graph,
    )
    assert graph.edges["rel-1"]["properties"]["note"] == "updated"

    ingest_publication.rollback_published_run("brain", "staged", Mock(), Mock(), graph)
    staging.finish_publish_rollback("brain", "staged")
    assert graph.edges == {}
    assert graph.nodes == {}


def test_rollback_deletes_created_edge_after_later_add_relationship_retouch(monkeypatch, tmp_path):
    from src.core.saving import ingest_publication, ingest_staging as staging

    alice = _person("alice-1", "Alice")
    bob = _person("bob-1", "Bob")
    created = _rel("rel-1", properties={"note": "created"})
    retouch = _rel("rel-1", properties={"note": "retouched"})
    graph = FakeGraph()
    _publish_graph(
        monkeypatch, tmp_path,
        [
            _node_op(alice, bob),
            _rel_op(alice, created, bob),
            _rel_op(alice, retouch, bob),
        ],
        graph,
    )
    assert graph.edges["rel-1"]["properties"]["note"] == "retouched"
    touches = [touch for values in staging.graph_touches("brain", "staged").values() for touch in values]
    created_flags = [touch["created"] for touch in touches if touch["uuid"] == "rel-1"]
    assert created_flags == [True, False]

    ingest_publication.rollback_published_run("brain", "staged", Mock(), Mock(), graph)
    staging.finish_publish_rollback("brain", "staged")
    assert graph.edges == {}
    assert graph.nodes == {}


def test_publish_records_created_versus_reused_before_merge(monkeypatch, tmp_path):
    from src.core.saving import ingest_staging as staging

    graph = FakeGraph()
    graph.add_nodes([_person("alice-1", "Alice", properties={"note": "old"})], "brain")
    alice = _person("alice-1", "Alice", properties={"note": "new"})
    bob = _person("bob-1", "Bob")
    _publish_graph(monkeypatch, tmp_path, [_node_op(alice, bob)], graph)
    touches = [touch for values in staging.graph_touches("brain", "staged").values() for touch in values]
    by_uuid = {touch["uuid"]: touch for touch in touches}
    assert by_uuid["alice-1"]["created"] is False
    assert by_uuid["alice-1"]["prior"]["properties"]["note"] == "old"
    assert by_uuid["bob-1"]["created"] is True
    assert by_uuid["bob-1"]["prior"] is None


def test_graph_markers_never_grow_the_run_document(monkeypatch, tmp_path):
    from src.core.saving import ingest_staging as staging

    people = [_person(f"person-{index}", f"Person {index}") for index in range(40)]
    _publish_graph(monkeypatch, tmp_path, [_node_op(person) for person in people], FakeGraph())
    assert not cancellation._runs("brain").find_one({"_id": "staged"}).get("graph_touches")
    assert len(staging.graph_touches("brain", "staged")) == 40


def test_recording_a_marker_does_not_write_the_run(run):
    from src.core.saving import ingest_staging as staging

    run["staged"] = {"_id": "staged", "status": "publishing", "revision": "before", "units": {}}
    staging.record_graph_touch("brain", "staged", "op:0", [{"uuid": "a", "created": True}])
    staging.record_graph_touch("brain", "staged", "op:0", [{"uuid": "a", "created": False}])
    assert run["staged"]["revision"] == "before"
    assert staging.graph_touch("brain", "staged", "op:0") == [{"uuid": "a", "created": True}]


@pytest.mark.parametrize("interrupted", [False, True])
def test_markers_from_an_older_engine_survive_the_move(run, interrupted):
    from src.core.saving import ingest_staging as staging

    old = {f"op:{index}": [{"uuid": str(index), "created": index % 2 == 0}] for index in range(6)}
    run["staged"] = {
        "_id": "staged", "status": "publishing", "revision": "", "units": {},
        "publication_cursor": 3, "graph_touches": dict(old),
    }
    if interrupted:
        staging._save_graph_touch(cancellation._graph_touches("brain"), "staged", "op:0", old["op:0"])
    assert staging.graph_touch("brain", "staged", "op:5") == old["op:5"]
    assert staging.graph_touches("brain", "staged") == old

    staging.move_graph_touches("brain", "staged")
    staging.move_graph_touches("brain", "staged")
    assert run["staged"]["graph_touches"] == {}
    assert run["staged"]["publication_cursor"] == 3
    assert staging.graph_touches("brain", "staged") == old
    staging.record_graph_touch("brain", "staged", "op:1", [{"uuid": "1", "created": True}])
    assert staging.graph_touch("brain", "staged", "op:1") == old["op:1"]


def test_finished_rollback_removes_only_its_own_markers(run, monkeypatch, tmp_path):
    from src.core.saving import ingest_publication, ingest_recovery, ingest_staging as staging

    graph = FakeGraph()
    _publish_graph(monkeypatch, tmp_path, [_node_op(_person("alice-1", "Alice"))], graph)
    run["other"] = {"_id": "other", "status": "publishing", "revision": "", "units": {}}
    staging.record_graph_touch("brain", "other", "op:0", [{"uuid": "b", "created": True}])
    ingest_publication.rollback_published_run("brain", "staged", Mock(), Mock(), graph)
    staging.finish_publish_rollback("brain", "staged")
    monkeypatch.setattr(ingest_recovery, "discard_outputs", lambda *_: None)
    ingest_recovery.cleanup_abandoned_staging("brain", "staged")
    assert graph.nodes == {}
    assert staging.graph_touches("brain", "staged") == {}
    assert staging.graph_touches("brain", "other") == {"op:0": [{"uuid": "b", "created": True}]}


def test_import_interrupted_on_an_older_engine_resumes_and_can_still_be_undone(run, monkeypatch, tmp_path):
    from src.core.saving import ingest_access_gate as gate, ingest_publication, ingest_staging as staging

    monkeypatch.setenv("INGEST_PUBLICATION_LOCK_DIR", str(tmp_path))
    monkeypatch.setattr(gate, "_gates", cancellation._runs)
    monkeypatch.setattr(ingest_publication, "finish_publication", lambda *_: None)
    outputs = {f"ref-{index}": [_node_op(_person(f"person-{index}", f"Person {index}"))] for index in range(4)}
    monkeypatch.setattr(ingest_publication, "load_output", lambda brain, root, ref: outputs[ref])
    staging.create_run("brain", "staged")
    units = [staging.register_unit("brain", "staged", f"unit-{index}", {"payload": {}}) for index in range(4)]
    for index, unit in enumerate(units):
        claim = staging.claim_unit("brain", "staged", unit)
        assert staging.complete_unit("brain", "staged", unit, claim, f"ref-{index}")
    staging.seal_units("brain", "staged")
    assert staging.close_staging("brain", "staged")["status"] == "publishing"

    graph = FakeGraph()
    old = {}
    for cursor in range(2):
        operation = outputs[f"ref-{cursor}"][0]
        operation_id = f"{staging.publication_operation_id('staged', cursor)}:0"
        ingest_publication.replay_graph_operation(
            graph, "brain", operation,
            record_touch=lambda touches, key=operation_id: old.__setitem__(key, touches),
        )
    run["staged"].update(publication_cursor=1, graph_touches=dict(old))
    assert gate.reserve_publication("brain", "staged")

    ingest_publication.publish_staged_run("brain", "staged", gate.publication_gate, Mock(), Mock(), graph)
    assert set(graph.nodes) == {f"person-{index}" for index in range(4)}
    assert run["staged"]["publication_cursor"] == 4
    ledger = staging.graph_touches("brain", "staged")
    assert len(ledger) == 4
    assert all(ledger[key] == touches for key, touches in old.items())
    assert all(touch["created"] for touches in ledger.values() for touch in touches)

    run["staged"]["status"] = "publish_partial"
    ingest_publication.rollback_published_run("brain", "staged", Mock(), Mock(), graph)
    assert graph.nodes == {}


def _pointer(vector_id):
    from src.lib.postgresql.vectors import string_to_int64

    return string_to_int64(vector_id)


def test_saved_facts_keep_pointing_at_their_vectors(monkeypatch):
    from src.adapters import embeddings
    from src.constants.embeddings import Vector
    from src.core.saving import ingest_publication, ingest_write_buffer

    captured = []
    monkeypatch.setattr(
        ingest_write_buffer, "capture_vector_write",
        lambda brain, vectors, store: captured.append({
            "adapter": "vector", "method": "add_vectors",
            "args": {"vectors": [vector.model_dump(mode="json") for vector in vectors], "store": store},
        }) or True,
    )
    pointer, = embeddings.VectorStoreAdapter().add_vectors(
        [Vector(id="", embeddings=[0.1], metadata={"uuid": "fact-1"})], "relationships", "brain",
    )
    saved = ingest_publication.assign_publication_ids("publish:root:0", captured)
    assert [_pointer(vector["id"]) for vector in saved[0]["args"]["vectors"]] == [pointer]


def test_a_vector_without_an_id_gets_the_same_one_on_every_try():
    from src.core.saving.ingest_publication import assign_publication_ids

    operation = {"adapter": "vector", "method": "add_vectors", "args": {"vectors": [{"metadata": {}}], "store": "data"}}
    first, second = (assign_publication_ids("publish:root:0", [operation]) for _ in range(2))
    assert first == second
    assert first[0]["args"]["vectors"][0]["id"]


class FakeVectors:
    def __init__(self, ids=(), records=()):
        from src.constants.embeddings import Vector

        self.records = {}
        for item in ids:
            self.records[item] = Vector(id=str(item), embeddings=[0.0], metadata={})
        for vector in records:
            self.records[_pointer(vector.id)] = vector
        self.ids = set(self.records)

    def add_vectors(self, vectors, store, brain_id):
        for vector in vectors:
            key = _pointer(vector.id)
            self.records[key] = vector
            self.ids.add(key)

    def get_by_ids(self, ids, _store, _brain_id, consistency_level=None):
        del consistency_level
        found = []
        for item in ids:
            record = self.records.get(item if isinstance(item, int) else _pointer(item))
            if record is not None:
                found.append(record)
        return found

    def remove_vectors(self, ids, store, brain_id):
        for item in ids:
            key = item if isinstance(item, int) else _pointer(item)
            self.records.pop(key, None)
            self.ids.discard(key)


def _vector_op(method, *ids, embeddings=None, metadata=None):
    if method == "add_vectors":
        args = {"vectors": [{
            "id": item,
            "embeddings": list(embeddings or [0.1]),
            "metadata": dict(metadata or {}),
        } for item in ids]}
    else:
        args = {"ids": [_pointer(item) for item in ids]}
    return {"adapter": "vector", "method": method, "args": {**args, "store": "relationships"}}


def _publish_with_vectors(monkeypatch, tmp_path, operations, vectors, root_id="staged"):
    from src.core.saving import ingest_publication

    graph = FakeGraph()
    publish = ingest_publication.publish_staged_run
    monkeypatch.setattr(
        ingest_publication, "publish_staged_run",
        lambda brain, root, gate, data, _vectors, client=None: publish(
            brain, root, gate, data, vectors, client,
        ),
    )
    _publish_graph(monkeypatch, tmp_path, operations, graph, root_id=root_id)
    return graph


def test_rollback_continues_past_a_vector_the_import_added_and_removed(monkeypatch, tmp_path):
    from src.core.saving import ingest_publication, ingest_staging as staging

    vectors = FakeVectors({_pointer("rel:old")})
    graph = _publish_with_vectors(monkeypatch, tmp_path, [
        _node_op(_person("alice-1", "Alice")),
        _vector_op("add_vectors", "rel:1", "rel:2"),
        _vector_op("remove_vectors", "rel:2"),
        _node_op(_person("bob-1", "Bob")),
    ], vectors)
    assert vectors.ids == {_pointer("rel:1"), _pointer("rel:old")}

    ingest_publication.rollback_published_run("brain", "staged", Mock(), vectors, graph)
    staging.finish_publish_rollback("brain", "staged")
    assert graph.nodes == {}
    assert vectors.ids == {_pointer("rel:old")}
    assert cancellation._runs("brain").find_one({"_id": "staged"})["status"] == "failed"


@pytest.mark.parametrize("operations", [
    [_vector_op("remove_vectors", "rel:old")],
    [_vector_op("remove_vectors", "rel:old"), _vector_op("add_vectors", "rel:old")],
])
def test_rollback_changes_nothing_when_a_removed_vector_was_there_before(monkeypatch, tmp_path, operations):
    from src.core.saving import ingest_publication

    vectors = FakeVectors({_pointer("rel:old")})
    graph = _publish_with_vectors(
        monkeypatch, tmp_path,
        [_node_op(_person("alice-1", "Alice")), *operations],
        vectors,
    )
    before = set(vectors.ids)

    ingest_publication.rollback_published_run("brain", "staged", Mock(), vectors, graph)
    stored = cancellation._runs("brain").find_one({"_id": "staged"})
    assert stored["status"] == "rollback_failed"
    assert "cannot be restored" in stored["rollback_reason"]
    assert "alice-1" in graph.nodes
    assert vectors.ids == before


def test_rollback_keeps_a_vector_that_existed_before_add_vectors_overwrote_it(
    monkeypatch, tmp_path,
):
    from src.constants.embeddings import Vector
    from src.core.saving import ingest_publication, ingest_staging as staging

    original = Vector(id="rel:old", embeddings=[0.9, 0.8], metadata={"note": "kept"})
    vectors = FakeVectors(records=[original])
    graph = _publish_with_vectors(
        monkeypatch, tmp_path, [_vector_op("add_vectors", "rel:old")], vectors,
    )
    overwritten = vectors.get_by_ids(["rel:old"], "relationships", "brain")
    assert overwritten[0].embeddings == [0.1]
    touches = [
        touch
        for values in staging.graph_touches("brain", "staged").values()
        for touch in values
    ]
    assert touches[0]["created"] is False
    assert "embeddings_f32" in touches[0]["prior"]
    assert "embeddings" not in touches[0]["prior"]
    assert touches[0]["prior"]["metadata"]["note"] == "kept"
    assert touches[0]["published_hash"]

    ingest_publication.rollback_published_run("brain", "staged", Mock(), vectors, graph)
    staging.finish_publish_rollback("brain", "staged")
    restored = vectors.get_by_ids(["rel:old"], "relationships", "brain")
    assert _pointer("rel:old") in vectors.ids
    assert restored[0].embeddings == pytest.approx([0.9, 0.8])
    assert restored[0].metadata["note"] == "kept"
    assert not graph.nodes
    assert cancellation.public_state("brain", "staged", {})["status"] == "failed"

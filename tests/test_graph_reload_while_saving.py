import os
import uuid

import psycopg2
import pytest

from src.constants.kg import Node, Predicate
from src.lib.postgresql._naming import brain_db_name
from src.lib.postgresql._provisioning import connect_kwargs


def _ready():
    try:
        psycopg2.connect(**connect_kwargs("postgres")).close()
    except Exception:
        return False
    return True


pytestmark = pytest.mark.skipif(not _ready(), reason="Local PostgreSQL is required")


@pytest.fixture
def brain_id():
    value = "reload" + uuid.uuid4().hex[:12]
    yield value
    conn = psycopg2.connect(**connect_kwargs("postgres"))
    conn.autocommit = True
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = %s",
                (brain_db_name(value),),
            )
            cur.execute(f'DROP DATABASE IF EXISTS "{brain_db_name(value)}"')
    finally:
        conn.close()


def test_saving_a_section_does_not_reload_the_graph_for_its_own_writes(brain_id, monkeypatch):
    from src.lib.postgresql import graph_store
    from src.lib.postgresql.networkx_client import NetworkXGraphClient

    client = NetworkXGraphClient()
    client.add_nodes([Node(uuid="hub", name="Hub", labels=["TOPIC"])], brain_id)
    monkeypatch.setattr(graph_store, "_GRAPH_COUNTS_TTL_SECONDS", 0)
    reloads = []
    reload_once = graph_store.PostgreSQLGraphStore._reload_brain_once
    monkeypatch.setattr(
        graph_store.PostgreSQLGraphStore, "_reload_brain_once",
        lambda self, brain: reloads.append(brain) or reload_once(self, brain),
    )
    hub = client.get_by_uuids(["hub"], brain_id)[0]
    reloads.clear()
    with client.batch_writes(brain_id):
        for index in range(5):
            node = Node(uuid=f"event-{index}", name=f"Event {index}", labels=["EVENT"])
            client.add_nodes([node], brain_id)
            client.add_relationship(node, Predicate(uuid=f"rel-{index}", name="TARGETED", description="Fact"), hub, brain_id)
            assert client.get_by_uuids([node.uuid], brain_id)[0].name == node.name
    assert reloads == []
    assert len(client.get_triples_by_uuid([f"rel-{index}" for index in range(5)], brain_id)) == 5


def test_a_failed_check_does_not_save_half_a_section(brain_id, monkeypatch):
    from src.lib.postgresql import graph_store
    from src.lib.postgresql.networkx_client import NetworkXGraphClient

    client = NetworkXGraphClient()
    client.add_nodes([Node(uuid="hub", name="Hub", labels=["TOPIC"])], brain_id)
    monkeypatch.setattr(graph_store, "_GRAPH_COUNTS_TTL_SECONDS", 0)
    with pytest.raises(Exception):
        with client.batch_writes(brain_id):
            client.add_nodes([Node(uuid="first", name="First", labels=["TOPIC"])], brain_id)
            with monkeypatch.context() as broken:
                broken.setattr(graph_store, "_GRAPH_STATE_SQL", "SELECT missing FROM {table}")
                client.get_by_uuids(["first"], brain_id)
            client.add_nodes([Node(uuid="second", name="Second", labels=["TOPIC"])], brain_id)
    assert [node.uuid for node in client.get_by_uuids(["hub", "first", "second"], brain_id)] == ["hub"]

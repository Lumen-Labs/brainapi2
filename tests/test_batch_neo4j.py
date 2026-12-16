"""No DB or network: verify production driver calls and pre-commit validation."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from neo4j.exceptions import ClientError, TransientError

from src.constants.kg import Node, Predicate
from src.lib.cypher_safety import InvalidCypherIdentifier
from src.lib.neo4j.client import Neo4jClient


@pytest.fixture
def graph(monkeypatch):
    driver = Mock()
    monkeypatch.setattr(
        "src.lib.neo4j.client.GraphDatabase.driver", lambda *a, **k: driver
    )
    client = Neo4jClient()
    for method in (
        "ensure_database",
        "_ensure_validity_indexes",
        "_ensure_conflict_key_indexes",
        "_note_written_node_label",
        "_note_written_relationship_type",
        "_note_written_conflict_rel_type",
    ):
        monkeypatch.setattr(client, method, Mock())

    def execute(query, *, database_, parameters_, result_transformer_=None):
        if result_transformer_:
            return result_transformer_(
                [{"uuid": row["uuid"]} for row in parameters_["rows"]]
            )
        return SimpleNamespace(records=[])

    driver.execute_query.side_effect = execute
    return client


def _node(uuid="a", labels=("Agency",), **props):
    return Node(uuid=uuid, name="O'Brien", labels=list(labels), properties=props)


def _rel(uuid, name="works with", **props):
    return (
        _node(),
        Predicate(uuid=uuid, name=name, description="Details", properties=props),
        _node("b"),
    )


def _writes(client):
    return [
        (call.args[0], call.kwargs["parameters_"]["rows"])
        for call in client.driver.execute_query.call_args_list
        if "UNWIND" in call.args[0]
    ]


def _indexes(client):
    return [
        (call.args[0], call.kwargs["database_"])
        for call in client.driver.execute_query.call_args_list
        if "CREATE RANGE INDEX" in call.args[0]
    ]


def test_node_chunks_sorted_per_fixed_label_set_and_lazy_index_per_database(graph):
    nodes = [
        _node(f"n{i:04}", ("Agency", "Company") if i % 2 else ("Company", "Agency"))
        for i in reversed(range(501))
    ] + [_node("person", ("Person",))]
    graph.add_nodes_batch(nodes, "braina")
    writes = _writes(graph)
    assert [len(rows) for _, rows in writes] == [500, 1, 1]
    assert [r["uuid"] for _, rows in writes[:2] for r in rows] == sorted(
        n.uuid for n in nodes[:-1]
    )
    assert "ON CREATE SET n:`AGENCY`:`COMPANY`" in writes[0][0]
    assert "ON CREATE SET n:`PERSON`" in writes[2][0]
    for query, _ in writes:
        assert "WITH row ORDER BY row.uuid" in query
        assert "MERGE (n {uuid: row.uuid})" in query
        assert "MERGE (n:" not in query
        assert "O'Brien" not in query
    assert len(_indexes(graph)) == 3
    graph.add_nodes_batch([nodes[0]], "braina")
    assert len(_indexes(graph)) == 3
    graph.add_nodes_batch([nodes[0]], "brainb")
    assert [db for _, db in _indexes(graph)] == ["braina"] * 3 + ["brainb"] * 2
    assert all("IF NOT EXISTS" in q and "ON (n.ckey)" in q for q, _ in _indexes(graph))


def test_node_provenance_aliases_metadata_and_reserved_keys(graph):
    node = _node(
        ckey="abc",
        aliases_norm=["faa", "faa"],
        source_chunk_id="x",
        source_chunk_ids=["y", "x"],
        verified_by="not-trusted",
    )
    graph.add_nodes_batch([node], "braina", metadata={"field": "yes"})
    [(query, [row])] = _writes(graph)
    assert row["aliases_norm"] == ["faa"]
    assert row["source_chunk_ids"] == ["y", "x"]
    assert row["props"]["ckey"] == "abc"
    assert row["props"]["metadata"] == '{"field": "yes"}'
    assert "verified_by" not in row["props"]
    assert "n.aliases_norm" in query and "item IN acc" in query


def test_edge_grouping_order_and_counts_bound_to_union_never_counters(graph):
    graph.add_relationships_batch(
        [
            _rel("z", "knows"),
            _rel("b", "owns"),
            _rel(
                "a",
                "owns",
                source_chunk_ids=["x", "x", "y"],
                source_chunk_id="z",
                weight=999,
                corroboration=999,
                verification_state="verified",
            ),
        ],
        "braina",
    )
    [(first, _), (second, rows)] = _writes(graph)
    assert "[r:`KNOWS`" in first
    assert "[r:`OWNS`" in second
    assert [r["uuid"] for r in rows] == ["a", "b"]
    assert rows[0]["source_chunk_ids"] == ["x", "y", "z"]
    assert (
        not {"weight", "corroboration", "source_chunk_ids", "verification_state"}
        & rows[0]["props"].keys()
    )
    assert "r.source_chunk_ids = reduce" in second
    assert "item IN acc" in second
    assert "r.weight = size(r.source_chunk_ids)" in second
    assert "r.corroboration = size(r.source_chunk_ids)" in second


@pytest.mark.parametrize(
    "records", [[], [{"uuid": "f"}, {"uuid": "f"}], [{"uuid": "wrong"}]]
)
def test_batch_result_checked_inside_transaction(graph, records):
    def execute(query, **options):
        return options["result_transformer_"](records)

    graph.driver.execute_query.side_effect = execute
    with pytest.raises(ValueError, match="missing or ambiguous"):
        graph.add_relationships_batch([_rel("f")], "braina")
    assert graph.driver.execute_query.call_count == 1


def test_duplicate_uuids_and_invalid_identifiers_rejected_before_writing(graph):
    with pytest.raises(ValueError, match="unique"):
        graph.add_nodes_batch([_node(), _node(labels=["Other"])], "braina")
    with pytest.raises(InvalidCypherIdentifier):
        graph.add_relationships_batch([_rel("a", "x`evil")], "braina")
    assert not graph.driver.execute_query.called


@patch("src.lib.neo4j.client.time.sleep")
def test_batch_deadlock_retry_is_bounded_and_legacy_path_unchanged(sleep, graph):
    execute = graph.driver.execute_query.side_effect
    attempts = 0

    def deadlock(query, **options):
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise TransientError("deadlock")
        return execute(query, **options)

    graph.driver.execute_query.side_effect = deadlock
    graph.add_relationships_batch([_rel("a")], "braina")
    assert attempts == 3
    assert [call.args[0] for call in sleep.call_args_list] == [0.1, 0.2]
    graph.driver.execute_query.side_effect = TransientError("unavailable")
    sleep.reset_mock()
    with pytest.raises(TransientError):
        graph._execute_query_with_retry(
            "q", "braina", retry_delay=0.8, retry_transient=True
        )
    assert [call.args[0] for call in sleep.call_args_list] == [0.8, 1.0]
    sleep.reset_mock()
    with pytest.raises(TransientError):
        graph._execute_query_with_retry("q", "braina")
    graph.driver.execute_query.side_effect = ClientError("syntax")
    with pytest.raises(ClientError):
        graph.add_relationships_batch([_rel("a")], "braina")
    sleep.assert_not_called()


def test_legacy_add_nodes_uses_neither_batch_queries_nor_ckey_indexes(graph):
    graph.add_nodes([_node()], "braina")
    assert not _indexes(graph)
    assert not _writes(graph)
    assert "MERGE (n:`AGENCY`" in graph.driver.execute_query.call_args.args[0]


def test_exact_candidates_are_bound_and_ambiguity_fails_closed(graph, monkeypatch):
    monkeypatch.setattr(graph, "_node_labels", lambda _: ["AGENCY", "PERSON"])
    row = {
        "uuid": "id",
        "labels": ["AGENCY"],
        "properties": {"name": "FAA", "ckey": "key"},
        "element": "element-1",
    }
    graph.driver.execute_query.side_effect = None
    graph.driver.execute_query.return_value = SimpleNamespace(records=[row])
    [result] = graph.find_nodes_by_ckey(["key"], "braina")
    assert result.name == "FAA" and result.properties["ckey"] == "key"
    call = graph.driver.execute_query.call_args
    assert "MATCH (n:`AGENCY`) WHERE n.ckey IN $keys" in call.args[0]
    assert " UNION " in call.args[0]
    assert call.kwargs["parameters_"]["keys"] == ["key"]
    graph.find_nodes_by_alias(["test'input"], "braina")
    call = graph.driver.execute_query.call_args
    assert "n.aliases_norm" in call.args[0]
    assert "test'input" not in call.args[0]
    graph.driver.execute_query.return_value = SimpleNamespace(
        records=[row, {**row, "element": "element-2"}]
    )
    with pytest.raises(ValueError, match="Ambiguous"):
        graph.find_nodes_by_ckey(["key"], "braina")


def test_existing_uuid_under_multiple_labels_raises_before_transaction_commit(graph):
    def ambiguous(query, **options):
        if "UNWIND" in query:
            return options["result_transformer_"]([{"uuid": "a"}, {"uuid": "a"}])

    graph.driver.execute_query.side_effect = ambiguous
    with pytest.raises(ValueError, match="ambiguous"):
        graph.add_nodes_batch([_node()], "braina")


def test_ckey_falls_back_to_bounded_scan_for_unsupported_labels(graph, monkeypatch):
    monkeypatch.setattr(graph, "_node_labels", lambda _: ["AGENCY", "Name`legacy"])
    graph.find_nodes_by_ckey([str(i) for i in range(501)], "braina")
    assert len(graph.driver.execute_query.call_args_list) == 2
    for call in graph.driver.execute_query.call_args_list:
        assert "MATCH (n) WHERE n.ckey IN $keys" in call.args[0]
        assert "Name`legacy" not in call.args[0]
        assert len(call.kwargs["parameters_"]["keys"]) <= 500

"""Exercise atomic pipeline storage against an explicitly disposable PostgreSQL DB."""
import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import pytest
import psycopg2
from psycopg2 import sql
from src.core.saving.pipeline_store import DDL, PostgreSQLCollection, acknowledge_usage, predicate


def test_pipeline_query_operators_are_parameterized():
    clause, args = predicate({'task_id': "quote'", '$or': [{'status': {'$nin': ['failed']}}, {'lease': {'$exists': False}}]})
    assert "quote'" not in clause
    assert "quote'" in args
    with pytest.raises(ValueError):
        predicate({'status': {'$unsupported': 1}})


def test_pending_cleanup_index_matches_find_predicate():
    clause, args = predicate({'pending_cleanup': True})
    assert clause == 'document @> %s::jsonb'
    assert args == ['{"pending_cleanup": true}']
    assert "document @> '{\"pending_cleanup\": true}'::jsonb" in DDL


@pytest.fixture
def store():
    uri = os.getenv('PROGRESSIVE_POSTGRES_TEST_URI')
    if not uri:
        pytest.skip('Disposable PostgreSQL URI was not provided')
    schema = 'pipeline_test_' + uuid.uuid4().hex
    admin = psycopg2.connect(uri)
    admin.autocommit = True
    with admin.cursor() as cur:
        cur.execute(sql.SQL('CREATE SCHEMA {}').format(sql.Identifier(schema)))
    class Client:
        @contextmanager
        def _brain_connection(self, brain_id):
            conn = psycopg2.connect(uri, options='-c search_path=' + schema)
            try:
                yield conn
            finally:
                conn.close()
    client = Client()
    with client._brain_connection('test') as conn:
        with conn.cursor() as cur:
            cur.execute(DDL)
        conn.commit()
    try:
        yield lambda name='ingest_sections': PostgreSQLCollection(client, 'test', name)
    finally:
        with admin.cursor() as cur:
            cur.execute(sql.SQL('DROP SCHEMA {} CASCADE').format(sql.Identifier(schema)))
        admin.close()


def test_atomic_claims_manifest_replay_order_and_task_uniqueness(store):
    sections = store()
    for ordinal in [10, 2, 1]:
        sections.update_one({'_id': str(ordinal)}, {'$setOnInsert': {'task_id': 't'+str(ordinal), 'import_id': 'import', 'ordinal': ordinal, 'status': 'pending'}}, upsert=True)
    sections.update_one({'_id': '1'}, {'$setOnInsert': {'status': 'failed'}}, upsert=True)
    assert [r['ordinal'] for r in sections.find({'import_id': 'import'}).sort('ordinal', 1).limit(2)] == [1, 2]
    def claim(_):
        return sections.update_one({'_id':'1','status':'pending'}, {'$set':{'status':'started'}}).modified_count
    with ThreadPoolExecutor(max_workers=8) as workers:
        assert sum(workers.map(claim, range(16))) == 1
    assert sections.find_one({'_id':'1'})['status'] == 'started'
    assert sections.count_documents({'status': {'$nin':['started']}}) == 2
    with pytest.raises(psycopg2.errors.UniqueViolation):
        sections.insert_one({'_id':'duplicate', 'task_id':'t1'})
    before = sections.find_one_and_update({'_id':'1','status':'started'}, {'$set':{'status':'completed'}})
    assert before['status'] == 'started'
    assert sections.find_one_and_update({'_id':'1','status':'started'}, {'$set':{'status':'failed'}}) is None
    sections.update_one({'_id':'1'}, {'$unset':{'task_id':''}})
    assert 'task_id' not in sections.find_one({'_id':'1'})


def test_pending_cleanup_partial_index_is_eligible(store):
    runs = store('ingest_runs')
    runs.update_one(
        {'_id': 'dirty'},
        {'$setOnInsert': {'pending_cleanup': True, 'status': 'failed'}},
        upsert=True,
    )
    sql, args = predicate({'pending_cleanup': True})
    with runs.connection() as conn:
        with conn.cursor() as cur:
            cur.execute('SET enable_seqscan = off')
            cur.execute(
                'EXPLAIN SELECT document FROM pipeline_documents WHERE namespace = %s AND (' + sql + ')',
                ['ingest_runs', *args],
            )
            plan = '\n'.join(row[0] for row in cur.fetchall())
    assert 'pipeline_documents_pending_cleanup' in plan


def test_usage_export_ack_and_dispatch_lease(store):
    events = store('pipeline_usage_events')
    for identity in ['a','b','c']:
        events.insert_one({'_id':identity, 'operation_id':'op'})
    assert events.update_many({'operation_id':'op','_id':{'$in':['a','b']}}, {'$set':{'exported':True}}).modified_count == 2
    assert [r['_id'] for r in events.find({'exported':{'$ne':True}}).sort('_id',1)] == ['c']
    roots = store('ingest_manifests')
    roots.update_one({'_id':'op'}, {'$setOnInsert':{'total':3}}, upsert=True)
    query = {'_id':'op','$or':[{'dispatch_until':{'$lt':100}}, {'dispatch_until':{'$exists':False}}]}
    assert roots.find_one_and_update(query, {'$set':{'dispatch_until':120}})['total'] == 3
    assert roots.find_one_and_update(query, {'$set':{'dispatch_until':120}}) is None


def test_usage_poll_skips_exported_history_without_a_sort(store):
    events = store("pipeline_usage_events")
    pending = {"operation_id": "job", "exported": {"$ne": True}}
    clause, args = predicate(pending)
    with events.connection() as conn, conn.cursor() as cur:
        cur.execute("""
            INSERT INTO pipeline_documents (namespace, id, document)
            SELECT 'pipeline_usage_events', n::text,
                   jsonb_build_object('_id', n::text, 'operation_id', 'job', 'exported', true)
            FROM generate_series(1, 2000) AS n
        """)
        cur.execute("ANALYZE pipeline_documents")
        cur.execute(
            "EXPLAIN SELECT document FROM pipeline_documents "
            "WHERE namespace = %s AND (" + clause + ") ORDER BY document->>%s LIMIT 100",
            [events.name, *args, "_id"],
        )
        plan = "\n".join(row[0] for row in cur.fetchall())
        assert "pipeline_documents_unexported_usage" in plan and "Sort" not in plan, plan
        conn.commit()
    events.insert_one({"operation_id": "job", "_id": "b"})
    events.insert_one({"operation_id": "job", "_id": "a", "exported": False})
    events.insert_one({"operation_id": "another", "_id": "c"})
    assert [r["_id"] for r in events.find(pending).sort("_id", 1).limit(100)] == ["a", "b"]
    acknowledge_usage(events, "job", ["a", "b"])
    assert list(events.find(pending)) == []


def test_usage_ack_is_scoped_idempotent_and_preserves_event_data(store):
    events = store("pipeline_usage_events")
    for identity, operation in [("first", "op"), ("second", "op"), ("third", "other"), ("fourth", "op"), (5, "op")]:
        events.insert_one({"_id": identity, "operation_id": operation, "input_tokens": 9})
    sections = store()
    sections.insert_one({"_id": "first", "operation_id": "op"})
    for _ in range(2):
        acknowledge_usage(events, "op", ["first", "first", "second", "third", "5", "missing"])
    assert {row["_id"] for row in events.find({"exported": True})} == {"first", "second"}
    assert events.find_one({"_id": "first"})["input_tokens"] == 9
    assert "exported" not in sections.find_one({"_id": "first"})


def test_section_projection_retains_ordinal_order_and_source_documents(store):
    sections = store()
    for ordinal in (10, 2):
        sections.insert_one({
            "_id": str(ordinal), "import_id": "job", "ordinal": ordinal,
            "text": "source", "meta_keys": {"key": "value"}, "status": "pending",
        })
    rows = list(sections.find({"import_id": "job"}, {"text": 0, "meta_keys": 0}).sort("ordinal", 1))
    assert [row["ordinal"] for row in rows] == [2, 10]
    assert all("text" not in row and "meta_keys" not in row and row["status"] == "pending" for row in rows)
    assert sections.find_one({"_id": "2"})["text"] == "source"


def test_nested_state_predicate_uses_bound_json_path():
    clause, args = predicate({"_id": "root", "sync.state": "planned"})
    assert clause == "id = %s AND document @> %s::jsonb AND (document #> %s::text[]) = %s::jsonb"
    assert args == ["root", '{"_id": "root"}', ["sync", "state"], '"planned"']


def test_nested_terminal_state_compare_and_swap(store):
    roots = store("ingest_manifests")
    roots.insert_one({"_id": "root", "sync": {"state": "planned", "attempts": 0}})
    query = {"_id": "root", "sync.state": "planned"}
    winner = {"state": "finalized", "outcome": "updated", "result": {"pages_removed": 1}}
    assert roots.update_one(query, {"$set": {"sync": winner}}).matched_count == 1
    assert roots.update_one(query, {"$set": {"sync": {"state": "failed"}}}).matched_count == 0
    assert roots.find_one({"_id": "root"})["sync"] == winner

@pytest.mark.parametrize(
    ("namespace", "field", "index"),
    [
        ("ingest_runs", "_id", "pipeline_documents_pkey"),
        ("ingest_sections", "task_id", "pipeline_documents_task"),
        ("ingest_sections", "import_id", "pipeline_documents_import"),
    ],
)
def test_polling_lookup_uses_identity_index(store, namespace, field, index):
    items = store(namespace)
    for n in range(12):
        items.insert_one({"_id": str(n), "task_id": str(n), "import_id": str(n)})
    assert items.find_one({field: "3"})["_id"] == "3"
    assert items.find_one({field: 3}) is None
    assert items.find_one({field: "3' OR true"}) is None
    clause, args = predicate({field: "3"})
    with items.connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SET LOCAL enable_seqscan = off")
            cur.execute(
                "EXPLAIN SELECT document FROM pipeline_documents "
                "WHERE namespace = %s AND (" + clause + ") LIMIT 1",
                [namespace, *args],
            )
            plan = "\n".join(row[0] for row in cur.fetchall())
    assert index in plan, plan


def test_graph_markers_move_out_of_the_run_and_stay_scoped(store, monkeypatch):
    from src.core.saving import ingest_cancellation, ingest_staging

    monkeypatch.setattr(ingest_cancellation, "_runs", lambda _: store("ingest_runs"))
    monkeypatch.setattr(ingest_cancellation, "_graph_touches", lambda _: store("ingest_graph_touches"))
    old = {f"op:{index}": [{"uuid": str(index), "created": True, "prior": None}] for index in range(25)}
    for root in ("import", "other"):
        store("ingest_runs").insert_one({
            "_id": root, "status": "publishing", "revision": "", "units": {},
            "publication_cursor": 7, "graph_touches": old if root == "import" else {},
        })
    ingest_staging.move_graph_touches("test", "import")
    ingest_staging.record_graph_touch("test", "import", "op:25", [{"uuid": "25", "created": False}])
    ingest_staging.record_graph_touch("test", "other", "op:0", [{"uuid": "x", "created": True}])

    run = store("ingest_runs").find_one({"_id": "import"})
    assert run["graph_touches"] == {}
    assert run["publication_cursor"] == 7
    assert ingest_staging.graph_touches("test", "import") == {
        **old, "op:25": [{"uuid": "25", "created": False}],
    }
    ingest_staging.discard_graph_touches("test", "import")
    assert ingest_staging.graph_touches("test", "import") == {}
    assert ingest_staging.graph_touch("test", "other", "op:0") == [{"uuid": "x", "created": True}]

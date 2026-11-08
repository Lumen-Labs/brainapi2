"""Reproduce the local Atlas/PostgreSQL contention profile on a disposable DB."""

import math
import os
import runpy
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

from fastapi import FastAPI
from fastapi.testclient import TestClient
import psycopg2
from psycopg2 import sql
checkout = Path(os.environ.get("BRAINAPI_PROFILE_CHECKOUT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(checkout))
runpy.run_path(str(checkout / "tests/conftest.py"))

from src.services.api.routes import explore
from src.services.explore.store import AtlasStore

if os.getenv("ATLAS_PROFILE_DISPOSABLE") != "1" or os.getenv("PGHOST") != "127.0.0.1":
    raise SystemExit("Set ATLAS_PROFILE_DISPOSABLE=1 and PGHOST=127.0.0.1 for a disposable PostgreSQL instance")
rows = int(sys.argv[1])
if rows not in (2_000, 50_000):
    raise SystemExit("Choose the 2000 or 50000 row fixture")
db = "runtime_profile_" + uuid4().hex
admin = psycopg2.connect(dbname="postgres")
admin.autocommit = True
with admin.cursor() as cur:
    cur.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(db)))

@contextmanager
def connection(_brain):
    conn = psycopg2.connect(dbname=db)
    try:
        yield conn
    finally:
        conn.close()

store = AtlasStore()
store.graph = SimpleNamespace(_connection=connection)
try:
    with connection(db) as conn, conn, conn.cursor() as cur:
        cur.execute("CREATE TABLE kg_nodes(uuid TEXT PRIMARY KEY,data JSONB NOT NULL)")
        cur.execute("CREATE TABLE kg_relationships(uuid TEXT PRIMARY KEY,source_uuid TEXT,target_uuid TEXT,rel_type TEXT,data JSONB)")
        cur.execute("INSERT INTO kg_nodes SELECT i::text,jsonb_build_object('name','entity '||i,'labels',ARRAY['THING']) FROM generate_series(1,800) i")
        cur.execute("CREATE TABLE staged_payloads(id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY, payload jsonb)")
    task = Mock()
    with patch.dict(sys.modules, {"src.workers.tasks.explore": SimpleNamespace(build_atlas=task)}):
        store.overview(db)
    store.build(db, task.apply_async.call_args.kwargs["args"][1])

    ready = threading.Barrier(6, timeout=15)
    active = threading.Event()
    writing = 2
    write_lock = threading.Lock()
    active.set()
    def write():
        global writing
        batch = min(500, rows // 20)
        total = 0
        try:
            with connection(db) as conn, conn.cursor() as cur:
                ready.wait()
                start = time.monotonic()
                while total < rows // 2:
                    cur.execute("INSERT INTO staged_payloads(payload) SELECT jsonb_build_object('payload',repeat(md5(random()::text),128)) FROM generate_series(1,%s)", (batch,))
                    # Match the ROW EXCLUSIVE relation lock of graph publication.
                    cur.execute("LOCK TABLE kg_relationships IN ROW EXCLUSIVE MODE")
                    time.sleep(.035)
                    conn.commit()
                    total += batch
                return time.monotonic() - start
        finally:
            with write_lock:
                writing -= 1
                if not writing:
                    active.clear()

    def read(read_overview):
        ready.wait()
        durations = []
        while active.is_set():
            start = time.monotonic()
            assert read_overview()["status"] == "ready"
            durations.append((time.monotonic() - start) * 1000)
        return durations

    with ExitStack() as contexts:
        if os.getenv("ATLAS_PROFILE_HTTP") == "1":
            api = FastAPI()
            api.include_router(explore.explore_router)
            api.dependency_overrides[explore.get_brain_id] = lambda: db
            contexts.enter_context(patch.object(explore.config, "graph_db", "postgresql"))
            contexts.enter_context(patch.object(explore, "atlas_store", return_value=store))
            client = contexts.enter_context(TestClient(api))

            def read_overview():
                response = client.get("/explore/v1/overview")
                response.raise_for_status()
                return response.json()
        else:
            def read_overview():
                return store.read(db)

        executor = contexts.enter_context(ThreadPoolExecutor(max_workers=6))
        workers = [executor.submit(write) for _ in range(2)]
        readers = [executor.submit(read, read_overview) for _ in range(4)]
        duration = max(f.result() for f in workers)
        samples = sorted(t for f in readers for t in f.result())
    print(f"rows={rows} samples={len(samples)} rows_per_s={rows/duration:.0f} p95_ms={samples[math.ceil(len(samples)*.95)-1]:.2f} p99_ms={samples[math.ceil(len(samples)*.99)-1]:.2f}")
finally:
    with admin.cursor() as cur:
        cur.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(db)))
    admin.close()

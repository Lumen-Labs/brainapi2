import importlib
import os
import sys
import types
import unittest
from unittest.mock import patch

ENV_DEFAULTS = {
    "BRAINPAT_TOKEN": "test-token",
    "MODELS_MODE": "local",
    "EMBEDDINGS_LOCAL_MODEL": "local-model",
    "EMBEDDINGS_SMALL_MODEL": "small-model",
    "EMBEDDING_NODES_DIMENSION": "3",
    "EMBEDDING_TRIPLETS_DIMENSION": "3",
    "EMBEDDING_OBSERVATIONS_DIMENSION": "3",
    "EMBEDDING_DATA_DIMENSION": "3",
    "EMBEDDING_RELATIONSHIPS_DIMENSION": "3",
    "REDIS_HOST": "localhost",
    "REDIS_PORT": "6379",
    "NEO4J_HOST": "localhost",
    "NEO4J_PORT": "7687",
    "NEO4J_USERNAME": "neo4j",
    "NEO4J_PASSWORD": "password",
    "MILVUS_HOST": "localhost",
    "MILVUS_PORT": "19530",
    "MONGO_CONNECTION_STRING": "mongodb://localhost:27017",
    "CELERY_WORKER_CONCURRENCY": "1",
    "OLLAMA_HOST": "localhost",
    "OLLAMA_PORT": "11434",
    "OLLAMA_LLM_SMALL_MODEL": "small",
    "OLLAMA_LLM_LARGE_MODEL": "large",
    "PIPELINE_MODE": "accurate",
}
for key, value in ENV_DEFAULTS.items():
    os.environ.setdefault(key, value)

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from src.lib.telemetry import response_owned
from src.services.api.errors import install_error_handlers


class _Scope:
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def set_tag(self, key, value):
        self.tags[key] = value

    def capture_exception(self, error):
        self.captured.append((error, dict(self.tags)))


def install_fake_sdk(captured):
    sdk = types.ModuleType("sentry_sdk")

    def new_scope():
        scope = _Scope()
        scope.tags = {}
        scope.captured = captured
        return scope

    sdk.is_initialized = lambda: True
    sdk.new_scope = new_scope
    sdk.capture_exception = lambda error: captured.append((error, {}))
    sys.modules["sentry_sdk"] = sdk
    return sdk


class ApiErrorTelemetryTests(unittest.TestCase):
    def setUp(self):
        self.captured = []
        self.sdk = install_fake_sdk(self.captured)
        response_owned.set(False)
        self.app = FastAPI()
        install_error_handlers(self.app)

        @self.app.get("/limited")
        def limited():
            raise HTTPException(status_code=429, detail={"code": "RATE_LIMITED"})

        @self.app.get("/unknown")
        def unknown():
            raise HTTPException(status_code=429, detail={"code": "slow_down"})

        @self.app.get("/unavailable")
        def unavailable():
            raise HTTPException(status_code=503, detail="down")

        @self.app.get("/boom")
        def boom():
            raise RuntimeError("private-token")

        self.client = TestClient(self.app, raise_server_exceptions=False)

    def tearDown(self):
        sys.modules.pop("sentry_sdk", None)
        response_owned.set(False)

    def test_known_429_is_not_reported(self):
        response = self.client.get("/limited")
        self.assertEqual(response.status_code, 429)
        self.assertEqual(self.captured, [])

    def test_unknown_429_and_503_are_reported_once(self):
        self.assertEqual(self.client.get("/unknown").status_code, 429)
        self.assertEqual(self.client.get("/unavailable").status_code, 503)
        self.assertEqual(len(self.captured), 2)
        self.assertEqual(self.captured[0][1]["status"], "429")
        self.assertEqual(self.captured[0][1]["code"], "slow_down")
        self.assertEqual(self.captured[1][1]["status"], "503")

    def test_unhandled_runtime_error_is_reported_once(self):
        response = self.client.get("/boom")
        self.assertEqual(response.status_code, 500)
        self.assertEqual(len(self.captured), 1)
        self.assertIsInstance(self.captured[0][0], RuntimeError)

    def test_import_without_sdk_does_not_raise(self):
        sys.modules.pop("sentry_sdk", None)
        importlib.import_module("src.services.api.errors")
        app = FastAPI()
        install_error_handlers(app)

        @app.get("/boom")
        def boom():
            raise RuntimeError("still up")

        sys.modules["sentry_sdk"] = None
        try:
            response = TestClient(app, raise_server_exceptions=False).get("/boom")
        finally:
            sys.modules.pop("sentry_sdk", None)
        self.assertEqual(response.status_code, 500)


class SwallowedWorkerTests(unittest.TestCase):
    def test_topic_index_failure_is_captured_and_finalize_returns(self):
        from src.workers.tasks import ingestion as ingestion_mod

        captured = []
        store = {}

        def fake_set(key, value, brain_id="default", expires_in=None):
            store[(key, brain_id)] = value
            return True

        with patch.object(ingestion_mod, "cache_adapter") as cache, \
             patch.object(ingestion_mod, "capture_swallowed", side_effect=lambda error: captured.append(error)), \
             patch.object(ingestion_mod.graph_adapter, "rebuild_topic_index", side_effect=RuntimeError("index down")):
            cache.get.return_value = None
            cache.set.side_effect = fake_set
            result = ingestion_mod.finalize_ingestion_task.run.__func__(
                type("Bound", (), {"request": None})(),
                "parent",
                "brain",
                "completed",
            )
        self.assertEqual(result, "parent")
        self.assertEqual(len(captured), 1)
        self.assertIsInstance(captured[0], RuntimeError)

    def test_hub_bridge_failure_is_captured_and_does_not_raise(self):
        from src.workers.tasks import ingestion as ingestion_mod

        captured = []

        class Adapter:
            def rebuild_hub_bridge_index(self, brain_id):
                raise RuntimeError("bridge down")

            def refresh_hub_bridges_for_entities(self, *_args, **_kwargs):
                raise AssertionError("unused")

        with patch.object(ingestion_mod, "capture_swallowed", side_effect=lambda error: captured.append(error)):
            ingestion_mod.refresh_relationship_indexes(Adapter(), [], "brain", None)
        self.assertEqual(len(captured), 1)
        self.assertEqual(str(captured[0]), "bridge down")

    def test_reraise_path_does_not_call_the_helper(self):
        import inspect
        from src.workers.tasks import ingestion as ingestion_mod

        source = inspect.getsource(ingestion_mod.process_architect_relationships)
        reraise = source.split("except Ignore:", 1)[1]
        self.assertIn("raise", reraise)
        self.assertNotIn("capture_swallowed", reraise)

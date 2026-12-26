import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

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
    "POSTGRES_HOST": "localhost",
    "POSTGRES_PORT": "5432",
    "POSTGRES_USERNAME": "postgres",
    "POSTGRES_PASSWORD": "test-password",
}
for key, value in ENV_DEFAULTS.items():
    os.environ.setdefault(key, value)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.constants.data import Brain, Observation, TextChunk
from src.constants.kg import Node, Predicate
from src.core.auth.scopes import (
    CONFLICTS_LLM_SCOPE,
    DEFAULT_SCOPE,
    VERIFICATION_SCOPE,
    effective_pat_scopes,
    env_system_pat_scopes,
    extra_pat_scopes,
    grantable_oauth_scopes,
    has_conflicts_llm_scope,
    has_verification_scope,
)
from src.core.verification.facts import (
    REJECTED,
    UNVERIFIED,
    VERIFIED,
    chunk_ids_with_only_rejected_support,
    extract_verification,
    filter_items_with_rejected_support,
    filter_raw_operation_result,
    serialize_history_entry,
    without_reserved_verification_keys,
)
from src.lib.postgresql.networkx_client import NetworkXGraphClient
from src.core.verification.service import apply_verification_action
from src.lib.neo4j.client import Neo4jClient
from src.services.mcp.errors import McpToolError
from src.services.mcp.main import (
    _mutate_fact_sync,
    _reopen_conflict_sync,
    _resolve_conflict_sync,
    _search_memory_sync,
    auth_principal_var,
    auth_scopes_var,
    auth_token_var,
)


class ScopeModelTests(unittest.TestCase):
    def test_existing_brain_pat_does_not_include_verification(self):
        brain = Brain(name_key="demo")
        self.assertEqual(brain.pat_scopes, [])
        scopes = effective_pat_scopes(brain)
        self.assertEqual(scopes, [DEFAULT_SCOPE])
        self.assertFalse(has_verification_scope(scopes))

    def test_opt_in_pat_scopes_grant_verification(self):
        brain = Brain(name_key="demo", pat_scopes=[VERIFICATION_SCOPE])
        scopes = effective_pat_scopes(brain)
        self.assertIn(DEFAULT_SCOPE, scopes)
        self.assertTrue(has_verification_scope(scopes))

    def test_oauth_cannot_escalate_plain_pat_to_verification(self):
        granted = grantable_oauth_scopes(
            [DEFAULT_SCOPE, VERIFICATION_SCOPE],
            [],
            valid_scopes=[DEFAULT_SCOPE, VERIFICATION_SCOPE],
        )
        self.assertEqual(granted, [DEFAULT_SCOPE])
        self.assertFalse(has_verification_scope(granted))

    def test_oauth_grants_verification_when_pat_holds_it(self):
        granted = grantable_oauth_scopes(
            [DEFAULT_SCOPE, VERIFICATION_SCOPE],
            [VERIFICATION_SCOPE],
            valid_scopes=[DEFAULT_SCOPE, VERIFICATION_SCOPE],
        )
        self.assertTrue(has_verification_scope(granted))

    def test_extra_pat_scopes_keep_verification_only(self):
        self.assertEqual(extra_pat_scopes(["brainapi", "verification"]), [VERIFICATION_SCOPE])
        self.assertEqual(extra_pat_scopes([]), [])
        with self.assertRaises(ValueError):
            extra_pat_scopes(["admin"])

    def test_extra_pat_scopes_accept_conflicts_llm(self):
        self.assertEqual(
            extra_pat_scopes(["brainapi", CONFLICTS_LLM_SCOPE]),
            [CONFLICTS_LLM_SCOPE],
        )
        brain = Brain(name_key="demo", pat_scopes=[CONFLICTS_LLM_SCOPE])
        scopes = effective_pat_scopes(brain)
        self.assertIn(DEFAULT_SCOPE, scopes)
        self.assertTrue(has_conflicts_llm_scope(scopes))
        self.assertFalse(has_verification_scope(scopes))

    def test_env_system_pat_scopes_include_verification_when_set(self):
        with patch.dict(os.environ, {"BRAINPAT_SCOPES": "brainapi verification"}):
            self.assertEqual(
                env_system_pat_scopes(),
                [DEFAULT_SCOPE, VERIFICATION_SCOPE],
            )
        with patch.dict(os.environ, {"BRAINPAT_SCOPES": ""}):
            self.assertEqual(env_system_pat_scopes(), [DEFAULT_SCOPE])


class RawSearchMemoryFilterTests(unittest.TestCase):
    def test_drops_rejected_graph_rows_by_default(self):
        result = {
            "records": [
                {
                    "r": {
                        "uuid": "rel-bad",
                        "verification_state": REJECTED,
                    }
                },
                {
                    "r": {
                        "uuid": "rel-ok",
                        "verification_state": UNVERIFIED,
                    }
                },
            ],
            "keys": ["r"],
            "truncated": False,
        }
        filtered = filter_raw_operation_result(result, include_rejected=False)
        self.assertEqual(len(filtered["records"]), 1)
        self.assertEqual(filtered["records"][0]["r"]["uuid"], "rel-ok")

    def test_include_rejected_keeps_rows(self):
        result = {
            "records": [
                {"r": {"uuid": "rel-bad", "verification_state": REJECTED}},
            ]
        }
        filtered = filter_raw_operation_result(result, include_rejected=True)
        self.assertEqual(len(filtered["records"]), 1)


class ObservationSupportFilterTests(unittest.TestCase):
    def test_hides_chunks_whose_only_support_is_rejected(self):
        rejected_rel = Predicate(
            uuid="r-bad",
            name="KNOWS",
            description="knows",
            properties={
                "verification_state": REJECTED,
                "source_chunk_ids": ["chunk-1"],
            },
        )
        live_rel = Predicate(
            uuid="r-ok",
            name="KNOWS",
            description="knows",
            properties={
                "verification_state": VERIFIED,
                "source_chunk_ids": ["chunk-2"],
            },
        )
        triples = [
            (
                Node(uuid="a", name="A", labels=["PERSON"]),
                rejected_rel,
                Node(uuid="b", name="B", labels=["PERSON"]),
            ),
            (
                Node(uuid="a", name="A", labels=["PERSON"]),
                live_rel,
                Node(uuid="c", name="C", labels=["PERSON"]),
            ),
        ]
        rejected_ids = chunk_ids_with_only_rejected_support([], triples)
        self.assertEqual(rejected_ids, {"chunk-1"})
        chunks = [
            TextChunk(id="chunk-1", text="rejected support"),
            TextChunk(id="chunk-2", text="live support"),
            TextChunk(id="chunk-3", text="no graph support"),
        ]
        observations = [
            Observation(text="from rejected", resource_id="chunk-1"),
            Observation(text="from live", resource_id="chunk-2"),
        ]
        kept_chunks = filter_items_with_rejected_support(chunks, rejected_ids)
        kept_obs = filter_items_with_rejected_support(observations, rejected_ids)
        self.assertEqual([item.id for item in kept_chunks], ["chunk-2", "chunk-3"])
        self.assertEqual([item.resource_id for item in kept_obs], ["chunk-2"])

    def test_person_endpoint_citation_does_not_inherit_relationship_rejection(self):
        person = Node(
            uuid="p1",
            name="Alice",
            labels=["PERSON"],
            properties={"source_chunk_ids": ["chunk-a"]},
        )
        rejected_rel = Predicate(
            uuid="r-bad",
            name="KNOWS",
            description="knows",
            properties={
                "verification_state": REJECTED,
                "source_chunk_ids": ["chunk-b"],
            },
        )
        triples = [
            (
                person,
                rejected_rel,
                Node(uuid="p2", name="Bob", labels=["PERSON"]),
            )
        ]
        rejected_ids = chunk_ids_with_only_rejected_support([person], triples)
        self.assertEqual(rejected_ids, {"chunk-b"})

    def test_person_node_does_not_count_as_non_rejected_support(self):
        person = Node(
            uuid="p1",
            name="Alice",
            labels=["PERSON"],
            properties={
                "verification_state": UNVERIFIED,
                "source_chunk_ids": ["chunk-1"],
            },
        )
        rejected_rel = Predicate(
            uuid="r-bad",
            name="KNOWS",
            description="knows",
            properties={
                "verification_state": REJECTED,
                "source_chunk_ids": ["chunk-1"],
            },
        )
        triples = [
            (
                person,
                rejected_rel,
                Node(uuid="p2", name="Bob", labels=["PERSON"]),
            )
        ]
        rejected_ids = chunk_ids_with_only_rejected_support([person], triples)
        self.assertEqual(rejected_ids, {"chunk-1"})

    def test_unverified_event_keeps_chunk_despite_rejected_relationship(self):
        event = Node(
            uuid="e1",
            name="Signed",
            labels=["EVENT"],
            properties={
                "verification_state": UNVERIFIED,
                "source_chunk_ids": ["chunk-1"],
            },
        )
        rejected_rel = Predicate(
            uuid="r-bad",
            name="MENTIONS",
            description="mentions",
            properties={
                "verification_state": REJECTED,
                "source_chunk_ids": ["chunk-1"],
            },
        )
        triples = [
            (
                event,
                rejected_rel,
                Node(uuid="p1", name="Alice", labels=["PERSON"]),
            )
        ]
        rejected_ids = chunk_ids_with_only_rejected_support([event], triples)
        self.assertEqual(rejected_ids, set())

    def test_nested_source_chunk_ids_are_counted(self):
        rejected_rel = Predicate(
            uuid="r-nested",
            name="KNOWS",
            description="knows",
            properties={
                "properties": {
                    "verification_state": REJECTED,
                    "source_chunk_ids": ["chunk-nested"],
                }
            },
        )
        triples = [
            (
                Node(uuid="a", name="A", labels=["PERSON"]),
                rejected_rel,
                Node(uuid="b", name="B", labels=["PERSON"]),
            )
        ]
        rejected_ids = chunk_ids_with_only_rejected_support([], triples)
        self.assertEqual(rejected_ids, {"chunk-nested"})

    def test_outer_and_nested_source_chunk_ids_are_both_counted(self):
        rejected_rel = Predicate(
            uuid="r-both",
            name="KNOWS",
            description="knows",
            properties={
                "verification_state": REJECTED,
                "source_chunk_ids": ["chunk-outer"],
                "properties": {
                    "source_chunk_ids": ["chunk-inner"],
                },
            },
        )
        triples = [
            (
                Node(uuid="a", name="A", labels=["PERSON"]),
                rejected_rel,
                Node(uuid="b", name="B", labels=["PERSON"]),
            )
        ]
        rejected_ids = chunk_ids_with_only_rejected_support([], triples)
        self.assertEqual(rejected_ids, {"chunk-outer", "chunk-inner"})

    def test_outer_verification_state_wins_over_nested(self):
        record = extract_verification(
            {
                "verification_state": REJECTED,
                "properties": {"verification_state": VERIFIED},
            }
        )
        self.assertEqual(record.state, REJECTED)

    def test_nested_verification_fills_when_outer_missing(self):
        record = extract_verification(
            {
                "properties": {"verification_state": REJECTED},
            }
        )
        self.assertEqual(record.state, REJECTED)

    def test_without_reserved_keys_strips_nested_properties(self):
        cleaned = without_reserved_verification_keys(
            {
                "verification_state": VERIFIED,
                "name": "Alice",
                "properties": {
                    "verification_state": VERIFIED,
                    "source_chunk_ids": ["chunk-1"],
                },
            }
        )
        self.assertEqual(cleaned.get("name"), "Alice")
        self.assertNotIn("verification_state", cleaned)
        self.assertEqual(cleaned["properties"]["source_chunk_ids"], ["chunk-1"])
        self.assertNotIn("verification_state", cleaned["properties"])


class McpVerificationPermissionTests(unittest.TestCase):
    def test_mcp_mutate_denied_without_verification_scope(self):
        token = auth_token_var.set("test-token")
        scopes = auth_scopes_var.set((DEFAULT_SCOPE,))
        principal = auth_principal_var.set("brainpat:demo")
        try:
            with self.assertRaises(McpToolError) as ctx:
                _mutate_fact_sync(
                    "verify",
                    "rel-1",
                    "demo",
                    "doc",
                    "note",
                )
        finally:
            auth_token_var.reset(token)
            auth_scopes_var.reset(scopes)
            auth_principal_var.reset(principal)
        self.assertIn("VERIFICATION_PERMISSION_DENIED", str(ctx.exception))

    def test_mcp_verified_side_denied_without_verification_scope(self):
        from unittest.mock import patch

        token = auth_token_var.set("test-token")
        scopes = auth_scopes_var.set((DEFAULT_SCOPE,))
        principal = auth_principal_var.set("brainpat:demo")
        try:
            with patch("src.services.mcp.main.guard_brainpat", return_value=True):
                with self.assertRaises(McpToolError) as ctx:
                    _resolve_conflict_sync(
                        "demo",
                        "c-1",
                        "rel-1",
                        "note",
                        "verified_side",
                    )
        finally:
            auth_token_var.reset(token)
            auth_scopes_var.reset(scopes)
            auth_principal_var.reset(principal)
        self.assertIn("VERIFICATION_PERMISSION_DENIED", str(ctx.exception))

    def test_mcp_reopen_denied_without_verification_scope(self):
        from unittest.mock import patch

        token = auth_token_var.set("test-token")
        scopes = auth_scopes_var.set((DEFAULT_SCOPE,))
        principal = auth_principal_var.set("brainpat:demo")
        try:
            with patch("src.services.mcp.main.guard_brainpat", return_value=True):
                with self.assertRaises(McpToolError) as ctx:
                    _reopen_conflict_sync("demo", "c-1", "look again")
        finally:
            auth_token_var.reset(token)
            auth_scopes_var.reset(scopes)
            auth_principal_var.reset(principal)
        self.assertIn("VERIFICATION_PERMISSION_DENIED", str(ctx.exception))

    def test_search_memory_filters_serialized_rejected_rows(self):
        class _Graph:
            def execute_operation(self, operation, brain_id):
                return {
                    "records": [
                        {"n": {"uuid": "bad", "verification_state": REJECTED}},
                        {"n": {"uuid": "ok", "verification_state": UNVERIFIED}},
                    ]
                }

        from src.adapters.graph import GraphAdapter
        from unittest.mock import patch

        adapter = GraphAdapter()
        adapter.add_client(_Graph())
        token = auth_token_var.set("test-token")
        try:
            with patch("src.services.mcp.main.guard_brainpat", return_value=True), patch(
                "src.services.mcp.main.graph_adapter", adapter
            ):
                payload = _search_memory_sync(
                    "MATCH (n) RETURN n", "demo", False
                )
        finally:
            auth_token_var.reset(token)
        import json

        body = json.loads(payload)
        self.assertEqual(len(body["records"]), 1)
        self.assertEqual(body["records"][0]["n"]["uuid"], "ok")


class Neo4jVerificationWriteTests(unittest.TestCase):
    def test_history_append_uses_list_concat(self):
        client = Neo4jClient.__new__(Neo4jClient)
        calls = []

        class _Driver:
            def execute_query(self, query, parameters_=None, database_=None):
                calls.append((query, parameters_, database_))
                return SimpleNamespace(records=[{"uuid": "rel-1"}])

        client.driver = _Driver()
        client.ensure_database = lambda brain_id: None
        client.get_fact_record = lambda fact_id, brain_id: {
            "kind": "relationship",
            "uuid": fact_id,
            "properties": {},
        }
        client._bind_property_value = lambda value: value
        client._run_query = lambda query, brain_id, params, **kwargs: client.driver.execute_query(
            query, parameters_=params, database_=brain_id
        )
        entry = serialize_history_entry(
            {
                "from_state": UNVERIFIED,
                "to_state": VERIFIED,
                "verified_by": "brainpat:demo",
                "verified_at": "2026-11-18T00:00:00+00:00",
            }
        )
        client.set_fact_verification(
            "rel-1",
            "braina",
            kind="relationship",
            properties={"verification_state": VERIFIED},
            history_entry=entry,
        )
        query, params, _db = calls[0]
        self.assertIn("+ [$history_entry]", query)
        self.assertEqual(params["history_entry"], entry)
        self.assertNotIn("MATCH (n) DETACH DELETE", query)

    def test_extra_props_drop_verification_fields(self):
        client = Neo4jClient.__new__(Neo4jClient)
        extra = client._relationship_property_primitives(
            {
                "verification_state": REJECTED,
                "verified_by": "spoof",
                "v_id": "v1",
            }
        )
        self.assertEqual(extra.get("v_id"), "v1")
        self.assertNotIn("verification_state", extra)
        self.assertNotIn("verified_by", extra)

    def test_citing_query_does_not_dot_access_string_properties(self):
        client = Neo4jClient.__new__(Neo4jClient)
        queries = []

        class _Driver:
            def execute_query(self, query, parameters_=None, database_=None):
                queries.append(query)
                return SimpleNamespace(records=[])

        client.driver = _Driver()
        client.ensure_database = lambda brain_id: None
        client._python_properties = lambda value: value or {}
        client.nodes_and_edges_citing("braina", ["chunk-1"], [])
        node_query, edge_query = queries[0], queries[1]
        self.assertIn("n.properties IS :: MAP", node_query)
        self.assertIn("n.properties IS :: STRING", node_query)
        self.assertIn("r.properties IS :: MAP", edge_query)
        self.assertIn("r.properties IS :: STRING", edge_query)

    def test_add_nodes_skips_cleaned_verification_keys(self):
        client = Neo4jClient.__new__(Neo4jClient)
        calls = []
        client.ensure_database = lambda brain_id: None
        client._bind_property_value = lambda value: value
        client._quoted_labels = lambda labels: "PERSON"
        client._run_query = (
            lambda query, brain_id, params, **kwargs: calls.append(params)
            or SimpleNamespace(records=[])
        )
        node = Node(
            uuid="n1",
            name="Alice",
            labels=["PERSON"],
            properties={"VERIFIED_BY": "spoof", "age": 30},
        )
        client.add_nodes([node], "braina")
        props = calls[0]["props"]
        self.assertEqual(props.get("age"), 30)
        self.assertNotIn("verified_by", props)
        self.assertNotIn("VERIFIED_BY", props)

    def test_networkx_add_nodes_strips_nested_verification_keys(self):
        client = NetworkXGraphClient.__new__(NetworkXGraphClient)
        captured = {}

        def _merge_node(brain_id, labels, identification, properties):
            captured["identification"] = identification
            captured["properties"] = properties
            return "n1"

        client._store = SimpleNamespace(
            ensure_database=lambda brain_id: None,
            merge_node=_merge_node,
        )
        client._clean_property_key = lambda key: key
        node = Node(
            uuid="n1",
            name="Alice",
            labels=["EVENT"],
            properties={
                "verification_state": VERIFIED,
                "properties": {
                    "verification_state": VERIFIED,
                    "source_chunk_ids": ["chunk-1"],
                },
            },
        )
        client.add_nodes(
            [node],
            "braina",
            identification_params={"verification_state": VERIFIED, "alias": "a1"},
        )
        props = captured["properties"]
        identification = captured["identification"]
        self.assertNotIn("verification_state", props)
        self.assertEqual(props["properties"]["source_chunk_ids"], ["chunk-1"])
        self.assertNotIn("verification_state", props["properties"])
        self.assertNotIn("verification_state", identification)
        self.assertEqual(identification.get("alias"), "a1")

    def test_extra_props_drop_cleaned_verification_keys(self):
        client = Neo4jClient.__new__(Neo4jClient)
        extra = client._relationship_property_primitives(
            {
                "VERIFIED_BY": "spoof",
                "Verification_State": REJECTED,
                "v_id": "v1",
            }
        )
        self.assertEqual(extra.get("v_id"), "v1")
        self.assertNotIn("verified_by", extra)
        self.assertNotIn("VERIFIED_BY", extra)
        self.assertNotIn("verification_state", extra)
        self.assertNotIn("Verification_State", extra)


class ServiceIgnoresCallerIdentityWhenActorSet(unittest.TestCase):
    def test_actor_wins_over_verified_by(self):
        class _Graph:
            def __init__(self):
                self.row = {
                    "kind": "relationship",
                    "uuid": "rel-1",
                    "name": "KNOWS",
                    "description": "",
                    "properties": {"uuid": "rel-1"},
                    "labels": [],
                }

            def get_fact_record(self, fact_id, brain_id):
                return self.row

            def set_fact_verification(
                self, fact_id, brain_id, *, kind, properties, history_entry=None
            ):
                from src.core.verification.facts import serialize_history_entry

                props = dict(self.row["properties"])
                props.update(properties)
                entry = serialize_history_entry(history_entry)
                if entry:
                    props["verification_history"] = [entry]
                self.row["properties"] = props
                return self.row

        record = apply_verification_action(
            _Graph(),
            fact_id="rel-1",
            brain_id="demo",
            action="verify",
            actor="brainpat:demo",
            verified_by="attacker",
        )
        self.assertEqual(record.verification.verified_by, "brainpat:demo")


def _dashboard_usage_context(secret, **body):
    import base64
    import hashlib
    import hmac
    import json
    import time

    payload = {
        "v": 1,
        "source": "dashboard_explore",
        "billable": False,
        "iat": int(time.time()),
        "exp": int(time.time()) + 60,
        **body,
    }
    encoded = base64.urlsafe_b64encode(json.dumps(payload).encode()).decode().rstrip("=")
    signature = base64.urlsafe_b64encode(
        hmac.new(secret.encode(), f"v1.{encoded}".encode(), hashlib.sha256).digest()
    ).decode().rstrip("=")
    return f"v1.{encoded}.{signature}"


def _signed_usage_context(secret, **body):
    import base64
    import hashlib
    import hmac
    import json
    import time

    payload = {
        "source": "dashboard_explore",
        "billable": True,
        "iat": int(time.time()),
        "exp": int(time.time()) + 60,
    }
    payload.update(body)
    encoded = base64.urlsafe_b64encode(
        json.dumps(payload, separators=(",", ":")).encode()
    ).decode().rstrip("=")
    signature = base64.urlsafe_b64encode(
        hmac.new(secret.encode(), f"v1.{encoded}".encode(), hashlib.sha256).digest()
    ).decode().rstrip("=")
    return f"v1.{encoded}.{signature}"


class SystemUsageContextActorTests(unittest.TestCase):
    def _request(self, principal, scopes, headers=None):
        from types import SimpleNamespace

        return SimpleNamespace(
            state=SimpleNamespace(principal=principal, scopes=scopes),
            headers=headers or {},
        )

    def test_signed_context_sets_user_actor_for_system_principal(self):
        from src.core.auth.scopes import VERIFICATION_SCOPE
        from src.core.saving.ingest_manifest import (
            decode_signed_usage_context,
            decode_usage_context,
        )
        from src.services.api.dependencies import require_verification_permission

        token = _signed_usage_context("test-secret", actorUserId="42")
        request = self._request(
            "system",
            [DEFAULT_SCOPE, VERIFICATION_SCOPE],
            {"X-Usage-Context": token},
        )
        with patch.dict(os.environ, {"USAGE_CONTEXT_SECRET": "test-secret"}):
            self.assertIsNone(decode_usage_context(token))
            body = decode_signed_usage_context(token)
            self.assertEqual(body["actorUserId"], "42")
            self.assertEqual(body["source"], "dashboard_explore")
            self.assertNotIn("jobId", body)
            self.assertEqual(require_verification_permission(request), "user:42")

    def test_missing_or_invalid_signature_falls_back_to_principal(self):
        from src.core.auth.scopes import VERIFICATION_SCOPE
        from src.services.api.dependencies import require_verification_permission

        valid = _signed_usage_context("test-secret", actorUserId="42")
        missing = self._request("system", [DEFAULT_SCOPE, VERIFICATION_SCOPE])
        invalid = self._request(
            "system",
            [DEFAULT_SCOPE, VERIFICATION_SCOPE],
            {"X-Usage-Context": valid + "tampered"},
        )
        unsigned = self._request(
            "system",
            [DEFAULT_SCOPE, VERIFICATION_SCOPE],
            {"X-Usage-Context": "v1.not-a-token.nope"},
        )
        pat = self._request(
            "brainpat:demo",
            [DEFAULT_SCOPE, VERIFICATION_SCOPE],
            {"X-Usage-Context": valid + "tampered"},
        )
        with patch.dict(os.environ, {"USAGE_CONTEXT_SECRET": "test-secret"}):
            self.assertEqual(require_verification_permission(missing), "system")
            self.assertEqual(require_verification_permission(invalid), "system")
            self.assertEqual(require_verification_permission(unsigned), "system")
            self.assertEqual(require_verification_permission(pat), "brainpat:demo")

    def test_non_system_principal_is_unaffected_by_signed_context(self):
        from src.core.auth.scopes import VERIFICATION_SCOPE
        from src.services.api.dependencies import require_verification_permission

        token = _signed_usage_context("test-secret", actorUserId="42")
        request = self._request(
            "brainpat:demo",
            [DEFAULT_SCOPE, VERIFICATION_SCOPE],
            {"X-Usage-Context": token},
        )
        with patch.dict(os.environ, {"USAGE_CONTEXT_SECRET": "test-secret"}):
            self.assertEqual(require_verification_permission(request), "brainpat:demo")

    def test_dashboard_token_sets_actor_for_verify_reject_and_conflict_resolve(self):
        from fastapi import FastAPI, Request
        from fastapi.testclient import TestClient

        from src.adapters.graph import GraphAdapter
        from src.core.auth.scopes import VERIFICATION_SCOPE
        from src.core.saving.conflicts import detect_conflicts
        from src.lib.postgresql.graph_store import PostgreSQLGraphStore, _BrainGraph
        from src.services.api.errors import install_error_handlers
        from src.services.api.routes.model import model_router
        from src.services.api.routes.retrieve import retrieve_router
        tests_dir = os.path.dirname(os.path.abspath(__file__))
        if tests_dir not in sys.path:
            sys.path.insert(0, tests_dir)
        from test_conflicts import (
            DetectionEngineTests,
            FakeGraph,
            MemoryConflictStore,
        )

        client = NetworkXGraphClient.__new__(NetworkXGraphClient)
        store = PostgreSQLGraphStore.__new__(PostgreSQLGraphStore)
        store._brains = {}
        store._brain_locks = {}
        store._brain_locks_guard = __import__("threading").Lock()
        store._schema_ready = set()
        store._search_ready_brains = set()
        store._persist_node = MagicMock()
        store._persist_relationship = MagicMock()

        def _memory_locked_update(brain_id, entity_uuid, spec, brain):
            is_relationship = bool(spec.get("is_relationship"))
            new_properties = spec.get("new_properties") or {}
            properties_to_remove = spec.get("properties_to_remove") or []
            history_entry = spec.get("history_entry")
            if is_relationship:
                for source, target, key, data in brain.graph.edges(keys=True, data=True):
                    if data.get("uuid") != entity_uuid and key != entity_uuid:
                        continue
                    if spec.get("expected_open") and (
                        data.get("invalid_at") or data.get("valid_to")
                    ):
                        return None
                    store._apply_property_update(
                        data, new_properties, properties_to_remove, history_entry
                    )
                    store._persist_relationship(
                        brain_id, key, data.get("rel_type"), source, target, data
                    )
                    payload = dict(data)
                    payload["uuid"] = key
                    return {"data": payload}
                return None
            if entity_uuid not in brain.graph:
                return None
            data = dict(brain.graph.nodes[entity_uuid])
            store._apply_property_update(
                data, new_properties, properties_to_remove, history_entry
            )
            node = brain.graph.nodes[entity_uuid]
            node.clear()
            node.update(data)
            store._persist_node(brain_id, entity_uuid, data)
            return {"data": data}

        store._update_locked_entity_row = _memory_locked_update
        store.ensure_database = lambda brain_id: store._brains.setdefault(
            brain_id, _BrainGraph(brain_id)
        )
        store.get_brain = lambda brain_id: store._brains[brain_id]
        store._load_brain = lambda brain_id: store._brains.setdefault(
            brain_id, _BrainGraph(brain_id)
        )
        store.invalidate_brain = lambda brain_id: None
        client._store = store
        graph = GraphAdapter()
        graph.add_client(client)
        alice = graph.add_nodes(
            [Node(uuid="alice-1", name="Alice", labels=["PERSON"], description="p")],
            "demo",
        )[0]
        bob = graph.add_nodes(
            [Node(uuid="bob-1", name="Bob", labels=["PERSON"], description="p")],
            "demo",
        )[0]
        made = Predicate(uuid="rel-made", name="KNOWS", description="knows")
        graph.add_relationship(alice, made, bob, "demo")
        other = Predicate(uuid="rel-other", name="LIKES", description="likes")
        graph.add_relationship(alice, other, bob, "demo")

        conflicts = MemoryConflictStore()
        found = detect_conflicts(
            conflicts, FakeGraph(DetectionEngineTests()._refund_triples()), "demo"
        )
        conflict = found[0]
        token = _signed_usage_context("test-secret", actorUserId="42")
        bad = token + "tampered"
        data = MagicMock()
        data.get_text_chunks_by_ids.return_value = ([], [])
        data.get_text_chunks.return_value = ([], 0)

        app = FastAPI()
        install_error_handlers(app)

        @app.middleware("http")
        async def inject_brain(request: Request, call_next):
            request.state.brain_id = "demo"
            request.state.principal = getattr(request.state, "principal", None) or "system"
            if request.headers.get("X-Test-Principal"):
                request.state.principal = request.headers["X-Test-Principal"]
            request.state.scopes = [DEFAULT_SCOPE, VERIFICATION_SCOPE]
            return await call_next(request)

        app.include_router(model_router)
        app.include_router(retrieve_router)
        api = TestClient(app)

        with patch(
            "src.services.api.controllers.verification.graph_adapter", graph
        ), patch(
            "src.services.kg_agent.main.graph_adapter", graph
        ), patch(
            "src.services.api.controllers.conflicts.data_adapter", conflicts
        ), patch(
            "src.services.api.controllers.conflicts.graph_adapter", graph
        ), patch(
            "src.services.data.main.data_adapter", data
        ), patch.dict(os.environ, {"USAGE_CONTEXT_SECRET": "test-secret"}):
            verified = api.post(
                f"/model/facts/{made.uuid}/verify",
                json={"note": "ok"},
                headers={"X-Usage-Context": token},
            )
            rejected = api.post(
                f"/model/facts/{other.uuid}/reject",
                json={"note": "no"},
                headers={"X-Usage-Context": token},
            )
            resolved = api.post(
                f"/retrieve/conflicts/{conflict.id}/resolve",
                json={"notes": "keep first", "method": "manual"},
                headers={"X-Usage-Context": token},
            )
            fallback = api.post(
                f"/model/facts/{made.uuid}/verify",
                json={"note": "again"},
                headers={
                    "X-Usage-Context": bad,
                    "X-Test-Principal": "brainpat:demo",
                },
            )

        self.assertEqual(verified.status_code, 200, verified.text)
        self.assertEqual(verified.json()["verification"]["verified_by"], "user:42")
        self.assertEqual(rejected.status_code, 200, rejected.text)
        self.assertEqual(rejected.json()["verification"]["verified_by"], "user:42")
        self.assertEqual(resolved.status_code, 200, resolved.text)
        self.assertEqual(
            resolved.json()["conflict"]["resolution"]["resolved_by"], "user:42"
        )
        self.assertEqual(fallback.status_code, 200, fallback.text)
        self.assertEqual(
            fallback.json()["verification"]["verified_by"], "brainpat:demo"
        )

    def test_dashboard_actor_user_id_without_job_id(self):
        from src.core.auth.scopes import VERIFICATION_SCOPE
        from src.core.saving.ingest_manifest import (
            decode_signed_usage_context,
            decode_usage_context,
        )
        from src.services.api.dependencies import require_verification_permission

        token = _dashboard_usage_context("test-secret", actorUserId="42")
        request = self._request(
            "system",
            [DEFAULT_SCOPE, VERIFICATION_SCOPE],
            {"X-Usage-Context": token},
        )
        with patch.dict(os.environ, {"USAGE_CONTEXT_SECRET": "test-secret"}):
            self.assertIsNone(decode_usage_context(token))
            body = decode_signed_usage_context(token)
            self.assertIsNotNone(body)
            self.assertNotIn("jobId", body)
            self.assertEqual(body.get("actorUserId"), "42")
            self.assertEqual(require_verification_permission(request), "user:42")

    def test_forged_or_unsigned_dashboard_context_stays_system(self):
        from src.core.auth.scopes import VERIFICATION_SCOPE
        from src.services.api.dependencies import require_verification_permission

        valid = _dashboard_usage_context("test-secret", actorUserId="42")
        forged = _dashboard_usage_context("other-secret", actorUserId="42")
        unsigned = self._request(
            "system",
            [DEFAULT_SCOPE, VERIFICATION_SCOPE],
            {"X-Usage-Context": valid + "tampered"},
        )
        wrong_secret = self._request(
            "system",
            [DEFAULT_SCOPE, VERIFICATION_SCOPE],
            {"X-Usage-Context": forged},
        )
        missing = self._request("system", [DEFAULT_SCOPE, VERIFICATION_SCOPE])
        with patch.dict(os.environ, {"USAGE_CONTEXT_SECRET": "test-secret"}):
            self.assertEqual(require_verification_permission(unsigned), "system")
            self.assertEqual(require_verification_permission(wrong_secret), "system")
            self.assertEqual(require_verification_permission(missing), "system")


if __name__ == "__main__":
    unittest.main()

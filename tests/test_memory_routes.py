from __future__ import annotations

import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from test_agent_memory_save import FakeEmbeddings, FakeVectors, current_facts
from test_intent_mcp import FakeData, FakeGraph

from src.services.api.dependencies import get_brain_id
from src.services.api.errors import install_error_handlers
from src.services.api.routes.memory import memory_router


class FakeCache:
    def __init__(self):
        self.values = {}

    def set_nx(self, key, value, brain_id="default", expires_in=None):
        if (brain_id, key) in self.values:
            return False
        self.values[(brain_id, key)] = value
        return True

    def get(self, key, brain_id="default"):
        return self.values.get((brain_id, key))

    def set(self, key, value, brain_id="default", expires_in=None):
        self.values[(brain_id, key)] = value
        return True

    def delete(self, key, brain_id="default"):
        return self.values.pop((brain_id, key), None) is not None


class DownCache:
    def set_nx(self, *args, **kwargs):
        raise ConnectionError("cache down")


class MemoryRouteTests(unittest.TestCase):
    def setUp(self):
        for helper in ("_seed_nodes_for_text", "_retrieve_passages"):
            stub = patch(f"src.services.api.controllers.retrieve.{helper}", return_value=[])
            stub.start()
            self.addCleanup(stub.stop)
        self.graph, self.data, self.cache = FakeGraph(), FakeData(), FakeCache()
        for target, value in (
            ("graph_adapter", self.graph),
            ("data_adapter", self.data),
            ("cache_adapter", self.cache),
            ("embeddings_adapter", FakeEmbeddings()),
            ("vector_store_adapter", FakeVectors()),
        ):
            patcher = patch(f"src.core.instances.{target}", value)
            patcher.start()
            self.addCleanup(patcher.stop)
        parser = patch("src.core.intent.parse._configured_llm", return_value=None)
        parser.start()
        self.addCleanup(parser.stop)
        app = FastAPI()
        app.include_router(memory_router)
        app.dependency_overrides[get_brain_id] = lambda: "alpha"
        install_error_handlers(app)
        self.client = TestClient(app)

    def save(self, *texts, request_id="request-1", **extra):
        facts = [{"text": text, "source": "mail:1"} for text in texts]
        return self.client.post(
            "/memory/save",
            json={"facts": facts, "request_id": request_id, "writer": "agent:42", **extra},
        )

    def test_save_records_the_agent_and_counts_stored_characters(self):
        body = self.save("Alice lives in Paris", "Refund window is 30 days").json()
        self.assertEqual([item["outcome"] for item in body["results"]], ["added", "added"])
        self.assertEqual(body["stored_chars"], 44)
        self.assertEqual(body["results"][0]["fact"]["writer"], "agent:42")

    def test_the_same_request_id_returns_the_original_result(self):
        first = self.save("Alice lives in Paris").json()
        second = self.save("Alice lives in Paris").json()
        self.assertEqual(first["results"], second["results"])
        self.assertEqual((first["replayed"], second["replayed"]), (False, True))
        self.assertEqual(len(self.graph.edges), 1)

    def test_a_request_id_cannot_carry_different_content(self):
        self.save("Alice lives in Paris")
        response = self.save("Alice lives in London")
        self.assertEqual(response.status_code, 409)
        self.assertEqual(response.json()["error"]["code"], "request_id_reused")

    def test_a_running_request_is_not_started_twice(self):
        self.save("Alice lives in Paris")
        for key, value in list(self.cache.values.items()):
            self.cache.values[key] = value.split(', "result"')[0] + "}"
        response = self.save("Alice lives in Paris")
        self.assertEqual(response.status_code, 409)
        self.assertEqual(response.json()["error"]["code"], "request_in_progress")

    def test_saving_still_works_and_stays_unique_without_a_cache(self):
        with patch("src.core.instances.cache_adapter", DownCache()):
            self.assertEqual(self.save("Alice lives in Paris").json()["stored_chars"], 20)
            again = self.save("Alice lives in Paris").json()
        self.assertEqual(again["results"][0]["outcome"], "already_known")
        self.assertEqual(again["stored_chars"], 0)

    def test_a_failed_fact_can_be_retried_with_the_same_request_id(self):
        real, self.graph.add_relationship = self.graph.add_relationship, None
        self.assertEqual(self.save("Alice lives in Paris").json()["results"][0]["outcome"], "failed")
        self.graph.add_relationship = real
        self.assertEqual(self.save("Alice lives in Paris").json()["results"][0]["outcome"], "added")

    def test_invalid_requests_are_refused(self):
        self.assertEqual(self.save().status_code, 422)
        self.assertEqual(self.save(*["Alice lives in Paris"] * 21).status_code, 422)
        self.assertEqual(self.save("Alice lives in Paris", request_id="x").status_code, 422)
        response = self.client.post(
            "/memory/save",
            json={
                "facts": [{"text": "Alice lives in Paris", "source": "a", "valid_from": "soon"}],
                "request_id": "request-2",
            },
        )
        self.assertEqual(response.status_code, 422)
        self.assertEqual(self.graph.edges, [])

    def test_find_returns_ids_that_correct_accepts(self):
        saved = self.save("Alice lives in Paris").json()["results"][0]["fact"]["fact_id"]
        body = self.client.post("/memory/find", json={"question": "Where does Alice live?"}).json()
        self.assertIn(saved, [fact["fact_id"] for fact in body["facts"]])
        bad = self.client.post("/memory/find", json={"question": "Alice", "as_of": "soon"})
        self.assertEqual(bad.status_code, 422)

    def test_correcting_back_within_the_same_second_restores_the_earlier_value(self):
        first = self.save("Alice lives in Paris").json()["results"][0]["fact"]["fact_id"]
        second = self.correct(first, "Alice lives in London", request_id="request-2").json()["fact"]["fact_id"]
        third = self.correct(second, "Alice lives in Paris", request_id="request-3").json()
        self.assertEqual(third["fact"]["status"], "unverified")
        facts = self.client.post("/memory/find", json={"question": "Where does Alice live?"}).json()["facts"]
        self.assertEqual([fact["text"] for fact in facts], ["Alice lives in Paris"])

    def correct(self, fact_id, correction=None, request_id="correct-1"):
        return self.client.post(
            "/memory/correct",
            json={
                "fact_id": fact_id,
                "reason": "moved",
                "correction": correction,
                "request_id": request_id,
                "writer": "agent:42",
            },
        )

    def test_correct_replaces_keeps_history_and_is_safe_to_retry(self):
        old = self.save("Alice lives in Paris").json()["results"][0]["fact"]["fact_id"]
        first = self.correct(old, "Alice lives in London")
        self.assertEqual(first.status_code, 200)
        self.assertEqual(first.json()["stored_chars"], 21)
        self.assertEqual(first.json()["previous"]["status"], "superseded")
        self.assertTrue(self.correct(old, "Alice lives in London").json()["replayed"])
        self.assertEqual([r["object_name"] for r in current_facts(self.graph)], ["London"])
        changed = self.correct(old, "Alice lives in Oslo", request_id="correct-2")
        self.assertEqual(changed.status_code, 409)
        self.assertEqual(changed.json()["error"]["code"], "fact_not_current")

    def test_correct_never_retires_a_verified_fact_saved_alongside(self):
        verified = self.save("Alice lives in Paris").json()["results"][0]["fact"]["fact_id"]
        self.graph.set_fact_verification(
            verified, "alpha", kind="relationship", properties={"verification_state": "verified"}
        )
        fact = {"text": "Alice lives in London", "source": "mail:2", "separate_from": [verified]}
        saved = self.client.post(
            "/memory/save",
            json={"facts": [fact], "request_id": "request-2", "writer": "agent:42"},
        ).json()["results"][0]
        self.assertEqual(saved["outcome"], "added")
        changed = self.correct(saved["fact"]["fact_id"], "Alice lives in Oslo").json()
        self.assertEqual(changed["superseded"], [saved["fact"]["fact_id"]])
        self.assertEqual(self.graph.get_fact_record(verified, "alpha")["properties"].get("valid_to"), None)
        undone = self.correct(changed["fact"]["fact_id"], "Alice lives in London", request_id="undo-0001")
        self.assertEqual(undone.status_code, 200)
        self.assertEqual(
            sorted(row["object_name"] for row in current_facts(self.graph)), ["London", "Paris"]
        )

    def test_correct_without_a_replacement_rejects_the_fact(self):
        old = self.save("Alice lives in Paris").json()["results"][0]["fact"]["fact_id"]
        live = [
            chunk
            for chunk in self.data.chunks
            if (chunk.metadata or {}).get("fact_id") == old
            and not (chunk.metadata or {}).get("superseded_at")
        ]
        self.assertTrue(live)
        body = self.correct(old).json()
        self.assertEqual((body["fact"]["status"], body["stored_chars"]), ("rejected", 0))
        stale = [
            chunk
            for chunk in self.data.chunks
            if (chunk.metadata or {}).get("fact_id") == old
            and not (chunk.metadata or {}).get("superseded_at")
        ]
        self.assertEqual(stale, [])

    def test_correct_refuses_verified_and_unknown_facts(self):
        old = self.save("Alice lives in Paris").json()["results"][0]["fact"]["fact_id"]
        self.graph.set_fact_verification(
            old, "alpha", kind="relationship", properties={"verification_state": "verified"}
        )
        blocked = self.correct(old, "Alice lives in London")
        self.assertEqual((blocked.status_code, blocked.json()["error"]["code"]), (409, "verified_fact"))
        self.assertEqual(self.correct("missing", "x", request_id="correct-3").status_code, 404)


class McpInstructionTests(unittest.TestCase):
    def test_the_first_512_characters_stand_alone(self):
        from src.services.mcp.intent_tools import SERVER_INSTRUCTIONS

        opening = SERVER_INSTRUCTIONS[:512]
        for required in ("brainapi_recall", "brainapi_remember", "already_known", "needs_decision"):
            self.assertIn(required, opening)
        self.assertIn("passwords", SERVER_INSTRUCTIONS)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import hashlib
import json
import math
import re
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from test_intent_mcp import FakeBrain, FakeData, FakeGraph, _guard

from src.constants.embeddings import Vector
from src.core.intent.index import FactIndex
from src.core.intent.models import FactInput
from src.core.intent.parse import ParsedFact
from src.core.intent.lock import brain_save_lock
from src.core.intent.reconcile import _Prepared, _save_one, save_facts
from src.core.intent.service import remember_fact

CASES = json.loads(
    (Path(__file__).parent / "fixtures" / "agent_memory_cases.json").read_text()
)["cases"]


class FakeEmbeddings:
    def __init__(self, broken=False):
        self.broken = broken
        self.calls = []

    def _vector(self, text):
        self.calls.append(text)
        if self.broken:
            return Vector(id="empty", embeddings=[], metadata={})
        values = [0.0] * 64
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            slot = int(hashlib.sha256(token[:6].encode()).hexdigest(), 16) % 64
            values[slot] += 1.0
        norm = math.sqrt(sum(v * v for v in values)) or 1.0
        digest = hashlib.sha256(f"{len(self.calls)}:{text}".encode()).hexdigest()
        return Vector(id=digest, embeddings=[v / norm for v in values], metadata={})

    def embed_text(self, text):
        return self._vector(text)

    def embed_texts(self, texts):
        return [self._vector(text) for text in texts]


class FakeVectors:
    def __init__(self):
        self.stores = {}

    def add_vectors(self, vectors, store, brain_id="default"):
        rows = self.stores.setdefault((brain_id, store), [])
        rows.extend(vectors)
        return [vector.id for vector in vectors]

    def search_vectors(self, data_vector, brain_id="default", store="default", k=10):
        hits = []
        for vector in self.stores.get((brain_id, store), []):
            similarity = sum(a * b for a, b in zip(data_vector, vector.embeddings))
            hits.append(vector.model_copy(update={"distance": 1.0 - similarity}))
        return sorted(hits, key=lambda item: item.distance)[:k]

    def texts(self, brain_id, store):
        return self.stores.get((brain_id, store), [])


def current_facts(graph):
    rows = [graph.get_fact_record(edge.uuid) for _s, edge, _o in graph.edges]
    return [
        row
        for row in rows
        if not row["properties"].get("invalid_at")
        and row["properties"].get("verification_state") != "rejected"
    ]


class RememberToolBaselineTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        from src.services.mcp import intent_tools as tools

        self.tools = tools
        self.graph = FakeGraph()
        self.data = FakeData([FakeBrain("alpha", "pat-alpha")])
        self.embeddings = FakeEmbeddings()
        self.vectors = FakeVectors()
        for target in (
            patch.object(tools, "_graph_and_data", lambda: (self.graph, self.data)),
            patch.object(tools, "_auth_token", return_value="pat-alpha"),
            patch.object(tools, "guard_brainpat", _guard),
            patch("src.core.intent.parse._configured_llm", return_value=None),
            patch("src.core.instances.embeddings_adapter", self.embeddings),
            patch("src.core.instances.vector_store_adapter", self.vectors),
        ):
            target.start()
            self.addCleanup(target.stop)

    async def remember(self, fact, **kwargs):
        result = await self.tools.brainapi_remember(fact=fact, source="notes.md", **kwargs)
        self.assertIsNone(result.structuredContent.get("error"))
        return result.structuredContent

    async def test_repeating_a_current_fact_writes_nothing(self):
        await self.remember("Alice lives in Paris")
        await self.remember("Alice lives in Paris")
        self.assertEqual(len(self.graph.edges), 1)
        self.assertEqual(len(self.data.chunks), 1)

    async def test_a_saved_fact_is_embedded(self):
        payload = await self.remember("Alice lives in Paris")
        stored = self.vectors.texts("alpha", "relationships")
        self.assertEqual(
            [vector.metadata.get("uuid") for vector in stored],
            [payload["fact"]["fact_id"]],
        )

    async def test_a_reworded_fact_does_not_become_a_second_current_fact(self):
        await self.remember("Acme is headquartered in Berlin")
        await self.remember("Acme's headquarters are in Berlin")
        self.assertEqual(len(current_facts(self.graph)), 1)


def parsed_fact(text, triple):
    subject, predicate, obj = triple
    return ParsedFact(" ".join(text.split()).rstrip(" .;,:"), subject, predicate, obj, "ENTITY", "ENTITY")


class Brain:
    def __init__(self, triples=None, broken=False):
        self.graph = FakeGraph()
        self.data = FakeData()
        self.vectors = FakeVectors()
        self.embeddings = FakeEmbeddings(broken=broken)
        self.triples = triples or {}

    def index(self):
        return FactIndex(self.embeddings, self.vectors)

    def seed(self, fact):
        saved = remember_fact(
            fact=fact["text"],
            parsed=parsed_fact(fact["text"], fact["triple"]),
            source=fact.get("source", "seed.md"),
            source_key=fact.get("source_key"),
            valid_from=fact.get("valid_from"),
            brain_id="alpha",
            graph=self.graph,
            data=self.data,
            index=self.index(),
        )
        if fact.get("verified"):
            self.set_state(saved.fact.fact_id, "verified")
        return saved.fact.fact_id

    def set_state(self, fact_id, state):
        self.graph.set_fact_verification(
            fact_id, "alpha", kind="relationship", properties={"verification_state": state}
        )

    def save(self, *facts, **kwargs):
        entries, triples = [], dict(self.triples)
        for fact in facts:
            triples[fact["text"]] = fact.get("triple")
            fields = {k: v for k, v in fact.items() if k != "triple"}
            entries.append(FactInput(**{"source": "agent", **fields}))

        def parse(text):
            triple = triples.get(text)
            from src.core.intent.parse import parse_fact_text_regex

            return parsed_fact(text, triple) if triple else parse_fact_text_regex(text)

        with patch("src.core.intent.reconcile.parse_fact_text", parse):
            return save_facts(
                entries,
                brain_id="alpha",
                graph=self.graph,
                data=self.data,
                index=self.index(),
                **kwargs,
            )

    def state(self, fact_id):
        row = self.graph.get_fact_record(fact_id)
        return bool(row["properties"].get("invalid_at"))


def run_case(case):
    brain = Brain()
    ids = {fact["text"]: brain.seed(fact) for fact in case["existing"]}
    edges = len(brain.graph.edges)
    result = brain.save(case["incoming"]).results[0]
    closed = {text for text, fact_id in ids.items() if brain.state(fact_id)}
    return result, closed, len(brain.graph.edges) - edges


class LabelledOutcomeTests(unittest.TestCase):
    def test_outcomes_reach_the_release_bar_and_never_replace_the_wrong_fact(self):
        wrong = []
        for case in CASES:
            result, closed, written = run_case(case)
            replaces = set(case.get("replaces") or [])
            if case["expect"] == ["updated"] and not replaces:
                replaces = {case["existing"][0]["text"]}
            verified = {f["text"] for f in case["existing"] if f.get("verified")}
            with self.subTest(case=case["id"]):
                self.assertFalse(closed & verified, "a verified fact was replaced")
                self.assertFalse(closed - replaces, "an unrelated fact was replaced")
                self.assertEqual(written, 1 if result.outcome in {"added", "updated"} else 0)
                if case["group"] == "repeated":
                    self.assertEqual(result.outcome, "already_known")
                if result.outcome == "needs_decision":
                    self.assertTrue(result.related)
            if result.outcome not in case["expect"]:
                wrong.append((case["id"], result.outcome, case["expect"]))
        self.assertLessEqual(len(wrong) / len(CASES), 0.10, wrong)


PARIS = {"text": "Alice lives in Paris", "triple": ["Alice", "LIVES_IN", "Paris"]}
LONDON = {"text": "Alice lives in London", "triple": ["Alice", "LIVES_IN", "London"]}
BERLIN = {"text": "Acme is headquartered in Berlin", "triple": ["Acme", "HEADQUARTERED_IN", "Berlin"]}
MUNICH = {"text": "Acme is headquartered in Munich", "triple": ["Acme", "HEADQUARTERED_IN", "Munich"]}
REFUND_30 = {"text": "Refund window is 30 days", "triple": ["Refund window", "IS", "30 days"]}
REFUND_14 = {"text": "Refund window is 14 days", "triple": ["Refund window", "IS", "14 days"]}


class SaveBehaviourTests(unittest.TestCase):
    def test_batch_counts_only_stored_characters(self):
        brain = Brain()
        brain.seed(PARIS)
        brain.seed(REFUND_30)
        result = brain.save(PARIS, REFUND_14, BERLIN)
        self.assertEqual(
            [item.outcome for item in result.results],
            ["already_known", "needs_decision", "added"],
        )
        self.assertEqual(result.stored_chars, len(BERLIN["text"]))

    def test_facts_in_one_batch_are_compared_with_each_other(self):
        result = Brain().save(PARIS, PARIS)
        self.assertEqual([r.outcome for r in result.results], ["added", "already_known"])

    def test_confirming_a_separate_fact_keeps_both(self):
        brain = Brain()
        old = brain.seed(REFUND_30)
        self.assertEqual(brain.save(REFUND_14).results[0].related[0].fact_id, old)
        saved = brain.save({**REFUND_14, "separate_from": [old]}).results[0]
        self.assertEqual(saved.outcome, "added")
        self.assertFalse(brain.state(old))

    def test_a_verified_single_value_survives_a_confirmed_separate_fact(self):
        brain = Brain()
        old = brain.seed({**BERLIN, "verified": True})
        blocked = brain.save(MUNICH).results[0]
        self.assertEqual((blocked.outcome, blocked.reason), ("needs_decision", "verified_conflict"))
        self.assertEqual(brain.save({**MUNICH, "separate_from": [old]}).results[0].outcome, "added")
        self.assertFalse(brain.state(old))

    def test_a_rejected_fact_is_not_saved_again(self):
        brain = Brain()
        old = brain.seed(PARIS)
        brain.set_state(old, "rejected")
        result = brain.save({**PARIS, "separate_from": [old]}).results[0]
        self.assertEqual((result.outcome, result.reason), ("needs_decision", "previously_rejected"))
        self.assertEqual(len(brain.graph.edges), 1)

    def test_a_value_can_change_back(self):
        brain = Brain()
        outcomes = [brain.save(fact).results[0].outcome for fact in (PARIS, LONDON, PARIS)]
        self.assertEqual(outcomes, ["added", "updated", "updated"])
        self.assertEqual(
            [row["object_name"] for row in current_facts(brain.graph)], ["Paris"]
        )

    def test_an_update_returns_and_retires_the_previous_value(self):
        brain = Brain()
        old = brain.seed(BERLIN)
        result = brain.save(MUNICH).results[0]
        self.assertEqual([fact.fact_id for fact in result.previous], [old])
        stale = [chunk for chunk in brain.data.chunks if chunk.metadata["fact_id"] == old]
        self.assertTrue(stale and all(chunk.metadata.get("valid_to") for chunk in stale))

    def test_older_information_is_kept_as_history(self):
        brain = Brain()
        now = brain.seed({**PARIS, "valid_from": "2024-01-01T00:00:00Z"})
        result = brain.save({**LONDON, "valid_from": "2019-01-01T00:00:00Z"}).results[0]
        self.assertEqual((result.outcome, result.fact.status), ("added", "superseded"))
        self.assertFalse(brain.state(now))
        again = brain.save({**LONDON, "valid_from": "2019-01-01T00:00:00Z"})
        self.assertEqual(again.results[0].outcome, "already_known")
        self.assertEqual(again.stored_chars, 0)

    def test_a_failed_embedding_is_reported_and_repaired_on_the_next_save(self):
        brain = Brain(broken=True)
        first = brain.save(PARIS).results[0]
        self.assertEqual((first.outcome, first.indexed), ("added", False))
        self.assertIn("not searchable", first.text)
        brain.embeddings.broken = False
        second = brain.save(PARIS).results[0]
        self.assertEqual((second.outcome, second.indexed), ("already_known", True))
        self.assertEqual(len(brain.vectors.texts("alpha", "relationships")), 1)
        self.assertEqual(len(brain.graph.edges), 1)

    def test_an_imported_document_with_the_same_source_key_is_untouched(self):
        from src.constants.data import TextChunk

        brain = Brain()
        document = TextChunk(text="A whole report.", metadata={"source_key": "doc:1"})
        brain.data.chunks.append(document)
        brain.save({**PARIS, "source_key": "doc:1"})
        self.assertNotIn("superseded_at", document.metadata)

    def test_a_source_key_may_not_repeat_in_one_request(self):
        with self.assertRaises(ValueError):
            Brain().save({**PARIS, "source_key": "k"}, {**BERLIN, "source_key": "k"})

    def test_one_broken_fact_does_not_hide_what_was_stored(self):
        brain = Brain()
        real = brain.graph.add_relationship

        def flaky(subject, predicate, to_object, brain_id="default"):
            if to_object.name == "Berlin":
                raise RuntimeError("database went away")
            return real(subject, predicate, to_object, brain_id)

        brain.graph.add_relationship = flaky
        result = brain.save(BERLIN, PARIS)
        self.assertEqual([r.outcome for r in result.results], ["failed", "added"])
        self.assertNotIn("database", result.results[0].text)
        self.assertEqual(result.stored_chars, len(PARIS["text"]))

    def test_simultaneous_saves_leave_one_current_fact(self):
        for facts in ([PARIS, LONDON], [PARIS, PARIS]):
            brain = Brain()
            with ThreadPoolExecutor(max_workers=2) as pool:
                index = brain.index()
                items = [
                    _Prepared(
                        FactInput(text=fact["text"], source="agent"),
                        parsed_fact(fact["text"], fact["triple"]),
                        index.embed(fact["text"]),
                    )
                    for fact in facts
                ]

                def run(item):
                    with brain_save_lock("alpha"):
                        return _save_one(
                            item,
                            brain_id="alpha",
                            token=None,
                            writer=None,
                            graph=brain.graph,
                            data=brain.data,
                            index=index,
                        ).outcome

                outcomes = sorted(pool.map(run, items))
            self.assertIn("added", outcomes)
            self.assertEqual(len(current_facts(brain.graph)), 1)


class LabelledCaseShapeTests(unittest.TestCase):
    def test_cases_cover_every_group(self):
        groups = {}
        for case in CASES:
            groups.setdefault(case["group"], []).append(case["id"])
        self.assertEqual(
            set(groups), {"new", "repeated", "reworded", "changed", "unrelated"}
        )
        self.assertGreaterEqual(len(CASES), 60)
        self.assertEqual(len({case["id"] for case in CASES}), len(CASES))


if __name__ == "__main__":
    unittest.main()

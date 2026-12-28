import unittest

from src.constants.data import TextChunk
from src.constants.kg import Node, Predicate
from src.core.saving.source_passages import (
    page_source_key,
    prepare_source_revision,
    relationship_is_current,
    screen_passage_hits,
    source_content_hash,
    visible_passage_body,
)


class _Store:
    def __init__(self, chunks: list[TextChunk] | None = None):
        self.chunks = list(chunks or [])
        self.marked: list[tuple[list[str], str]] = []

    def get_text_chunks(self, brain_id, limit=10, skip=0, query_text=None, metadata_eq=None, order="desc"):
        matched = []
        for chunk in self.chunks:
            meta = chunk.metadata or {}
            if metadata_eq and any(meta.get(key) != value for key, value in metadata_eq.items()):
                continue
            matched.append(chunk)
        return matched[skip : skip + limit], len(matched)

    def mark_text_chunks_superseded(self, ids, superseded_at, brain_id):
        self.marked.append((list(ids), superseded_at))
        for chunk in self.chunks:
            if str(chunk.id) in ids:
                chunk.metadata["superseded_at"] = superseded_at

    def get_text_chunks_by_ids(self, ids, with_observations, brain_id):
        wanted = set(ids)
        return [chunk for chunk in self.chunks if str(chunk.id) in wanted], []


class _Graph:
    def __init__(self, triples):
        self.triples = list(triples)
        self.updates = []

    def nodes_and_edges_citing(self, brain_id, chunk_ids, edge_uuids):
        return [], self.triples

    def update_properties(self, uuid, updating, brain_id=None, new_properties=None, properties_to_remove=None):
        self.updates.append(uuid)
        for _tail, predicate, _tip in self.triples:
            if predicate.uuid == uuid:
                predicate.properties.update(new_properties or {})
                predicate.deprecated = bool((new_properties or {}).get("deprecated"))
        return None


def _fact(uuid: str, description: str, chunk_ids: list[str]) -> tuple[Node, Predicate, Node]:
    return (
        Node(uuid=f"{uuid}-tail", labels=["Organization"], name="Acme"),
        Predicate(
            uuid=uuid,
            name="FOUNDED",
            description=description,
            properties={"source_chunk_ids": chunk_ids},
        ),
        Node(uuid=f"{uuid}-tip", labels=["Date"], name="year"),
    )


class VisiblePassageTests(unittest.TestCase):
    def test_unmarked_chunk_is_unchanged(self):
        self.assertEqual(
            visible_passage_body({"source": "note"}, "hello", include_history=False),
            "hello",
        )
        self.assertEqual(
            visible_passage_body(None, "hello", include_history=True),
            "hello",
        )

    def test_current_truth_hides_superseded_chunk(self):
        self.assertIsNone(
            visible_passage_body(
                {"superseded_at": "15/11/2026"},
                "old body",
                include_history=False,
            )
        )

    def test_history_marks_superseded_chunk(self):
        self.assertEqual(
            visible_passage_body(
                {"superseded_at": "15/11/2026"},
                "old body",
                include_history=True,
            ),
            "[superseded] old body",
        )


class SourceRevisionTests(unittest.TestCase):
    def test_missing_key_does_not_touch_the_store(self):
        store = _Store()
        meta = {"title": "note"}
        self.assertEqual(
            prepare_source_revision(
                store,
                brain_id="brain",
                source_text="hello",
                meta_keys=meta,
                source_timestamp=None,
            ),
            "plain",
        )
        self.assertNotIn("source_content_hash", meta)
        self.assertEqual(store.marked, [])

    def test_same_hash_does_not_request_a_new_copy(self):
        digest = source_content_hash("hello")
        current = TextChunk(
            id="c1",
            text="hello",
            metadata={"source_key": "src-1", "source_content_hash": digest},
        )
        store = _Store([current])
        meta = {"source_key": "src-1"}
        self.assertEqual(
            prepare_source_revision(
                store,
                brain_id="brain",
                source_text="hello",
                meta_keys=meta,
                source_timestamp="15/11/2026",
            ),
            "unchanged",
        )
        self.assertEqual(store.marked, [])
        self.assertNotIn("superseded_at", current.metadata)

    def test_new_hash_marks_the_previous_chunk_and_keeps_it(self):
        previous = TextChunk(
            id="c1",
            text="hello",
            metadata={"source_key": "src-1", "source_content_hash": "old"},
        )
        store = _Store([previous])
        meta = {"source_key": "src-1"}
        self.assertEqual(
            prepare_source_revision(
                store,
                brain_id="brain",
                source_text="hello again",
                meta_keys=meta,
                source_timestamp="16/11/2026",
            ),
            "insert",
        )
        self.assertEqual(store.marked, [(["c1"], "16/11/2026")])
        self.assertEqual(previous.metadata["superseded_at"], "16/11/2026")
        self.assertEqual(previous.text, "hello")
        self.assertEqual(meta["source_content_hash"], source_content_hash("hello again"))

    def test_screen_drops_superseded_hits_unless_history(self):
        live = TextChunk(id="live", text="now", metadata={"source_key": "src-1"})
        old = TextChunk(
            id="old",
            text="then",
            metadata={"source_key": "src-1", "superseded_at": "16/11/2026"},
        )
        store = _Store([live, old])
        hits = [("live", 0.1, "now"), ("old", 0.2, "then"), ("missing", 0.3, "untagged")]
        current = screen_passage_hits(store, "brain", hits, include_history=False)
        self.assertEqual([item[0] for item in current], ["live", "missing"])
        history = screen_passage_hits(store, "brain", hits, include_history=True)
        self.assertEqual(history[1], ("old", 0.2, "[superseded] then"))
        self.assertEqual(history[2][2], "untagged")

    def test_same_hash_returns_before_any_fact_retirement(self):
        digest = source_content_hash("hello")
        current = TextChunk(
            id="c1",
            text="hello",
            metadata={"source_key": "web:https://example.com/docs", "source_content_hash": digest},
        )
        graph = _Graph([_fact("founded-1990", "Acme was founded in 1990", ["c1"])])
        self.assertEqual(
            prepare_source_revision(
                _Store([current]),
                brain_id="brain",
                source_text="hello",
                meta_keys={"source_key": "web:https://example.com/docs"},
                source_timestamp="16/11/2026",
                graph=graph,
            ),
            "unchanged",
        )
        self.assertEqual(graph.updates, [])
        self.assertTrue(relationship_is_current(graph.triples[0][1]))

    def test_changed_page_hides_the_old_fact_and_keeps_the_new_one(self):
        previous = TextChunk(
            id="c1",
            text="Acme was founded in 1990",
            metadata={"source_key": "web:https://example.com/docs", "source_content_hash": "old"},
        )
        old_fact = _fact("founded-1990", "Acme was founded in 1990", ["c1"])
        new_fact = _fact("founded-2001", "Acme was founded in 2001", ["c-live"])
        shared = _fact("still-named", "Acme is a company", ["c1", "c-live"])
        graph = _Graph([old_fact, new_fact, shared])
        self.assertEqual(
            prepare_source_revision(
                _Store([previous]),
                brain_id="brain",
                source_text="Acme was founded in 2001",
                meta_keys={"source_key": page_source_key("https://example.com/docs/") or ""},
                source_timestamp="17/11/2026",
                graph=graph,
            ),
            "insert",
        )
        self.assertFalse(relationship_is_current(old_fact[1]))
        self.assertEqual(old_fact[1].properties["invalid_at"], "17/11/2026")
        self.assertTrue(relationship_is_current(new_fact[1]))
        self.assertEqual(new_fact[1].description, "Acme was founded in 2001")
        self.assertTrue(relationship_is_current(shared[1]))
        visible = [
            predicate.description
            for _tail, predicate, _tip in graph.triples
            if relationship_is_current(predicate)
        ]
        self.assertEqual(visible, ["Acme was founded in 2001", "Acme is a company"])
        self.assertNotIn("Acme was founded in 1990", visible)


if __name__ == "__main__":
    unittest.main()

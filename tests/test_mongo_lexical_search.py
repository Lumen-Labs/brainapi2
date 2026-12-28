from __future__ import annotations

from unittest.mock import MagicMock, patch

from src.lib.mongo.client import MongoClient


def _client_with_collections(chunks, observations=None):
    observations = observations or MagicMock()
    observations.find.return_value = []

    def get_collection(name, database="default"):
        if name == "text_chunks":
            return chunks
        if name == "observations":
            return observations
        raise AssertionError(f"unexpected collection {name!r}")

    client = MongoClient.__new__(MongoClient)
    return client, get_collection


def test_mongo_search_star_reads_text_chunks():
    chunks = MagicMock()
    chunks.find.return_value = [
        {
            "id": "c-poetry",
            "text": "transgender poetry reading last Friday",
            "metadata": {},
        }
    ]
    client, get_collection = _client_with_collections(chunks)
    with patch.object(MongoClient, "get_collection", side_effect=get_collection):
        result = client.search("poetry", "kimilocf9c")

    assert [chunk.id for chunk in result.text_chunks] == ["c-poetry"]
    filter_doc = chunks.find.call_args.args[0]
    assert chunks.find.call_args.kwargs["limit"] == 10
    assert "$or" in filter_doc
    assert filter_doc["$or"][0]["text"]["$regex"] == "poetry"


def test_mongo_search_escapes_regex_metacharacters():
    chunks = MagicMock()
    chunks.find.return_value = []
    client, get_collection = _client_with_collections(chunks)
    with patch.object(MongoClient, "get_collection", side_effect=get_collection):
        client.search("attended?", "kimilocf9c", limit=24)

    pattern = chunks.find.call_args.args[0]["$or"][0]["text"]["$regex"]
    assert pattern == r"attended\?"
    assert chunks.find.call_args.kwargs["limit"] == 24


def test_mongo_search_whole_word_wraps_boundaries():
    chunks = MagicMock()
    chunks.find.return_value = []
    client, get_collection = _client_with_collections(chunks)
    with patch.object(MongoClient, "get_collection", side_effect=get_collection):
        client.search("fam", "locomobeatconv26", limit=40, whole_word=True)

    pattern = chunks.find.call_args.args[0]["$or"][0]["text"]["$regex"]
    assert pattern == r"\bfam\b"
    assert chunks.find.call_args.kwargs["limit"] == 40


def test_collect_ilike_skips_duplicate_bodies():
    from types import SimpleNamespace

    from src.core.search.hybrid import collect_ilike_passages

    class _Adapter:
        def search(self, text, brain_id, limit=10, whole_word=False):
            assert whole_word is True
            assert limit >= 80
            body = "Session id: session_9.\ncamping with my fam two weekends ago."
            return SimpleNamespace(
                text_chunks=[
                    SimpleNamespace(id="a1", text=body),
                    SimpleNamespace(id="a2", text=body),
                    SimpleNamespace(id="b1", text="Session id: session_6.\nfriends and fam"),
                ]
            )

    ids, texts = collect_ilike_passages(_Adapter(), "fam", "brain-a", k=10)
    assert ids == ["a1", "b1"]
    assert set(texts) == {"a1", "b1"}

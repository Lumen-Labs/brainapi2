import unittest
from unittest.mock import MagicMock, patch

from src.constants.data import BRAIN_VERSION, TextChunk
from src.constants.embeddings import Vector
from src.lib.embeddings.client_ollama import OllamaEmbeddingsClient, _ollama_embed_host
from src.workers.tasks.ingestion import relationship_persist_status
from src.utils.text_chunking import EMBED_PASSAGE_MAX_CHARS, passage_embed_parts
from src.workers.tasks.ingestion import save_and_embed_source_passages


class PassageEmbedPartsTests(unittest.TestCase):
    def test_short_text_stays_one_part(self):
        parts = passage_embed_parts("hello session")
        self.assertEqual(parts, ["hello session"])

    def test_long_session_never_exceeds_embed_cap(self):
        text = "word " * 20000
        parts = passage_embed_parts(text)
        self.assertGreater(len(parts), 1)
        self.assertTrue(all(len(part) <= EMBED_PASSAGE_MAX_CHARS for part in parts))
        self.assertEqual("".join(parts).replace(" ", ""), text.replace(" ", ""))

    def test_later_parts_keep_session_preamble(self):
        header = (
            "Conversation between Alice and Bob.\n"
            "Session time: 1:56 pm on 8 May, 2023.\n"
            "Session id: session_8.\n\n"
        )
        text = header + ("turn line\n" * 800)
        parts = passage_embed_parts(text)
        self.assertGreater(len(parts), 1)
        self.assertTrue(all("Session id: session_8." in part for part in parts))
        self.assertTrue(all(len(part) <= EMBED_PASSAGE_MAX_CHARS for part in parts))

    def test_token_cap_splits_when_tokenizer_says_so(self):
        with patch(
            "src.core.saving.ingest_cost.count_source_tokens",
            side_effect=lambda text: (8000 if len(text) > 20 else 3, "tiktoken/cl100k_base", False),
        ):
            parts = passage_embed_parts("short enough to look tiny but over the token cap")
        self.assertGreater(len(parts), 1)


class SaveAndEmbedSourcePassagesTests(unittest.TestCase):
    def test_splits_long_source_into_multiple_vectors(self):
        source = ("turn one\n" * 400) + ("turn two\n" * 400)
        saved: list[TextChunk] = []
        embedded: list[str] = []

        def save_chunk(chunk: TextChunk, brain_id: str) -> TextChunk:
            saved.append(chunk)
            return chunk

        def embed_text(text: str) -> Vector:
            embedded.append(text)
            return Vector(id=f"v{len(embedded)}", embeddings=[0.1], metadata={})

        vector_store = MagicMock()
        with patch(
            "src.workers.tasks.ingestion.data_adapter.save_text_chunk",
            side_effect=save_chunk,
        ), patch(
            "src.workers.tasks.ingestion.embeddings_adapter.embed_text",
            side_effect=embed_text,
        ), patch(
            "src.workers.tasks.ingestion.vector_store_adapter",
            vector_store,
        ):
            primary, count, chunk_ids = save_and_embed_source_passages(
                source,
                brain_id="throwaway1",
                meta_keys={"session_id": "s1"},
                source_timestamp="8 May, 2023",
            )

        self.assertGreater(count, 1)
        self.assertEqual(len(saved), count)
        self.assertEqual(len(embedded), count)
        self.assertEqual(len(chunk_ids), count)
        self.assertEqual(primary.id, saved[0].id)
        self.assertEqual(chunk_ids, [chunk.id for chunk in saved])
        self.assertEqual(saved[0].brain_version, BRAIN_VERSION)
        self.assertEqual(saved[0].metadata["session_id"], "s1")
        self.assertEqual(saved[0].metadata["source_timestamp"], "8 May, 2023")
        self.assertEqual(saved[0].metadata["passage_index"], 0)
        self.assertEqual(saved[-1].metadata["passage_count"], count)
        self.assertTrue(all(len(chunk.text) <= EMBED_PASSAGE_MAX_CHARS for chunk in saved))
        self.assertEqual(vector_store.add_vectors.call_count, count)

    def test_reuses_identical_chunk_instead_of_writing_another_copy(self):
        from src.adapters.interfaces.data import SearchResult

        source = "Conversation between Jon and Gina.\nSession id: session_1.\nGina lost her Door Dash job in January."
        existing = TextChunk(
            id="chunk-existing",
            text=source,
            metadata={"session_id": "session_1"},
            brain_version=BRAIN_VERSION,
        )
        saved: list[TextChunk] = []

        def save_chunk(chunk: TextChunk, brain_id: str) -> TextChunk:
            saved.append(chunk)
            return chunk

        search = MagicMock(return_value=SearchResult(text_chunks=[existing], observations=[]))
        vector_store = MagicMock()
        with patch(
            "src.workers.tasks.ingestion.data_adapter.search",
            search,
        ), patch(
            "src.workers.tasks.ingestion.data_adapter.save_text_chunk",
            side_effect=save_chunk,
        ), patch(
            "src.workers.tasks.ingestion.embeddings_adapter.embed_text",
        ) as embed, patch(
            "src.workers.tasks.ingestion.vector_store_adapter",
            vector_store,
        ):
            primary, count, chunk_ids = save_and_embed_source_passages(
                source,
                brain_id="locomobeatconv30",
                meta_keys={"session_id": "session_1"},
            )

        self.assertEqual(primary.id, "chunk-existing")
        self.assertEqual(chunk_ids, ["chunk-existing"])
        self.assertEqual(count, 1)
        self.assertEqual(saved, [])
        embed.assert_not_called()
        vector_store.add_vectors.assert_not_called()
        search.assert_called()


class OllamaEmbedHostTests(unittest.TestCase):
    def test_localhost_maps_to_loopback(self):
        self.assertEqual(_ollama_embed_host("localhost"), "127.0.0.1")
        self.assertEqual(_ollama_embed_host("::1"), "127.0.0.1")
        self.assertEqual(_ollama_embed_host("ollama.internal"), "ollama.internal")

    def test_retries_http_500_then_succeeds(self):
        import requests as requests_mod

        client = OllamaEmbeddingsClient()
        fail = MagicMock()
        err = requests_mod.HTTPError("500 Server Error")
        err.response = MagicMock(status_code=500)
        fail.raise_for_status.side_effect = err
        ok = MagicMock()
        ok.raise_for_status.return_value = None
        ok.json.return_value = {"embedding": [0.1, 0.2]}
        with patch(
            "src.lib.embeddings.client_ollama.requests.post",
            side_effect=[fail, ok],
        ), patch("src.lib.embeddings.client_ollama.time.sleep"):
            vector = client.embed_text("hello")
        self.assertEqual(vector, [0.1, 0.2])


class RelationshipPersistStatusTests(unittest.TestCase):
    def test_partial_does_not_abort(self):
        self.assertIsNone(relationship_persist_status(0, 100))
        self.assertEqual(relationship_persist_status(28, 2000), "partial_failed")
        self.assertEqual(relationship_persist_status(10, 10), "failed")


if __name__ == "__main__":
    unittest.main()

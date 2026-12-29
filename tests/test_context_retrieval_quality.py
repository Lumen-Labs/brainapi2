# pylint: disable=missing-module-docstring,missing-class-docstring
# pylint: disable=missing-function-docstring,import-outside-toplevel
# pylint: disable=protected-access,wrong-import-position,unused-argument
# pylint: disable=too-many-positional-arguments,duplicate-code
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
    "POSTGRES_HOST": "localhost",
    "POSTGRES_PORT": "5432",
    "POSTGRES_USERNAME": "postgres",
    "POSTGRES_PASSWORD": "postgres",
}
for key, value in ENV_DEFAULTS.items():
    os.environ.setdefault(key, value)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.constants.data import TextChunk
from src.constants.embeddings import Vector
from src.core.saving.chunk_context import stamp_ingest_chunk_metadata
from src.core.search.context_passages import (
    apply_conditional_section_cap,
    citation_boost_ids,
    collect_neighbor_hits,
    definition_boost_ids,
    extract_citation_ids,
    extract_definition_term,
    finalize_context_pool,
    merge_precut_pool,
    minimum_should_match,
    prepare_context_bm25_query,
    text_has_citation,
    text_opens_definition,
)
from src.lib.postgresql import data as pgdata


FAA_QUERY = "What must a pilot in command do before beginning a flight?"
GRANTS_QUERY = (
    "What counts as 'equipment' under the 2024 Uniform Guidance revision?"
)
OSHA_QUERY = (
    "What is OSHA's general requirement for eyewash where corrosive "
    "materials are used?"
)


def _chunk(chunk_id, text, metadata=None):
    return TextChunk(id=chunk_id, text=text, metadata=metadata)


class ContextBm25QueryTests(unittest.TestCase):
    def test_natural_language_query_drops_stopwords_and_keeps_content(self):
        prepared = prepare_context_bm25_query(FAA_QUERY)
        tokens = prepared.split()
        self.assertEqual(tokens, ["pilot", "command", "beginning", "flight"])
        self.assertNotIn("must", tokens)
        self.assertNotIn("what", tokens)
        self.assertGreaterEqual(minimum_should_match(len(tokens)), 2)

    def test_osha_query_keeps_eyewash_without_requiring_every_word(self):
        prepared = prepare_context_bm25_query(OSHA_QUERY)
        tokens = prepared.split()
        self.assertIn("eyewash", tokens)
        self.assertIn("corrosive", tokens)
        self.assertIn("materials", tokens)
        self.assertEqual(minimum_should_match(len(tokens)), 2)

    def test_english_default_bm25_sql_stays_and(self):
        sql = pgdata._bm25_sql("english", "search_tsv", "search_len")
        self.assertIn("plainto_tsquery('english'", sql)
        self.assertNotIn("WHERE TRUE", sql)
        self.assertNotIn("HAVING COUNT(DISTINCT d.lexeme)", sql)

    def test_context_or_bm25_sql_uses_minimum_should_match(self):
        sql = pgdata._bm25_sql(
            "english",
            "search_tsv",
            "search_len",
            query_match="or",
            min_should_match=2,
        )
        self.assertNotIn("plainto_tsquery", sql)
        self.assertIn("WHERE TRUE", sql)
        self.assertIn("HAVING COUNT(DISTINCT d.lexeme) >= 2", sql)
        self.assertIn("idf", sql)

    def test_retrieve_passages_sends_or_msm_to_bm25(self):
        from src.services.api.controllers import retrieve as retrieve_mod

        mock_embeddings = MagicMock()
        mock_embeddings.embed_text.return_value = Vector(
            id="q", embeddings=[0.1], metadata={}
        )
        mock_vs = MagicMock()
        mock_vs.search_data.return_value = []
        gold = _chunk(
            "faaaviati-0091",
            "### § 91.103 Preflight action.\n"
            "Each pilot in command shall, before beginning a flight, "
            "become familiar with all available information.",
        )
        mock_data = MagicMock()
        mock_data.search_bm25.return_value = [(gold, 4.2)]
        mock_data.get_text_chunks_by_ids.return_value = ([gold], [])
        mock_data.get_text_chunks.return_value = ([], 0)

        with (
            patch.object(retrieve_mod, "embeddings_adapter", mock_embeddings),
            patch.object(retrieve_mod, "vector_search", mock_vs),
            patch.object(retrieve_mod, "data_adapter", mock_data),
            patch.object(retrieve_mod.config, "search_enabled", True),
            patch.object(retrieve_mod.config, "context_passage_mode", "hybrid"),
        ):
            hits = retrieve_mod._retrieve_passages(
                FAA_QUERY, "faa-aviation", limit=8
            )

        kwargs = mock_data.search_bm25.call_args.kwargs
        args = mock_data.search_bm25.call_args.args
        query = args[0] if args else kwargs.get("text")
        self.assertEqual(query, "pilot command beginning flight")
        self.assertEqual(kwargs.get("query_match"), "or")
        self.assertEqual(kwargs.get("min_should_match"), 2)
        self.assertEqual(hits[0][0], "faaaviati-0091")


class ContextFusionWiringTests(unittest.TestCase):
    def test_context_path_passes_configured_cc_fusion_and_scores(self):
        from src.services.api.controllers import retrieve as retrieve_mod

        mock_embeddings = MagicMock()
        mock_embeddings.embed_text.return_value = Vector(
            id="q", embeddings=[0.1], metadata={}
        )
        mock_vs = MagicMock()
        mock_vs.search_data.return_value = [
            Vector(id="d", metadata={"resource_id": "dense-1"}, distance=0.2)
        ]
        bm25_chunk = _chunk("bm25-1", "bm25 hit about corrosive materials")
        mock_data = MagicMock()
        mock_data.search_bm25.return_value = [(bm25_chunk, 5.0)]
        mock_data.get_text_chunks_by_ids.return_value = (
            [_chunk("dense-1", "dense body")],
            [],
        )
        mock_data.get_text_chunks.return_value = ([], 0)
        captured = {}

        def _capture_fuse(dense_ids, lexical_ids, **kwargs):
            captured["dense_ids"] = list(dense_ids)
            captured["lexical_ids"] = list(lexical_ids)
            captured.update(kwargs)
            return [("bm25-1", 0.9), ("dense-1", 0.4)]

        with (
            patch.object(retrieve_mod, "embeddings_adapter", mock_embeddings),
            patch.object(retrieve_mod, "vector_search", mock_vs),
            patch.object(retrieve_mod, "data_adapter", mock_data),
            patch.object(retrieve_mod.config, "search_enabled", True),
            patch.object(retrieve_mod.config, "context_passage_mode", "hybrid"),
            patch.object(retrieve_mod.config, "search_fusion", "cc"),
            patch.object(retrieve_mod.config, "search_fusion_alpha", 0.7),
            patch.object(retrieve_mod, "fuse_passage_lists", side_effect=_capture_fuse),
        ):
            hits = retrieve_mod._retrieve_passages(
                OSHA_QUERY, "osha-workplace-safety", limit=8
            )

        self.assertEqual(captured.get("fusion"), "cc")
        self.assertEqual(captured.get("alpha"), 0.7)
        self.assertIn("dense-1", captured.get("dense_similarities") or {})
        self.assertAlmostEqual(
            captured["dense_similarities"]["dense-1"], 0.8
        )
        self.assertEqual(captured.get("bm25_scores"), {"bm25-1": 5.0})
        self.assertEqual([item[0] for item in hits], ["bm25-1", "dense-1"])


class CitationBoundaryTests(unittest.TestCase):
    def test_dotted_citation_does_not_match_longer_identifier(self):
        self.assertTrue(text_has_citation("See § 91.103 Preflight action.", "91.103"))
        self.assertFalse(
            text_has_citation("See § 91.1031 applicability.", "91.103")
        )
        self.assertTrue(
            text_has_citation("1910.151(c) medical services.", "1910.151(c)")
        )
        self.assertFalse(
            text_has_citation("1910.1510 unrelated.", "1910.151")
        )

    def test_extracts_section_identifiers_from_queries(self):
        self.assertEqual(extract_citation_ids("What does § 91.103 require?"), ["91.103"])
        self.assertEqual(
            extract_citation_ids("Explain 1910.151(c) eyewash rules"),
            ["1910.151(c)"],
        )

    def test_citation_extract_stays_linear_on_repeated_section_marks(self):
        noisy = ("§" * 4000) + " 91.103"
        self.assertEqual(extract_citation_ids(noisy), ["91.103"])
        self.assertEqual(extract_citation_ids("§" * 4000), [])

    def test_heading_match_ranks_ahead_of_body_and_ignores_collision(self):
        texts = {
            "subpart-k": "### § 91.1031 Applicability.\nThis subpart applies.",
            "body": "The rule in 91.103 is discussed later in this note.",
            "gold": "### § 91.103 Preflight action.\nEach pilot in command...",
        }
        boosted = citation_boost_ids("What does § 91.103 require?", texts)
        self.assertEqual(boosted[0], "gold")
        self.assertIn("body", boosted)
        self.assertNotIn("subpart-k", boosted)

    def test_retrieve_boosts_boundary_safe_citation_into_top_hits(self):
        from src.services.api.controllers import retrieve as retrieve_mod

        mock_embeddings = MagicMock()
        mock_embeddings.embed_text.return_value = Vector(
            id="q", embeddings=[0.1], metadata={}
        )
        mock_vs = MagicMock()
        mock_vs.search_data.return_value = [
            Vector(
                id="d",
                metadata={"resource_id": "subpart-k"},
                distance=0.1,
            )
        ]
        collision = _chunk(
            "subpart-k",
            "### § 91.1031 Applicability.\nThis subpart applies to fractional.",
        )
        gold = _chunk(
            "faaaviati-0091",
            "### § 91.103 Preflight action.\nEach pilot in command shall.",
        )
        mock_data = MagicMock()
        mock_data.search_bm25.return_value = [(collision, 3.0)]
        mock_data.get_text_chunks_by_ids.return_value = ([collision], [])

        def _lookup(*_args, **kwargs):
            query_text = kwargs.get("query_text")
            if query_text and "91.103" in str(query_text):
                return [collision, gold], 2
            return [], 0

        mock_data.get_text_chunks.side_effect = _lookup

        with (
            patch.object(retrieve_mod, "embeddings_adapter", mock_embeddings),
            patch.object(retrieve_mod, "vector_search", mock_vs),
            patch.object(retrieve_mod, "data_adapter", mock_data),
            patch.object(retrieve_mod.config, "search_enabled", True),
            patch.object(retrieve_mod.config, "context_passage_mode", "hybrid"),
        ):
            hits = retrieve_mod._retrieve_passages(
                "What does § 91.103 require before flight?",
                "faa-aviation",
                limit=8,
            )

        ids = [item[0] for item in hits]
        self.assertEqual(ids[0], "faaaviati-0091")
        self.assertIn("subpart-k", ids)


class DefinitionBoostTests(unittest.TestCase):
    def test_extracts_quoted_equipment_term(self):
        self.assertEqual(extract_definition_term(GRANTS_QUERY), "equipment")
        self.assertEqual(
            extract_definition_term("definition of equipment"),
            "equipment",
        )
        self.assertEqual(extract_definition_term("define equipment"), "equipment")

    def test_boosts_entry_that_opens_with_term_means(self):
        texts = {
            "federalgr-0014": "### § 200.1 Definitions.\nContract means a legal instrument.",
            "federalgr-0015": (
                "Equipment means tangible personal property "
                "(including information technology systems) having a useful life "
                "of more than one year and a per-unit acquisition cost."
            ),
            "noppappg": "NSF PAPPG policy passages about equipment purchases.",
        }
        self.assertTrue(
            text_opens_definition(texts["federalgr-0015"], "equipment")
        )
        self.assertFalse(
            text_opens_definition(texts["federalgr-0014"], "equipment")
        )
        boosted = definition_boost_ids(GRANTS_QUERY, texts)
        self.assertEqual(boosted, ["federalgr-0015"])

    def test_retrieve_boosts_definition_continuation_chunk(self):
        from src.services.api.controllers import retrieve as retrieve_mod

        mock_embeddings = MagicMock()
        mock_embeddings.embed_text.return_value = Vector(
            id="q", embeddings=[0.1], metadata={}
        )
        mock_vs = MagicMock()
        mock_vs.search_data.return_value = [
            Vector(
                id="d",
                metadata={"resource_id": "federalgr-0014"},
                distance=0.15,
            )
        ]
        start = _chunk(
            "federalgr-0014",
            "### § 200.1 Definitions.\nContract means a legal instrument.",
        )
        gold = _chunk(
            "federalgr-0015",
            "Equipment means tangible personal property having a useful life.",
        )
        mock_data = MagicMock()
        mock_data.search_bm25.return_value = [(start, 2.5)]
        mock_data.get_text_chunks_by_ids.return_value = ([start], [])

        def _lookup(*_args, **kwargs):
            query_text = kwargs.get("query_text")
            if query_text and "equipment" in str(query_text).lower():
                return [gold], 1
            return [], 0

        mock_data.get_text_chunks.side_effect = _lookup

        with (
            patch.object(retrieve_mod, "embeddings_adapter", mock_embeddings),
            patch.object(retrieve_mod, "vector_search", mock_vs),
            patch.object(retrieve_mod, "data_adapter", mock_data),
            patch.object(retrieve_mod.config, "search_enabled", True),
            patch.object(retrieve_mod.config, "context_passage_mode", "hybrid"),
        ):
            hits = retrieve_mod._retrieve_passages(
                GRANTS_QUERY, "federal-grants", limit=8
            )

        ids = [item[0] for item in hits]
        self.assertEqual(ids[0], "federalgr-0015")
        self.assertIn("federalgr-0014", ids)


class SectionDiversityCapTests(unittest.TestCase):
    def test_clean_pool_keeps_original_order(self):
        ranked = [f"c{i}" for i in range(8)]
        texts = {cid: f"### § 61.{i} Unique section {i}." for i, cid in enumerate(ranked)}
        metadata = {
            cid: {"source_file": "faa.md", "section_heading": f"§ 61.{i}"}
            for i, cid in enumerate(ranked)
        }
        capped = apply_conditional_section_cap(ranked, texts, metadata, cut=8, cap=3)
        self.assertEqual(capped, ranked)

    def test_redundant_section_is_capped_only_when_top_cut_repeats(self):
        ranked = [
            "a1",
            "a2",
            "a3",
            "a4",
            "b1",
            "c1",
            "d1",
            "e1",
            "gold",
        ]
        texts = {}
        metadata = {}
        for cid in ranked[:4]:
            texts[cid] = "### § 61.23 Medical certificates.\nPart 61 body."
            metadata[cid] = {
                "source_file": "faa.md",
                "section_heading": "§ 61.23 Medical certificates.",
            }
        for cid, heading in (
            ("b1", "§ 61.3"),
            ("c1", "§ 61.5"),
            ("d1", "§ 61.7"),
            ("e1", "§ 91.1031"),
            ("gold", "§ 91.103"),
        ):
            texts[cid] = f"### {heading} heading.\nbody"
            metadata[cid] = {"source_file": "faa.md", "section_heading": heading}
        capped = apply_conditional_section_cap(ranked, texts, metadata, cut=8, cap=3)
        self.assertEqual(capped[:3], ["a1", "a2", "a3"])
        self.assertNotIn("a4", capped[:8])
        self.assertIn("gold", capped[:8])
        self.assertEqual(capped[-1], "a4")

    def test_finalize_pool_keeps_boosts_when_ranked_list_is_full(self):
        ranked = [f"hit-{i}" for i in range(24)]
        texts = {cid: f"body {cid}" for cid in ranked}
        texts["gold"] = "Equipment means tangible personal property."
        metadata = {cid: {"source_file": "ug.md"} for cid in ranked}
        metadata["gold"] = {"source_file": "ug.md"}
        pool = merge_precut_pool(ranked, [["gold"]], pool_k=24)
        self.assertIn("gold", pool)
        self.assertEqual(len(pool), 24)
        self.assertNotIn("hit-23", pool)
        selected = finalize_context_pool(
            ["gold"] + ranked,
            texts,
            metadata,
            None,
            limit=8,
            pool_k=24,
        )
        self.assertEqual(selected[0], "gold")
        self.assertEqual(len(selected), 8)


class NeighborExpansionTests(unittest.TestCase):
    def test_missing_chunk_index_is_a_safe_noop(self):
        adapter = MagicMock()
        adapter.get_text_chunks.return_value = (
            [_chunk("n1", "neighbor", {"source_key": "ug", "chunk_index": 1})],
            1,
        )
        added = collect_neighbor_hits(
            adapter,
            "federal-grants",
            ["federalgr-0014"],
            texts_by_id={"federalgr-0014": "### § 200.1 Definitions."},
            metadata_by_id={"federalgr-0014": {"source_file": "ug.md"}},
            scores={"federalgr-0014": 0.9},
        )
        self.assertEqual(added, [])
        adapter.get_text_chunks.assert_not_called()

    def test_pulls_adjacent_continuation_chunk_in_same_section(self):
        hit = _chunk(
            "federalgr-0014",
            "### § 200.1 Definitions.\nContract means a legal instrument.",
            {
                "source_key": "uniform-guidance",
                "chunk_index": 14,
                "section_heading": "### § 200.1 Definitions.",
            },
        )
        neighbor = _chunk(
            "federalgr-0015",
            "Equipment means tangible personal property having a useful life.",
            {
                "source_key": "uniform-guidance",
                "chunk_index": 15,
                "section_heading": "### § 200.1 Definitions.",
            },
        )
        far = _chunk(
            "federalgr-0017",
            "### § 200.2 Something else.",
            {
                "source_key": "uniform-guidance",
                "chunk_index": 17,
                "section_heading": "### § 200.2 Something else.",
            },
        )
        adapter = MagicMock()
        adapter.get_text_chunks.return_value = ([hit, neighbor, far], 3)
        texts = {hit.id: hit.text}
        metadata = {hit.id: hit.metadata}
        added = collect_neighbor_hits(
            adapter,
            "federal-grants",
            [hit.id],
            texts_by_id=texts,
            metadata_by_id=metadata,
            scores={hit.id: 0.8},
        )
        self.assertEqual(added, ["federalgr-0015"])
        self.assertNotIn("federalgr-0017", added)

    def test_retrieve_adds_neighbor_when_metadata_is_present(self):
        from src.services.api.controllers import retrieve as retrieve_mod

        mock_embeddings = MagicMock()
        mock_embeddings.embed_text.return_value = Vector(
            id="q", embeddings=[0.1], metadata={}
        )
        mock_vs = MagicMock()
        mock_vs.search_data.return_value = [
            Vector(
                id="d",
                metadata={"resource_id": "federalgr-0014"},
                distance=0.2,
            )
        ]
        hit = _chunk(
            "federalgr-0014",
            "### § 200.1 Definitions.\nContract means a legal instrument.",
            {
                "source_key": "uniform-guidance",
                "chunk_index": 14,
                "section_heading": "### § 200.1 Definitions.",
            },
        )
        neighbor = _chunk(
            "federalgr-0015",
            "Equipment means tangible personal property having a useful life.",
            {
                "source_key": "uniform-guidance",
                "chunk_index": 15,
                "section_heading": "### § 200.1 Definitions.",
            },
        )
        mock_data = MagicMock()
        mock_data.search_bm25.return_value = []
        mock_data.get_text_chunks_by_ids.return_value = ([hit], [])

        def _lookup(*_args, **kwargs):
            metadata_eq = kwargs.get("metadata_eq") or {}
            if metadata_eq.get("document_key") == "uniform-guidance" or (
                metadata_eq.get("source_key") == "uniform-guidance"
            ):
                return [hit, neighbor], 2
            return [], 0

        mock_data.get_text_chunks.side_effect = _lookup

        with (
            patch.object(retrieve_mod, "embeddings_adapter", mock_embeddings),
            patch.object(retrieve_mod, "vector_search", mock_vs),
            patch.object(retrieve_mod, "data_adapter", mock_data),
            patch.object(retrieve_mod.config, "search_enabled", True),
            patch.object(retrieve_mod.config, "context_passage_mode", "hybrid"),
        ):
            hits = retrieve_mod._retrieve_passages(
                "Uniform Guidance definitions overview",
                "federal-grants",
                limit=8,
            )

        ids = [item[0] for item in hits]
        self.assertIn("federalgr-0014", ids)
        self.assertIn("federalgr-0015", ids)


class IngestHeadingCarryTests(unittest.TestCase):
    def test_continuation_chunk_inherits_previous_section_heading(self):
        previous = SimpleNamespace(
            text="### § 200.1 Definitions.\nContract means a legal instrument.",
            metadata={
                "source_key": "uniform-guidance",
                "chunk_index": 14,
                "section_heading": "### § 200.1 Definitions.",
            },
        )

        def _lookup(source_key, chunk_index):
            if source_key == "uniform-guidance" and chunk_index == 14:
                return previous
            return None

        stamped = stamp_ingest_chunk_metadata(
            "Equipment means tangible personal property having a useful life.",
            {"source_key": "uniform-guidance", "chunk_index": 15},
            lookup_previous=_lookup,
        )
        self.assertEqual(stamped["section_heading"], "### § 200.1 Definitions.")
        self.assertEqual(stamped["chunk_index"], 15)
        self.assertEqual(stamped["source_key"], "uniform-guidance")

    def test_chunk_without_index_does_not_invent_neighbor_metadata(self):
        stamped = stamp_ingest_chunk_metadata(
            "Equipment means tangible personal property.",
            {"source_file": "ug.md"},
        )
        self.assertNotIn("chunk_index", stamped)
        self.assertNotIn("section_heading", stamped)


if __name__ == "__main__":
    unittest.main()

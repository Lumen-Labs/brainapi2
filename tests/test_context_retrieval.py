import asyncio
import os
import sys
import types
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

from src.constants.embeddings import Vector
from src.constants.data import TextChunk
from src.constants.kg import Node, Predicate
from src.core.search.entity_info import EventSynergyRetriever
from src.services.api.constants.requests import GetContextRequestBody
from src.utils.nlp.ner import ExtractElementsResponse


def _node(uuid: str, name: str, *, happened_at: str | None = None, labels=None):
    return Node(
        uuid=uuid,
        name=name,
        labels=labels or ["PERSON"],
        description=f"desc-{name}",
        happened_at=happened_at,
    )


def _pred(uuid: str, name: str):
    return Predicate(uuid=uuid, name=name, description=f"desc-{name}")


class CollectQueryVariantsTests(unittest.TestCase):
    def test_opinion_question_stays_one_search(self):
        from src.services.api.controllers import retrieve as retrieve_mod

        question = "What is EP Signal's view on business strategy?"
        elements = ExtractElementsResponse(
            tokens=[
                {"text": "EP"},
                {"text": "Signal"},
                {"text": "view"},
                {"text": "business"},
                {"text": "strategy"},
            ],
            noun_chunks=["EP Signal", "business strategy", "EP Signal's view"],
        )
        self.assertEqual(
            retrieve_mod._collect_query_variants(question, elements),
            [question],
        )

    def test_includes_noun_chunks_deduped_and_capped(self):
        from src.services.api.controllers import retrieve as retrieve_mod

        elements = ExtractElementsResponse(
            tokens=[{"text": "Alice", "lemma": "Alice", "pos": "PROPN"}],
            noun_chunks=[
                "closest friend",
                "Alice",
                "charity event",
                "weekend trip",
                "old school",
                "extra chunk",
                "another one",
            ],
        )
        variants = retrieve_mod._collect_query_variants(
            "What did Alice do with her closest friend?", elements
        )
        self.assertEqual(variants[0], "What did Alice do with her closest friend?")
        self.assertIn("Alice", variants)
        self.assertIn("closest friend", variants)
        self.assertIn("charity event", variants)
        noun_chunks_included = [
            chunk
            for chunk in elements.noun_chunks
            if chunk in variants and chunk != "Alice"
        ]
        self.assertLessEqual(
            len(noun_chunks_included), retrieve_mod._MAX_NOUN_CHUNKS
        )
        self.assertTrue(
            any("friend" in v.lower() for v in variants[1:]),
            "enumeration decomposition should add relation-focused subqueries",
        )

    def test_passage_queries_keep_restriction_focus_terms(self):
        from src.services.api.controllers import retrieve as retrieve_mod

        question = "What activity did Caroline used to do with her dad?"
        variants = retrieve_mod._collect_query_variants(
            question,
            ExtractElementsResponse(tokens=[], noun_chunks=["closest friend", "weekend trip"]),
        )
        queries = retrieve_mod._passage_search_queries(question, variants)
        self.assertEqual(queries[0], question)
        lowered = [q.lower() for q in queries]
        self.assertIn("dad", lowered)
        self.assertNotIn("horseback", lowered)
        dad_at = lowered.index("dad")
        friend_at = lowered.index("closest friend") if "closest friend" in lowered else 99
        self.assertLess(dad_at, friend_at)
        self.assertNotIn("used", lowered)

    def test_ordering_questions_force_early_and_late_queries(self):
        from src.services.api.controllers import retrieve as retrieve_mod

        question = (
            "How did my discussions about integrating translation services "
            "progress in order? Mention ONLY ten items."
        )
        queries = retrieve_mod._passage_search_queries(question, [])
        lowered = [q.lower() for q in queries]
        self.assertTrue(any("early in the conversation" in q for q in lowered))
        self.assertTrue(any("end of the conversation" in q for q in lowered))
        self.assertGreaterEqual(len(retrieve_mod._ordering_aspect_queries(question)), 3)

    def test_pin_focus_term_passages_fronts_matching_hit(self):
        from src.services.api.controllers import retrieve as retrieve_mod

        ranked = [
            ("a", 0.1, "session_6 dad-free chat"),
            ("b", 0.2, "session_13 riding with my dad"),
        ]
        focus_hits = {
            "dad": [
                ("b", 0.4, "session_13 riding with my dad"),
                ("c", 0.5, "unrelated"),
            ]
        }
        pinned = retrieve_mod._pin_focus_term_passages(ranked, focus_hits)
        self.assertEqual(pinned[0][0], "b")
        self.assertEqual([hit[0] for hit in pinned], ["b", "a"])

    def test_keep_focus_containing_passages_drops_unrelated(self):
        from src.services.api.controllers import retrieve as retrieve_mod

        ranked = [
            ("b", 0.2, "session_13 riding with my dad"),
            ("a", 0.1, "session_6 weekend trip"),
        ]
        kept = retrieve_mod._keep_focus_containing_passages(
            ranked, ["dad"]
        )
        self.assertEqual([hit[0] for hit in kept], ["b"])

    def test_pack_restriction_complete_passages_fronts_all_term_hit(self):
        from src.services.api.controllers import retrieve as retrieve_mod

        ranked = [
            ("earrings", 0.1, "She bought gold earrings at the mall"),
            ("party", 0.2, "children at a family birthday party"),
            ("workshop", 0.3, "hosted a workshop to help children learn"),
        ]
        packed = retrieve_mod._pack_restriction_complete_passages(
            ranked, ["children", "help"]
        )
        self.assertEqual(packed[0][0], "workshop")
        self.assertEqual(packed[1][0], "party")
        self.assertEqual(packed[2][0], "earrings")

    def test_trim_reader_memory_drops_historical_then_extra_passages(self):
        from src.services.api.controllers import retrieve as retrieve_mod

        first = "session time: 2023/05/24.\nI bought a yellow dress."
        extra = "session time: 2023/05/26.\n" + ("unrelated hobbies. " * 400)
        historical = "older session copy. " * 400
        kept_passages, kept_hist, kept_ids, kept_facts = (
            retrieve_mod._trim_reader_memory(
                topic_block=["[topic] gifts"],
                text_lines=["User | MADE | Birthday"],
                source_passages=[first, extra],
                historical_context=[historical],
                historical_ids=["h1"],
                budget=80,
            )
        )
        self.assertEqual(kept_passages, [first])
        self.assertEqual(kept_hist, [])
        self.assertEqual(kept_ids, [])
        self.assertEqual(kept_facts, ["User | MADE | Birthday"])

    def test_trim_reader_memory_clips_oversized_first_passage(self):
        from src.services.api.controllers import retrieve as retrieve_mod

        huge = "session time: 2023/05/24.\n" + ("yellow dress details. " * 2000)
        kept_passages, kept_hist, kept_ids, kept_facts = (
            retrieve_mod._trim_reader_memory(
                topic_block=[],
                text_lines=[],
                source_passages=[huge, "later note"],
                historical_context=["hist"],
                historical_ids=["h1"],
                budget=80,
            )
        )
        self.assertEqual(len(kept_passages), 1)
        self.assertLess(len(kept_passages[0]), len(huge))
        self.assertEqual(kept_facts, [])
        used = retrieve_mod._reader_token_count(
            [f"[passage] {kept_passages[0]}"] + kept_hist
        )
        self.assertLessEqual(used, 80)

    def test_clip_keeps_end_needle_inside_token_budget(self):
        from src.services.api.controllers import retrieve as retrieve_mod

        header = "Session time: 6:10 pm on 22 December, 2022.\nSession id: session_2.\n"
        prefix = "We made pizza and shared a tasty meal with family. " * 80
        gold = "I'm off to do some taekwondo!"
        clipped = retrieve_mod._clip_passage_to_budget(
            header + prefix + gold,
            192,
            needles=["taekwondo", "kickboxing", "martial"],
        )
        self.assertIn("taekwondo", clipped.lower())
        self.assertIn("session_2", clipped.lower())
        remainder = (
            "session_2 leftover chunk\n"
            "John (D2:24): We made pizza!\n"
            + ("family chat. " * 80)
            + "John (D2:28): I'm off to do some taekwondo!"
        )
        remainder_clip = retrieve_mod._clip_passage_to_budget(
            remainder,
            192,
            needles=["taekwondo", "kickboxing", "martial"],
        )
        self.assertIn("taekwondo", remainder_clip.lower())
        self.assertIn("session_2", remainder_clip.lower())

    def test_clip_keeps_query_span_not_only_prefix(self):
        from src.services.api.controllers import retrieve as retrieve_mod

        header = "Session time: 2023/05/24.\nSession id: session_9.\n"
        prefix = "weather chat and weekend plans. " * 200
        gold = "Maria dropped off cakes at the homeless shelter."
        clipped = retrieve_mod._clip_passage_to_budget(
            header + prefix + gold,
            80,
            needles=["cakes", "homeless"],
        )
        self.assertIn("cakes", clipped.lower())
        self.assertIn("session time", clipped.lower())
        used = retrieve_mod._reader_token_count([clipped])
        self.assertLessEqual(used, 80)

    def test_clip_keeps_multiple_query_hits_not_only_median(self):
        from src.services.api.controllers import retrieve as retrieve_mod

        header = "Session time: 2023/05/24.\nSession id: session_9.\n"
        first = "John collects sneakers. "
        mid = "weather chat and weekend plans. " * 200
        second = "John collects jerseys."
        clipped = retrieve_mod._clip_passage_to_budget(
            header + first + mid + second,
            90,
            needles=["collects", "sneakers", "jerseys", "john"],
        )
        self.assertIn("sneakers", clipped.lower())
        self.assertIn("jerseys", clipped.lower())
        self.assertIn("session time", clipped.lower())
        used = retrieve_mod._reader_token_count([clipped])
        self.assertLessEqual(used, 90)

    def test_clip_keeps_favorite_albums_with_longer_hobby_phrase(self):
        from src.services.api.controllers import retrieve as retrieve_mod

        header = "Session time: 1:00 pm on 5 March, 2023.\nSession id: session_5.\n"
        body = (
            "Calvin: Do you have any hobbies that help you relax?\n"
            + ("car garage chat. " * 80)
            + "Dave: Taking a walk around is a great way to destress.\n"
            + ("park filler. " * 80)
            + "Dave: I immerse myself in concerts or my favorite albums."
        )
        needles = [
            "hobbies that help you relax",
            "favorite albums",
            "hiking",
            "take a walk",
            "concerts",
        ]
        span = retrieve_mod._query_span_from_body(body, needles, 220)
        self.assertIsNotNone(span)
        self.assertIn("favorite albums", span.lower())
        clipped = retrieve_mod._clip_passage_to_budget(
            header + body, 192, needles=needles
        )
        self.assertIn("favorite albums", clipped.lower())
        self.assertIn("session_5", clipped.lower())

    def test_trim_reader_memory_keeps_small_payload(self):
        from src.services.api.controllers import retrieve as retrieve_mod

        passages = ["Session time: 2023/05/24.\nI bought a yellow dress."]
        historical = ["older note"]
        kept_passages, kept_hist, kept_ids, kept_facts = (
            retrieve_mod._trim_reader_memory(
                topic_block=[],
                text_lines=["User | MADE | Birthday"],
                source_passages=passages,
                historical_context=historical,
                historical_ids=["h1"],
                budget=7000,
            )
        )
        self.assertEqual(kept_passages, passages)
        self.assertEqual(kept_hist, historical)
        self.assertEqual(kept_ids, ["h1"])
        self.assertEqual(kept_facts, ["User | MADE | Birthday"])

    def test_trim_reader_memory_clips_facts_after_passages(self):
        from src.services.api.controllers import retrieve as retrieve_mod

        passage = "session time: 2023/05/24.\nI bought a yellow dress."
        huge_facts = ["Scout dump: " + ("entity " * 2000)]
        kept_passages, kept_hist, kept_ids, kept_facts = (
            retrieve_mod._trim_reader_memory(
                topic_block=["[topic] gifts"],
                text_lines=huge_facts,
                source_passages=[passage],
                historical_context=["older note " * 400],
                historical_ids=["h1"],
                budget=80,
            )
        )
        self.assertEqual(kept_passages, [passage])
        self.assertEqual(len(kept_facts), 1)
        self.assertLess(len(kept_facts[0]), len(huge_facts[0]))
        self.assertEqual(kept_hist, [])
        used = retrieve_mod._reader_token_count(
            ["[topic] gifts", f"[passage] {kept_passages[0]}"] + kept_facts
        )
        self.assertLessEqual(used, 80)

    def test_trim_list_question_keeps_more_sessions(self):
        from src.services.api.controllers import retrieve as retrieve_mod

        passages = [
            (
                f"Session time: 2023/0{index}/01.\nSession id: session_{index}.\n"
                + ("padding words. " * 200)
                + f"collects item{index}."
            )
            for index in range(1, 9)
        ]
        list_kept, _, _, _ = retrieve_mod._trim_reader_memory(
            topic_block=[],
            text_lines=[],
            source_passages=passages,
            historical_context=[],
            historical_ids=[],
            budget=400,
            query="What items does John collect?",
        )
        other_kept, _, _, _ = retrieve_mod._trim_reader_memory(
            topic_block=[],
            text_lines=[],
            source_passages=passages,
            historical_context=[],
            historical_ids=[],
            budget=400,
            query="When did Caroline draw a self-portrait?",
        )
        self.assertGreater(len(list_kept), len(other_kept))
        self.assertGreaterEqual(len(list_kept), 4)
        kind_kept, _, _, _ = retrieve_mod._trim_reader_memory(
            topic_block=[],
            text_lines=[],
            source_passages=passages,
            historical_context=[],
            historical_ids=[],
            budget=400,
            query="What kind of flooring is Jon looking for in his dance studio?",
        )
        self.assertGreaterEqual(len(kind_kept), 4)
        used = retrieve_mod._reader_token_count(
            [f"[passage] {body}" for body in list_kept]
        )
        self.assertLessEqual(used, 400)

    def test_pack_restriction_complete_empty_terms_passthrough(self):
        from src.services.api.controllers import retrieve as retrieve_mod

        ranked = [("a", 0.1, "x")]
        self.assertEqual(
            retrieve_mod._pack_restriction_complete_passages(ranked, []),
            ranked,
        )

    def test_hyphenated_self_portrait_stays_a_focus_term(self):
        from src.services.api.controllers import retrieve as retrieve_mod

        terms = retrieve_mod._focus_passage_keep_terms(
            "When did Caroline draw a self-portrait?"
        )
        self.assertIn("self-portrait", terms)
        self.assertNotIn("self", terms)
        ranked = [
            ("adopt", 0.9, "Caroline applied to adoption agencies last week"),
            (
                "portrait",
                0.2,
                "Here's a recent self-portrait I made last week.",
            ),
        ]
        kept = retrieve_mod._keep_focus_containing_passages(ranked, terms)
        self.assertTrue(any("self-portrait" in body for _, _, body in kept))

    def test_question_date_queries_match_locomo_session_time(self):
        from src.services.api.controllers import retrieve as retrieve_mod

        queries = retrieve_mod._question_date_queries(
            "What painting did Melanie show to Caroline on October 13, 2023?"
        )
        self.assertTrue(any("13 October, 2023" in q for q in queries))
        ranked = [
            (
                "july",
                0.1,
                "Session time: 2:31 pm on 17 July, 2023.\nA sunset painting.",
            ),
            (
                "oct",
                0.9,
                "Session time: 10:31 am on 13 October, 2023.\n"
                "A painting inspired by sunsets with a pink sky.",
            ),
        ]
        pinned = retrieve_mod._pin_question_date_passages(
            ranked,
            "What painting did Melanie show to Caroline on October 13, 2023?",
        )
        self.assertEqual(pinned[0][0], "oct")
        pooled = retrieve_mod._date_hits_from_pool(
            {"july": ranked[0][2], "oct": ranked[1][2]},
            {"july": 0.1, "oct": 0.9},
            "What painting did Melanie show to Caroline on October 13, 2023?",
        )
        self.assertEqual([hit[0] for hit in pooled], ["oct"])
        bowling_q = "Which recreational activity was James pursuing on March 16, 2022?"
        bowling_queries = retrieve_mod._question_date_queries(bowling_q)
        self.assertTrue(any("16 March, 2022" in q for q in bowling_queries))
        self.assertTrue(any("17 March, 2022" in q for q in bowling_queries))
        bowling_pool = retrieve_mod._date_hits_from_pool(
            {
                "gaming": (
                    "Session time: 12:00 pm on 16 March, 2022.\n"
                    "Gaming marathon all night."
                ),
                "bowl": (
                    "Session time: 3:47 pm on 17 March, 2022.\n"
                    "Yesterday I went bowling and got 2 strikes."
                ),
                "later": (
                    "Session time: 3:47 pm on 17 March, 2022.\n"
                    "We talked about programming."
                ),
            },
            {"gaming": 0.2, "bowl": 0.9, "later": 0.1},
            bowling_q,
        )
        self.assertEqual([hit[0] for hit in bowling_pool], ["gaming", "bowl"])
        year_q = "Which country were Jolene and her mother visiting in 2010?"
        year_queries = retrieve_mod._question_date_queries(year_q)
        self.assertTrue(any(q == "2010" for q in year_queries))
        self.assertTrue(retrieve_mod._query_looks_like_date("2010"))
        year_pool = retrieve_mod._year_hits_from_pool(
            {
                "rio": "Session time: 2:00 pm on 15 June, 2023.\nTrip to Rio de Janeiro.",
                "france": "Jolene's mother bought the pendant in France in 2010.",
            },
            {"rio": 0.1, "france": 0.9},
            year_q,
        )
        self.assertEqual([hit[0] for hit in year_pool], ["france"])
        season_q = "In what country was Jolene during summer 2022?"
        season_queries = retrieve_mod._question_date_queries(season_q)
        self.assertTrue(any(q == "2022" for q in season_queries))
        self.assertTrue(any(q.lower() == "summer 2022" for q in season_queries))
        self.assertEqual(
            retrieve_mod._question_years(season_q),
            {2022},
        )
        self.assertEqual(
            retrieve_mod._question_years(
                "What kind of project was Jolene working on in the beginning of January 2023?"
            ),
            set(),
        )
        self.assertTrue(retrieve_mod._query_looks_like_date("summer 2022"))
        season_pool = retrieve_mod._season_hits_from_pool(
            {
                "bogota": (
                    "Session time: 4:00 pm on 12 July, 2022.\n"
                    "Jolene was in Bogota last summer."
                ),
                "thai": (
                    "Session time: 2:00 pm on 15 June, 2023.\n"
                    "Meditation retreat in Thailand."
                ),
                "oct": (
                    "Session time: 1:00 pm on 8 October, 2022.\n"
                    "Back at school."
                ),
            },
            {"bogota": 0.2, "thai": 0.9, "oct": 0.1},
            season_q,
        )
        self.assertEqual([hit[0] for hit in season_pool], ["bogota"])
        end_summer = (
            "What significant event happened in Sam's life towards the end of summer 2023?"
        )
        self.assertEqual(
            retrieve_mod._question_season_phase_ym(end_summer),
            {(2023, 8)},
        )
        end_queries = retrieve_mod._question_date_queries(end_summer)
        self.assertTrue(any("august 2023" in q.lower() for q in end_queries))
        end_pool = retrieve_mod._season_hits_from_pool(
            {
                "august": (
                    "Session time: 4:00 pm on 13 August, 2023.\n"
                    "Evan got back from Canada with his partner."
                ),
                "june": (
                    "Session time: 2:00 pm on 15 June, 2023.\n"
                    "Sam went to the ER with gastritis."
                ),
            },
            {"august": 0.2, "june": 0.9},
            end_summer,
        )
        self.assertEqual([hit[0] for hit in end_pool], ["august"])
        month_queries = retrieve_mod._question_date_queries(
            "What major achievement did Joanna accomplish in January 2022?"
        )
        self.assertTrue(any("January 2022" in q for q in month_queries))
        month_pool = retrieve_mod._date_hits_from_pool(
            {
                "jan": "Session time: 2:00 pm on 15 January, 2022.\nFinished the screenplay.",
                "jun": "Session time: 2:00 pm on 10 June, 2022.\nRejection letter.",
            },
            {"jan": 0.8, "jun": 0.1},
            "What major achievement did Joanna accomplish in January 2022?",
        )
        self.assertEqual([hit[0] for hit in month_pool], ["jan"])
        who = retrieve_mod._who_on_date_queries(
            "Who did Maria have dinner with on May 3, 2023?"
        )
        self.assertTrue(any("dinner" in q.lower() for q in who))
        when = retrieve_mod._when_did_person_queries(
            "When did Maria get in a car accident?"
        )
        self.assertTrue(any("maria" in q.lower() and "accident" in q.lower() for q in when))
        holiday = retrieve_mod._when_did_person_queries(
            "Around which US holiday did Maria get into a car accident?"
        )
        self.assertTrue(
            any("maria" in q.lower() and "accident" in q.lower() for q in holiday)
        )
        why = retrieve_mod._when_did_person_queries(
            "Why did Jolene get the new plant on 30 August, 2023?"
        )
        self.assertTrue(
            any("jolene" in q.lower() and "plant" in q.lower() for q in why)
        )
        self.assertFalse(any("august" in q.lower() for q in why))
        when_person = retrieve_mod._when_did_person_queries(
            "When Evan did meet his future wife?"
        )
        self.assertTrue(
            any("evan" in q.lower() and "meet" in q.lower() for q in when_person)
        )
        when_get = retrieve_mod._when_did_person_queries(
            "When Evan get back from a vacation with his SO?"
        )
        self.assertTrue(
            any("evan" in q.lower() and "get back" in q.lower() for q in when_get)
        )
        which_year = retrieve_mod._when_did_person_queries(
            "Which year did Evan start taking care of his health seriously?"
        )
        self.assertTrue(
            any("evan" in q.lower() and "start" in q.lower() for q in which_year)
        )
        mishap = retrieve_mod._when_did_person_queries(
            "When did a mishap occur with Calvin's musical gear and favorite mic?"
        )
        self.assertTrue(any("mishap" in q.lower() for q in mishap))
        concert = retrieve_mod._when_did_person_queries(
            "When was Calvin's concert in Tokyo?"
        )
        self.assertTrue(
            any("calvin" in q.lower() and "concert" in q.lower() for q in concert)
        )
        planned = retrieve_mod._when_did_person_queries(
            "When did Evan and Sam planned a trip to the beach together?"
        )
        self.assertTrue(
            any("planned" in q.lower() and "beach" in q.lower() for q in planned)
        )
        lost_job = retrieve_mod._when_did_person_queries(
            "When Jon has lost his job as a banker?"
        )
        self.assertTrue(
            any("jon" in q.lower() and "lost" in q.lower() for q in lost_job)
        )
        in_paris = retrieve_mod._when_did_person_queries(
            "When was Jon in Paris?"
        )
        self.assertTrue(
            any("jon" in q.lower() and "paris" in q.lower() for q in in_paris)
        )
        in_er = retrieve_mod._when_did_person_queries(
            "When was Sam in the ER?"
        )
        self.assertTrue(
            any("sam" in q.lower() and "er" in q.lower() for q in in_er)
        )
        tart = retrieve_mod._when_did_person_queries(
            "When did Joanna make a chocolate tart with raspberries?"
        )
        self.assertTrue(any("chocolate tart" in q.lower() for q in tart))
        intl = retrieve_mod._when_did_person_queries(
            "When did Nate win an international tournament?"
        )
        self.assertTrue(any("international tournament" in q.lower() for q in intl))
        will_job = retrieve_mod._when_did_person_queries(
            "When will John start his new job?"
        )
        self.assertTrue(
            any("john" in q.lower() and "job" in q.lower() for q in will_job)
        )
        going = retrieve_mod._when_did_person_queries(
            "When is Andrew going to go hiking with Audrey?"
        )
        self.assertTrue(
            any("andrew" in q.lower() and "hiking" in q.lower() for q in going)
        )
        self.assertTrue(any("musical gear" in q.lower() or "favorite mic" in q.lower() for q in mishap))
        portrait = retrieve_mod._hyphen_compound_queries(
            "When did Caroline draw a self-portrait?"
        )
        self.assertTrue(any("self-portrait" in q.lower() for q in portrait))
        seeds = retrieve_mod._event_focus_seed_terms(
            "When did Caroline draw a self-portrait?"
        )
        self.assertTrue(any("self-portrait" in t.lower() for t in seeds))
        self.assertFalse(any(t.lower() == "self" for t in seeds))
        paris_focus = retrieve_mod._event_focus_seed_terms(
            "When was Jon in Paris?"
        )
        self.assertIn("paris", paris_focus)
        self.assertNotIn("jon", paris_focus)
        cute = retrieve_mod._suggest_game_queries(
            "What game did Jolene recommend for being calming and cute?"
        )
        self.assertTrue(any("calming" in q.lower() or "cute" in q.lower() for q in cute))
        help_ev = retrieve_mod._events_to_help_queries(
            "What events has Caroline participated in to help children?"
        )
        self.assertTrue(any("help children" in q.lower() for q in help_ev))
        discussed = retrieve_mod._discussed_in_queries(
            "What was discussed in the LGBTQ+ counseling workshop?"
        )
        self.assertTrue(any("workshop" in q.lower() for q in discussed))
        self.assertTrue(any("counseling" in q.lower() for q in discussed))
        plus = retrieve_mod._hyphen_compound_queries(
            "What transgender-specific events has Caroline attended?"
        )
        self.assertTrue(any("transgender-specific" in q.lower() for q in plus))
        lgbtq = retrieve_mod._hyphen_compound_queries(
            "What was discussed in the LGBTQ+ counseling workshop?"
        )
        self.assertTrue(any("lgbtq" in q.lower() for q in lgbtq))
        outdoor = retrieve_mod._activity_with_queries(
            "What outdoor activities has John done with his colleagues?"
        )
        self.assertTrue(
            any("hiking" in q.lower() and "colleagues" in q.lower() for q in outdoor)
        )
        duration = retrieve_mod._how_long_queries(
            "How long has Melanie been practicing art?"
        )
        self.assertTrue(any("melanie" in q.lower() and "since" in q.lower() for q in duration))
        creating = retrieve_mod._how_long_queries(
            "How long has Melanie been creating art?"
        )
        self.assertTrue(any("into art" in q.lower() for q in creating))
        self.assertTrue(any("years now" in q.lower() for q in creating))
        pet_how_long = retrieve_mod._how_long_queries(
            "For how long has Jolene had Seraphim as a pet?"
        )
        self.assertTrue(any("seraphim" in q.lower() for q in pet_how_long))
        enjoy = retrieve_mod._enjoy_with_queries(
            "What does Jolene enjoy doing with her partner after a long day?"
        )
        self.assertTrue(
            any("jolene" in q.lower() and "partner" in q.lower() for q in enjoy)
        )
        forced = retrieve_mod._passage_search_queries(
            "What kind of art does Caroline make?",
            [],
        )
        self.assertTrue(any("art style" in q.lower() for q in forced))
        pool_hits = retrieve_mod._session_hits_from_pool(
            {
                "late": "Session time: 1:00 pm on 9 July, 2023.\nSession id: session_17.",
                "early": "Session time: 7:28 pm on 23 June, 2023.\nSession id: session_13.",
            },
            {"late": 0.1, "early": 0.9},
            {"session_13"},
        )
        self.assertEqual([hit[0] for hit in pool_hits], ["early"])
        labels = retrieve_mod._session_time_labels(
            ["Session time: 7:28 pm on 23 June, 2023.\nSession id: session_13."]
        )
        self.assertEqual(labels.get("session_13"), "23 June, 2023")
        terms = retrieve_mod._event_focus_seed_terms(
            "What outdoor activities has John done with his colleagues?"
        )
        self.assertIn("hiking", terms)
        self.assertIn("mountaineering", terms)
        dropoff = retrieve_mod._what_did_person_queries(
            "What food item did Maria drop off at the homeless shelter?"
        )
        self.assertTrue(
            any("maria" in q.lower() and "drop off" in q.lower() for q in dropoff)
        )
        wallet = retrieve_mod._what_did_person_queries(
            "What did John do that put a strain on his wallet?"
        )
        self.assertTrue(any("strain" in q.lower() and "wallet" in q.lower() for q in wallet))
        kids_week = retrieve_mod._what_did_person_queries(
            "What did John do the week before August 3, 2023 involving his kids?"
        )
        self.assertTrue(any("kids" in q.lower() for q in kids_week))
        self.assertFalse(any("august" in q.lower() for q in kids_week))
        found = retrieve_mod._found_with_queries(
            "What has John mostly found with the metal detector so far?"
        )
        self.assertTrue(any("metal detector" in q.lower() for q in found))
        spot = retrieve_mod._found_with_queries(
            "What did Gina find for her clothing store on 1 February, 2023?"
        )
        self.assertTrue(any("gina" in q.lower() and "find" in q.lower() for q in spot))
        self.assertTrue(any("clothing store" in q.lower() for q in spot))
        has_found = retrieve_mod._what_did_person_queries(
            "What has John mostly found with the metal detector so far?"
        )
        self.assertTrue(any("john" in q.lower() and "found" in q.lower() for q in has_found))
        prized = retrieve_mod._what_did_person_queries(
            "What does Tim have that serves as a reminder of hard work and is his prized possession?"
        )
        self.assertTrue(any("tim" in q.lower() and "reminder" in q.lower() for q in prized))
        received = retrieve_mod._receive_from_queries(
            "What did Joanna receive from her brother that brought back childhood memories?"
        )
        self.assertTrue(any("joanna" in q.lower() and "receive" in q.lower() for q in received))
        self.assertTrue(any("brother" in q.lower() for q in received))
        self.assertFalse(any("childhood" in q.lower() for q in received))
        sparked = retrieve_mod._sparked_interest_queries(
            "What sparked John's interest in improving education and infrastructure in the community?"
        )
        self.assertTrue(any("john" in q.lower() and "interest" in q.lower() for q in sparked))
        currently = retrieve_mod._currently_doing_queries(
            "What is John currently doing as a volunteer in August 2023?"
        )
        self.assertTrue(any("john" in q.lower() and "volunteer" in q.lower() for q in currently))
        self.assertTrue(any("2023" in q for q in currently))
        playing = retrieve_mod._currently_doing_queries(
            "What game is Nate currently playing and recommends to others on November 7, 2022?"
        )
        self.assertTrue(any("nate" in q.lower() and "game" in q.lower() for q in playing))
        news = retrieve_mod._news_shared_queries(
            "What exciting news did Maria share on 16 June, 2023?"
        )
        self.assertTrue(any("maria" in q.lower() and "news" in q.lower() for q in news))
        self.assertTrue(any("16 June, 2023" in q or "June 16, 2023" in q for q in news))
        tart_pool = retrieve_mod._action_hits_from_pool(
            {
                "tart": "Session id: session_8.\nJoanna made a chocolate tart with raspberries.",
                "book": "Session id: session_2.\nJoanna talked about her book.",
            },
            {"tart": 0.2, "book": 0.9},
            "When did Joanna make a chocolate tart with raspberries?",
        )
        self.assertEqual({hit[0] for hit in tart_pool}, {"tart"})
        portrait_pool = retrieve_mod._action_hits_from_pool(
            {
                "may": "Session id: session_2.\nCaroline drew a landscape in May.",
                "aug": "Session id: session_11.\nCaroline drew a self-portrait.",
            },
            {"may": 0.1, "aug": 0.9},
            "When did Caroline draw a self-portrait?",
        )
        self.assertEqual({hit[0] for hit in portrait_pool}, {"aug"})
        self.assertTrue(
            any(
                "self-portrait" in needle
                for needle in retrieve_mod._action_literal_needles(
                    "When did Caroline draw a self-portrait?"
                )
            )
        )
        recently = retrieve_mod._recently_did_queries(
            "What did Jolene recently play that she described to Deb?"
        )
        self.assertTrue(
            any("jolene" in q.lower() and "play" in q.lower() for q in recently)
        )
        self.assertTrue(any("described" in q.lower() for q in recently))
        enjoy = retrieve_mod._recently_did_queries(
            "What did Sam recently start enjoying to clear his head?"
        )
        self.assertTrue(
            any("sam" in q.lower() and "enjoying" in q.lower() for q in enjoy)
        )
        movie = retrieve_mod._recently_did_queries(
            "What movie did Nate recently watch and enjoy on October 6, 2022?"
        )
        self.assertTrue(any("nate" in q.lower() and "movie" in q.lower() for q in movie))
        stripped = retrieve_mod._date_stripped_queries(
            "Who did Maria have dinner with on May 3, 2023?"
        )
        self.assertTrue(
            any("dinner" in q.lower() and "may" not in q.lower() for q in stripped)
        )
        mentioned = retrieve_mod._date_stripped_queries(
            "What new activity did Maria start recently, as mentioned on 3 June, 2023?"
        )
        self.assertTrue(
            any("activity" in q.lower() and "june" not in q.lower() for q in mentioned)
        )
        book_stripped = retrieve_mod._date_stripped_queries(
            "Which book did Jolene read in January 2023?"
        )
        self.assertTrue(
            any(
                "book" in q.lower()
                and "jolene" in q.lower()
                and "january" not in q.lower()
                for q in book_stripped
            )
        )
        summer_stripped = retrieve_mod._date_stripped_queries(
            "In what country was Jolene during summer 2022?"
        )
        self.assertTrue(
            any(
                "country" in q.lower()
                and "jolene" in q.lower()
                and "2022" not in q
                for q in summer_stripped
            )
        )
        france_count = retrieve_mod._how_many_queries(
            "How many times has Jolene been to France?"
        )
        self.assertTrue(any("france" in q.lower() for q in france_count))
        beach_count = retrieve_mod._how_many_queries(
            "How many times has Melanie gone to the beach in 2023?"
        )
        self.assertTrue(any("beach" in q.lower() for q in beach_count))
        games_won = retrieve_mod._how_many_queries(
            "How many games has John mentioned winning?"
        )
        self.assertTrue(any("winning" in q.lower() for q in games_won))
        rejected = retrieve_mod._how_many_queries(
            "How many times has Joanna's scripts been rejected?"
        )
        self.assertTrue(any("rejected" in q.lower() for q in rejected))
        hike_times = retrieve_mod._how_many_queries(
            "How many times did Audrey and Andew plan to hike together?"
        )
        self.assertTrue(any("hike" in q.lower() for q in hike_times))
        show_map = retrieve_mod._show_map_queries(
            "What map does Tim show to his friend John?"
        )
        self.assertTrue(any("map" in q.lower() and "tim" in q.lower() for q in show_map))
        after_read = retrieve_mod._after_reading_queries(
            "What activity did Tim do after reading the stories about the Himalayan trek?"
        )
        self.assertTrue(any("himalayan" in q.lower() or "trek" in q.lower() for q in after_read))
        study = retrieve_mod._study_together_queries(
            "Did John and James study together?"
        )
        self.assertTrue(any("study together" in q.lower() for q in study))
        sparked = retrieve_mod._sparked_interest_queries(
            "What sparked James' passion for gaming when he was a kid?"
        )
        self.assertTrue(any("gaming" in q.lower() for q in sparked))
        dealing = retrieve_mod._dealing_with_queries(
            "What was John's way of dealing with doubts and stress when he was younger?"
        )
        self.assertTrue(any("doubts" in q.lower() or "stress" in q.lower() for q in dealing))
        put_off = retrieve_mod._put_off_queries(
            "Why did Jolene sometimes put off doing yoga?"
        )
        self.assertTrue(any("put off" in q.lower() for q in put_off))
        challenge = retrieve_mod._challenge_facing_queries(
            "What challenge is Andrew facing in their search for a pet?"
        )
        self.assertTrue(any("search" in q.lower() and "pet" in q.lower() for q in challenge))
        drives = retrieve_mod._summer_drives_queries(
            "What activity did Calvin enjoy during his summer drives?"
        )
        self.assertTrue(any("summer drives" in q.lower() for q in drives))
        online = retrieve_mod._online_game_queries(
            "What online game did John start playing recently for improving strategy?"
        )
        self.assertTrue(any("strategy" in q.lower() or "online game" in q.lower() for q in online))
        aspect = retrieve_mod._aspect_of_queries(
            "What aspect of autumn does Andrew find beautiful?"
        )
        self.assertTrue(any("autumn" in q.lower() for q in aspect))
        close = retrieve_mod._live_close_queries(
            "Does Evan live close to a beach or mountains?"
        )
        self.assertTrue(any("beach" in q.lower() for q in close))
        self.assertTrue(any("mountains" in q.lower() for q in close))
        self.assertTrue(any("evan" in q.lower() and "live" in q.lower() for q in close))
        nature = retrieve_mod._role_of_nature_queries(
            "What role does nature and the outdoors play in Evan and Sam's mental well-being?"
        )
        self.assertTrue(any("outdoors" in q.lower() for q in nature))
        pets = retrieve_mod._personalities_queries(
            "What are some of the personalities of Audrey's four fur babies?"
        )
        self.assertTrue(any("personalities" in q.lower() for q in pets))
        pic = retrieve_mod._picture_related_queries(
            "What picture did Jolene share related to feeling overwhelmed?"
        )
        self.assertTrue(any("overwhelmed" in q.lower() for q in pic))
        indoor = retrieve_mod._indoor_dog_queries(
            "What is an indoor activity that Andrew would enjoy doing while make his dog happy?"
        )
        self.assertTrue(any("indoor" in q.lower() for q in indoor))
        involving = retrieve_mod._involving_queries(
            "What did John do the week before August 3, 2023 involving his kids?"
        )
        self.assertTrue(any("kids" in q.lower() for q in involving))
        opening = retrieve_mod._grand_opening_queries(
            "What does Jon plan to do at the grand opening of his dance studio?"
        )
        self.assertTrue(any("grand opening" in q.lower() for q in opening))
        compare = retrieve_mod._compare_to_queries(
            "What did Jon and Gina compare their entrepreneurial journeys to?"
        )
        self.assertTrue(any("compare" in q.lower() for q in compare))
        smile = retrieve_mod._brought_smile_queries(
            "What did Deb share a photo of, which brought a smile to Jolene's face?"
        )
        self.assertTrue(any("smile" in q.lower() for q in smile))
        freq = retrieve_mod._most_frequently_queries(
            "which country has Tim visited most frequently in his travels?"
        )
        self.assertTrue(any("frequently" in q.lower() for q in freq))
        plan_do = retrieve_mod._what_did_person_queries(
            "What does Nate want to do when he goes over to Joanna's place?"
        )
        self.assertTrue(any("joanna" in q.lower() for q in plan_do))
        weeks = retrieve_mod._how_many_queries(
            "How many weeks passed between Maria adopting Coco and Shadow?"
        )
        self.assertTrue(any("coco" in q.lower() or "shadow" in q.lower() for q in weeks))
        teammates = retrieve_mod._how_long_queries(
            "How long did John and his high school basketball teammates play together?"
        )
        self.assertTrue(any("teammates" in q.lower() or "play together" in q.lower() for q in teammates))
        feeling = retrieve_mod._feeling_on_queries(
            "How was John feeling on April 10, 2022?"
        )
        self.assertTrue(any("feeling" in q.lower() or "felt" in q.lower() for q in feeling))
        help_out = retrieve_mod._help_out_queries(
            "How does Audrey help out the animal shelter?"
        )
        self.assertTrue(any("shelter" in q.lower() for q in help_out))
        spend = retrieve_mod._spend_time_with_queries(
            "How does Evan spend his time with his bride after the wedding?"
        )
        self.assertTrue(any("bride" in q.lower() for q in spend))
        outdoor = retrieve_mod._outdoor_colleagues_queries(
            "What outdoor activities has John done with his colleagues?"
        )
        self.assertTrue(any("colleagues" in q.lower() for q in outdoor))
        holiday = retrieve_mod._us_holiday_queries(
            "Around which US holiday did Maria get into a car accident?"
        )
        self.assertTrue(any("accident" in q.lower() or "holiday" in q.lower() for q in holiday))
        drop = retrieve_mod._drop_off_queries(
            "What food item did Maria drop off at the homeless shelter?"
        )
        self.assertTrue(any("drop off" in q.lower() or "homeless" in q.lower() for q in drop))
        exercises = retrieve_mod._other_exercises_queries(
            "What other exercises can help John with his basketball performance?"
        )
        self.assertTrue(any("basketball" in q.lower() or "exercises" in q.lower() for q in exercises))
        turtles = retrieve_mod._how_many_queries(
            "How many turtles does Nate have?"
        )
        self.assertTrue(
            any("nate" in q.lower() and "turtle" in q.lower() for q in turtles)
        )
        turtle_lits = retrieve_mod._count_noun_literals(
            "How many turtles does Nate have?"
        )
        self.assertTrue(any(q.lower() == "turtles" for q in turtle_lits))
        self.assertTrue(any(q.lower() == "turtle" for q in turtle_lits))
        self.assertFalse(retrieve_mod._count_noun_literals("What is a license?"))
        ferraris = retrieve_mod._count_noun_literals(
            "How many Ferraris does Calvin own?"
        )
        self.assertTrue(any(q.lower() == "ferrari" for q in ferraris))
        ferrari_pool = retrieve_mod._count_noun_hits_from_pool(
            {
                "s1": "Session id: session_1.\nCalvin bought a red Ferrari.",
                "s2": "Session id: session_2.\nCalvin mentioned a second Ferrari in the garage.",
                "s3": "Session id: session_3.\nCalvin talked about work.",
            },
            {"s1": 0.9, "s2": 0.2, "s3": 0.1},
            "How many Ferraris does Calvin own?",
        )
        self.assertEqual({hit[0] for hit in ferrari_pool}, {"s1", "s2"})
        times_hike = retrieve_mod._how_many_queries(
            "How many times did Audrey hike last year?"
        )
        self.assertTrue(any("hike" in q.lower() for q in times_hike))
        months_between = retrieve_mod._how_many_queries(
            "How many months lapsed between Sam's first and second doctor's appointment?"
        )
        self.assertTrue(any("appointment" in q.lower() for q in months_between))
        weeks = retrieve_mod._how_many_queries(
            "After how many weeks did Tim reconnect with the fellow Harry Potter fan from California?"
        )
        self.assertTrue(any("reconnect" in q.lower() for q in weeks))
        recurring = retrieve_mod._recurring_queries(
            "What recurring frustration does Evan experience?"
        )
        self.assertTrue(
            any("evan" in q.lower() and "frustration" in q.lower() for q in recurring)
        )
        suggestions = retrieve_mod._suggestion_queries(
            "What kind of healthy food suggestions has Evan given to Sam?"
        )
        self.assertTrue(
            any("evan" in q.lower() and "suggest" in q.lower() for q in suggestions)
        )
        give_suggest = retrieve_mod._suggestion_queries(
            "What new suggestion did Evan give to Sam regarding his soda and candy consumption?"
        )
        self.assertTrue(
            any("evan" in q.lower() and "suggest" in q.lower() for q in give_suggest)
        )
        keys_suggest = retrieve_mod._suggestion_queries(
            "What did Sam suggest Evan should do with his keys?"
        )
        self.assertTrue(any("sam" in q.lower() and "suggest" in q.lower() for q in keys_suggest))
        low_impact = retrieve_mod._suggestion_queries(
            "What suggestions did Evan give for low-impact exercises?"
        )
        self.assertTrue(any("evan" in q.lower() and "suggest" in q.lower() for q in low_impact))
        habit = retrieve_mod._habit_queries(
            "What habit is Sam trying to change in terms of diet?"
        )
        self.assertTrue(any("sam" in q.lower() and "habit" in q.lower() for q in habit))
        novel = retrieve_mod._novel_queries(
            "What novel is Evan reading that he finds gripping?"
        )
        self.assertTrue(any("evan" in q.lower() and "reading" in q.lower() for q in novel))
        bonsai = retrieve_mod._symbolize_queries(
            "What does the bonsai tree symbolize for Evan?"
        )
        self.assertTrue(any("bonsai" in q.lower() for q in bonsai))
        digestive = retrieve_mod._issue_queries(
            "What digestive issue did Sam experience lately?"
        )
        self.assertTrue(
            any("sam" in q.lower() and "digestive" in q.lower() for q in digestive)
        )
        significant = retrieve_mod._significant_event_queries(
            "What significant event happened in Sam's life towards the end of summer 2023?"
        )
        self.assertTrue(any("sam" in q.lower() for q in significant))
        talkeetna = retrieve_mod._at_place_queries(
            "When did Jolene do yoga at Talkeetna?"
        )
        self.assertTrue(any("talkeetna" in q.lower() for q in talkeetna))
        ireland = retrieve_mod._at_place_queries(
            "Which city in Ireland will Tim be staying in during his semester abroad?"
        )
        self.assertTrue(any(q.lower() == "ireland" for q in ireland))
        chicago = retrieve_mod._at_place_queries(
            "Which city was John in before traveling to Chicago?"
        )
        self.assertTrue(any(q.lower() == "chicago" for q in chicago))
        shelter = retrieve_mod._at_place_queries(
            "What food item did Maria drop off at the homeless shelter?"
        )
        self.assertTrue(any("homeless shelter" in q.lower() for q in shelter))
        shelter_pool = retrieve_mod._place_hits_from_pool(
            {
                "cake": "Session id: session_4.\nMaria dropped cakes at the homeless shelter.",
                "cobbler": "Session id: session_9.\nMaria brought peach cobbler to the homeless shelter.",
                "gym": "Session id: session_2.\nMaria talked about the gym.",
            },
            {"cake": 0.9, "cobbler": 0.2, "gym": 0.1},
            "What food item did Maria drop off at the homeless shelter?",
        )
        self.assertEqual({hit[0] for hit in shelter_pool}, {"cake", "cobbler"})
        degree = retrieve_mod._might_be_queries("What might John's degree be in?")
        self.assertTrue(any("john" in q.lower() and "degree" in q.lower() for q in degree))
        strain_terms = retrieve_mod._event_focus_seed_terms(
            "What did John do that put a strain on his wallet?"
        )
        self.assertIn("broke", strain_terms)
        collect = retrieve_mod._collect_item_queries(
            "What items does John collect?"
        )
        self.assertTrue(
            any("john" in q.lower() and "collection" in q.lower() for q in collect)
        )
        peak = retrieve_mod._career_peak_queries(
            "In which month's game did John achieve a career-high score in points?"
        )
        self.assertTrue(any("career" in q.lower() and "high" in q.lower() for q in peak))
        self.assertTrue(any("points" in q.lower() for q in peak))
        assists = retrieve_mod._career_peak_queries(
            "When did John achieve a career-high assist performance?"
        )
        self.assertTrue(any("assists" in q.lower() for q in assists))
        forced_collect = retrieve_mod._forced_passage_queries(
            "What items does John collect?"
        )
        self.assertTrue(any("memorabilia" in q.lower() for q in forced_collect))
        pixie = retrieve_mod._proper_noun_queries(
            "Where did Audrey get Pixie from?"
        )
        self.assertTrue(any("pixie" in q.lower() for q in pixie))
        self.assertFalse(any(q.lower() == "audrey" for q in pixie))
        carolina = retrieve_mod._proper_noun_queries(
            "Has Tim been to North Carolina and/or Tennessee states in the US?"
        )
        self.assertTrue(any("north carolina" in q.lower() for q in carolina))
        self.assertTrue(any("tennessee" in q.lower() for q in carolina))
        favorite = retrieve_mod._favorite_queries(
            "What is John's favorite book series?"
        )
        self.assertTrue(
            any("favorite" in q.lower() and "book" in q.lower() for q in favorite)
        )
        favorites = retrieve_mod._favorite_queries(
            "What are John and James' favorite games?"
        )
        self.assertTrue(any("favorite games" in q.lower() for q in favorites))
        fan = retrieve_mod._fan_of_queries(
            "Which yoga pose is Jolene a fan of for rest and calmness?"
        )
        self.assertTrue(any("jolene" in q.lower() and "pose" in q.lower() for q in fan))
        present = retrieve_mod._present_event_queries(
            "What kind of event did Jolene present at recently?"
        )
        self.assertTrue(any("jolene" in q.lower() and "present" in q.lower() for q in present))
        self.assertTrue(any("conference" in q.lower() for q in present))
        participate = retrieve_mod._present_event_queries(
            "What did Jolene participate in recently that provided her with a rewarding experience?"
        )
        self.assertTrue(
            any("jolene" in q.lower() and "participat" in q.lower() for q in participate)
        )
        fav_dated = retrieve_mod._favorite_queries(
            "What is Jolene's favorite book which she mentioned on 4 February, 2023?"
        )
        self.assertTrue(any(q.lower() == "favorite book" for q in fav_dated))
        self.assertFalse(any("which" in q.lower() for q in fav_dated))
        together = retrieve_mod._did_together_queries(
            "Did John and James study together?"
        )
        self.assertTrue(any("study together" in q.lower() for q in together))
        self.assertTrue(
            any("john" in q.lower() and "james" in q.lower() for q in together)
        )
        suggest_together = retrieve_mod._did_together_queries(
            "What outdoor activity did Jolene suggest doing together with Deborah?"
        )
        self.assertTrue(
            any("jolene" in q.lower() and "suggest" in q.lower() for q in suggest_together)
        )
        plan_together = retrieve_mod._did_together_queries(
            "Which activity do Evan and Sam plan on doing together during September 2023?"
        )
        self.assertTrue(
            any("evan" in q.lower() and "sam" in q.lower() for q in plan_together)
        )
        extra = retrieve_mod._additional_during_queries(
            "What additional country did James visit during his trip to Canada?"
        )
        self.assertTrue(any("canada" in q.lower() for q in extra))
        besides = retrieve_mod._besides_queries(
            "What language does Tim know besides German?"
        )
        self.assertTrue(any("german" in q.lower() for q in besides))
        besides_act = retrieve_mod._besides_queries(
            "What activities does Deborah pursue besides practicing and teaching yoga?"
        )
        self.assertTrue(
            any("deborah" in q.lower() and "activit" in q.lower() for q in besides_act)
        )
        besides_props = retrieve_mod._besides_queries(
            "What did Deborah buy to enhance her yoga practice besides the props?"
        )
        self.assertTrue(any("props" in q.lower() for q in besides_props))
        besides_go = retrieve_mod._besides_queries(
            "Which game tournaments does John plan to organize besides CS:GO?"
        )
        self.assertTrue(any("cs:go" in q.lower() for q in besides_go))
        self.assertTrue(
            any("john" in q.lower() and "tournament" in q.lower() for q in besides_go)
        )
        self.assertTrue(
            any("deborah" in q.lower() and "buy" in q.lower() for q in besides_props)
        )
        countries = retrieve_mod._location_queries(
            "Which countries has Deborah traveled to?"
        )
        self.assertTrue(any("countries" in q.lower() for q in countries))
        self.assertTrue(
            any("deborah" in q.lower() and "travel" in q.lower() for q in countries)
        )
        cities = retrieve_mod._location_queries(
            "Which cities did Dave travel to in 2023?"
        )
        self.assertTrue(any("dave" in q.lower() and "travel" in q.lower() for q in cities))
        self.assertTrue(any("2023" in q for q in cities))
        vacationed = retrieve_mod._location_queries(
            "What states has Maria vacationed at?"
        )
        self.assertTrue(any("maria" in q.lower() and "vacation" in q.lower() for q in vacationed))
        self.assertTrue(any("states" in q.lower() for q in vacationed))
        milestone = retrieve_mod._milestone_queries(
            "What milestone did Jolene achieve recently on 4 February, 2023?"
        )
        self.assertTrue(any("jolene" in q.lower() and "milestone" in q.lower() for q in milestone))
        gifts = retrieve_mod._gifts_queries("What gifts has Deborah received?")
        self.assertTrue(any("deborah" in q.lower() and "gift" in q.lower() for q in gifts))
        gift_one = retrieve_mod._gifts_queries(
            "What gift did Evan receive from a close friend?"
        )
        self.assertTrue(any("evan" in q.lower() and "gift" in q.lower() for q in gift_one))
        gift_from = retrieve_mod._gifts_queries(
            "What did Calvin receive as a gift from another artist?"
        )
        self.assertTrue(any("calvin" in q.lower() and "gift" in q.lower() for q in gift_from))
        self.assertTrue(any("artist" in q.lower() for q in gift_from))
        gift_for = retrieve_mod._gifts_queries(
            "What would be an appropriate gift for both Evan and Sam to encourage their healthy lifestyles?"
        )
        self.assertTrue(any(q.lower() == "gift" or q.lower() == "gifts" for q in gift_for))
        fuels = retrieve_mod._fuels_queries("What fuels Calvin's soul?")
        self.assertTrue(any("calvin" in q.lower() and "soul" in q.lower() for q in fuels))
        workshop = retrieve_mod._workshop_queries(
            "What workshop did Dave get picked for on 11 August, 2023?"
        )
        self.assertTrue(any("dave" in q.lower() and "workshop" in q.lower() for q in workshop))
        guitar = retrieve_mod._guitar_queries(
            "What design is featured on Calvin's guitar?"
        )
        self.assertTrue(any("guitar" in q.lower() for q in guitar))
        met = retrieve_mod._meet_queries("How did Calvin meet Frank Ocean?")
        self.assertTrue(any("frank" in q.lower() for q in met))
        where_met = retrieve_mod._meet_queries(
            "Where did Calvin and Dave meet Frank Ocean to start collaborating?"
        )
        self.assertTrue(any("frank" in q.lower() for q in where_met))
        recorded = retrieve_mod._record_queries(
            "What did Calvin and his friends record in August 2023?"
        )
        self.assertTrue(any("record" in q.lower() for q in recorded))
        shooting = retrieve_mod._shooting_queries(
            "Where did Calvin start shooting a video for his new album?"
        )
        self.assertTrue(any("shooting" in q.lower() for q in shooting))
        came = retrieve_mod._come_back_queries(
            "Where did Dave come back from with insights on car modification on 1st September 2023?"
        )
        self.assertTrue(any("dave" in q.lower() for q in came))
        skiing = retrieve_mod._planning_to_try_queries(
            "What sports activity is Calvin planning to try after the tour with Frank Ocean?"
        )
        self.assertTrue(any("calvin" in q.lower() and "try" in q.lower() for q in skiing))
        excited = retrieve_mod._excited_after_queries(
            "What was Calvin excited to do after getting his car fixed on 7 July, 2023?"
        )
        self.assertTrue(any("car fixed" in q.lower() for q in excited))
        self.assertLess(
            next(i for i, q in enumerate(excited) if "car fixed" in q.lower()),
            next(i for i, q in enumerate(excited) if "excited" in q.lower()),
        )
        pin_q = retrieve_mod._forced_pin_queries(
            "What was Calvin excited to do after getting his car fixed on 7 July, 2023?"
        )
        self.assertTrue(any("car fixed" in q.lower() for q in pin_q))
        self.assertFalse(
            any("7 july" in q.lower() or "july 7" in q.lower() for q in pin_q)
        )
        self.assertTrue(
            retrieve_mod._question_wants_first_occurrence(
                "When did Calvin first get interested in cars?"
            )
        )
        important = retrieve_mod._important_for_queries(
            "What does Dave say is important for making his custom cars unique?"
        )
        self.assertTrue(any("dave" in q.lower() and "important" in q.lower() for q in important))
        emotion = retrieve_mod._emotion_when_queries(
            "What emotion does Dave mention feeling when he sees the relief of someone whose car he fixed?"
        )
        self.assertTrue(any("dave" in q.lower() and "feel" in q.lower() for q in emotion))
        flight = retrieve_mod._flight_queries(
            "What did Calvin book a flight ticket for on 1st September 2023?"
        )
        self.assertTrue(any("flight" in q.lower() for q in flight))
        plans = retrieve_mod._plans_when_visit_queries(
            "What plans do Calvin and Dave have for when Calvin visits Boston?"
        )
        self.assertTrue(any("plans" in q.lower() for q in plans))
        disney = retrieve_mod._favorites_mention_queries(
            "Which Disney movie did Dave mention as one of his favorites?"
        )
        self.assertTrue(any("dave" in q.lower() and "movie" in q.lower() for q in disney))
        drives = retrieve_mod._during_drives_queries(
            "What activity did Calvin enjoy during his summer drives?"
        )
        self.assertTrue(any("summer drives" in q.lower() for q in drives))
        song = retrieve_mod._childhood_song_queries(
            "Which song from the childhood of Calvin brings back memories of a road trip with his dad?"
        )
        self.assertTrue(any("calvin" in q.lower() and "song" in q.lower() for q in song))
        chill = retrieve_mod._chill_out_queries(
            "What project did Calvin work on to chill out?"
        )
        self.assertTrue(any("chill" in q.lower() for q in chill))
        junk = retrieve_mod._junkyard_queries(
            "What car did Dave work on in the junkyard?"
        )
        self.assertTrue(any("junkyard" in q.lower() for q in junk))
        satisfying = retrieve_mod._satisfying_about_queries(
            "What does Dave find satisfying about restoring old cars?"
        )
        self.assertTrue(any("satisfying" in q.lower() for q in satisfying))
        goals = retrieve_mod._reach_goals_queries(
            "What do Calvin and Dave use to reach their goals?"
        )
        self.assertTrue(any("goals" in q.lower() for q in goals))
        about_tour = retrieve_mod._excited_after_queries(
            "What is Calvin excited about after the tour?"
        )
        self.assertTrue(any("calvin" in q.lower() and "excited" in q.lower() for q in about_tour))
        represent = retrieve_mod._represent_for_queries(
            "What does working on cars represent for Dave?"
        )
        self.assertTrue(any("dave" in q.lower() for q in represent))
        dancers = retrieve_mod._represent_for_queries(
            "What do the dancers in the photo represent?"
        )
        self.assertTrue(any("dancer" in q.lower() for q in dancers))
        hometown = retrieve_mod._help_community_queries(
            "What did John do to help his community last year in his hometown?"
        )
        self.assertTrue(any("last year" in q.lower() for q in hometown))
        self.assertTrue(any("hometown" in q.lower() for q in hometown))
        aim = retrieve_mod._aim_to_do_queries(
            "What does Dave aim to do with his passion for cars?"
        )
        self.assertTrue(any("dave" in q.lower() and "aim" in q.lower() for q in aim))
        motivated = retrieve_mod._stay_motivated_queries(
            "How does Calvin stay motivated when faced with setbacks?"
        )
        self.assertTrue(any("motivated" in q.lower() for q in motivated))
        balance = retrieve_mod._balance_queries(
            "How does Calvin balance his job and personal life?"
        )
        self.assertTrue(any("balance" in q.lower() for q in balance))
        energy = retrieve_mod._energizing_queries(
            "What does Calvin find energizing during the tour?"
        )
        self.assertTrue(any("energizing" in q.lower() for q in energy))
        loc = retrieve_mod._specific_location_queries(
            "What specific location in Tokyo does Calvin mention being excited to explore?"
        )
        self.assertTrue(any("tokyo" in q.lower() for q in loc))
        photo_city = retrieve_mod._photograph_city_queries(
            "Which city is featured in the photograph Dave showed Calvin?"
        )
        self.assertTrue(any("photo" in q.lower() for q in photo_city))
        types = retrieve_mod._type_of_queries(
            "What type of videos does Calvin usually watch on his television?"
        )
        self.assertTrue(any("calvin" in q.lower() and "video" in q.lower() for q in types))
        seminars = retrieve_mod._type_of_queries(
            "What type of seminars is John conducting?"
        )
        self.assertTrue(any("john" in q.lower() and "seminar" in q.lower() for q in seminars))
        game_type = retrieve_mod._type_of_queries(
            'What is the type of game "Xenoblade Chronicles" that Nate is playing?'
        )
        self.assertTrue(any("xenoblade" in q.lower() for q in game_type))
        discuss = retrieve_mod._discussed_in_queries(
            "What is the topic of discussion between John and Tim on 11 December, 2023?"
        )
        self.assertTrue(
            any("john" in q.lower() and "tim" in q.lower() for q in discuss)
        )
        exciting = retrieve_mod._news_share_queries(
            "What exciting news did Maria share on 16 June, 2023?"
        )
        self.assertTrue(any("maria" in q.lower() and "news" in q.lower() for q in exciting))
        started = retrieve_mod._new_hobby_queries(
            "What new activity has Tim started learning in August 2023?"
        )
        self.assertTrue(any("tim" in q.lower() and "started" in q.lower() for q in started))
        achieve = retrieve_mod._achievement_queries(
            "What major achievement did Joanna accomplish in January 2022?"
        )
        self.assertTrue(any("joanna" in q.lower() and "achievement" in q.lower() for q in achieve))
        health = retrieve_mod._health_problem_queries(
            "What are John's suspected health problems?"
        )
        self.assertTrue(any("john" in q.lower() and "health" in q.lower() for q in health))
        goal = retrieve_mod._number_one_goal_queries(
            "What is John's number one goal in his basketball career?"
        )
        self.assertTrue(any("john" in q.lower() and "goal" in q.lower() for q in goal))
        after = retrieve_mod._after_career_queries(
            "What could John do after his basketball career?"
        )
        self.assertTrue(any("john" in q.lower() and "basketball" in q.lower() for q in after))
        week = retrieve_mod._when_did_person_queries(
            "Which week did Tim visit the UK for the Harry Potter Conference?"
        )
        self.assertTrue(any("tim" in q.lower() and "visit" in q.lower() for q in week))
        why_start = retrieve_mod._why_start_queries(
            "Why did Dave start working on cars?"
        )
        self.assertTrue(any("dave" in q.lower() and "working on cars" in q.lower() for q in why_start))
        toughest = retrieve_mod._toughest_part_queries(
            "What is the toughest part of car restoration according to Dave?"
        )
        self.assertTrue(any("toughest" in q.lower() for q in toughest))
        new_item = retrieve_mod._new_item_queries(
            "What new item did Dave buy recently?"
        )
        self.assertTrue(any("dave" in q.lower() and "buy" in q.lower() for q in new_item))
        event = retrieve_mod._event_attend_queries(
            "What event did Calvin attend in Boston?"
        )
        self.assertTrue(any("calvin" in q.lower() and "event" in q.lower() for q in event))
        discuss = retrieve_mod._discuss_with_queries(
            "What did Calvin discuss with the cool artist he met at the gala?"
        )
        self.assertTrue(any("discuss" in q.lower() for q in discuss))
        fall = retrieve_mod._waterfall_queries(
            "Where did Dave take a stunning photo of a waterfall?"
        )
        self.assertTrue(any("waterfall" in q.lower() for q in fall))
        sunset = retrieve_mod._capture_photo_queries(
            "Where did Tim capture the photography of the sunset over the mountain range?"
        )
        self.assertTrue(any("sunset" in q.lower() for q in sunset))
        self.assertTrue(any("mountain" in q.lower() for q in sunset))
        nature = retrieve_mod._nature_impact_queries(
            "What positive impact does Calvin mention nature has on tough times?"
        )
        self.assertTrue(any("nature" in q.lower() for q in nature))
        quoted = retrieve_mod._quoted_phrase_queries(
            'What did Calvin recently get that is a "masterpiece on wheels"?'
        )
        self.assertTrue(any("masterpiece on wheels" in q.lower() for q in quoted))
        fulfilling = retrieve_mod._fulfilling_queries(
            "What activity does Dave find fulfilling, similar to Calvin's passion for music festivals?"
        )
        self.assertTrue(any("dave" in q.lower() and "fulfilling" in q.lower() for q in fulfilling))
        believe = retrieve_mod._believe_makes_queries(
            "What does Calvin believe makes an artist create something extraordinary?"
        )
        self.assertTrue(any("calvin" in q.lower() and "believe" in q.lower() for q in believe))
        sold = retrieve_mod._sell_queries(
            "When did Dave sell the car he restored last year?"
        )
        self.assertTrue(any("dave" in q.lower() and "sold" in q.lower() for q in sold))
        interested = retrieve_mod._first_interested_queries(
            "When did Calvin first get interested in cars?"
        )
        self.assertTrue(any("calvin" in q.lower() and "interested" in q.lower() for q in interested))
        feel_about = retrieve_mod._feel_about_queries(
            "How did Calvin feel about performing with someone he admires?"
        )
        self.assertTrue(any("performing" in q.lower() for q in feel_about))
        realization = retrieve_mod._realization_queries(
            "What realization did the nightclub experience bring to Calvin?"
        )
        self.assertTrue(any("nightclub" in q.lower() for q in realization))
        agree = retrieve_mod._agree_on_queries(
            "What do Dave and Calvin agree on regarding their pursuits?"
        )
        self.assertTrue(any("agree" in q.lower() for q in agree))
        recently_at = retrieve_mod._recently_at_queries(
            "What did Calvin do recently at his Japanese house?"
        )
        self.assertTrue(any("japanese house" in q.lower() for q in recently_at))
        share_p = retrieve_mod._share_passion_queries(
            "What is Dave's way to share his passion with others?"
        )
        self.assertTrue(any("dave" in q.lower() and "share" in q.lower() for q in share_p))
        tools = retrieve_mod._tools_boost_queries(
            "What tools does Calvin use to boost his motivation for music?"
        )
        self.assertTrue(any("motivation" in q.lower() for q in tools))
        impact = retrieve_mod._blog_impact_queries(
            "What kind of impact does Dave's blog on car mods have on people?"
        )
        self.assertTrue(any("blog" in q.lower() for q in impact))
        love_most = retrieve_mod._love_most_queries(
            "What type of landscapes does Evan love painting the most?"
        )
        self.assertTrue(
            any("evan" in q.lower() and "landscape" in q.lower() for q in love_most)
        )
        like_most = retrieve_mod._love_most_queries(
            "Which types of cars does Dave like the most?"
        )
        self.assertTrue(
            any("dave" in q.lower() and "car" in q.lower() for q in like_most)
        )
        feel = retrieve_mod._feel_when_queries(
            "How did Evan feel when he painted a bird?"
        )
        self.assertTrue(any("evan" in q.lower() and "painted" in q.lower() for q in feel))
        news = retrieve_mod._news_share_queries(
            "What news did Sam share on 9th December 2023?"
        )
        self.assertTrue(any("sam" in q.lower() and "news" in q.lower() for q in news))
        helped = retrieve_mod._who_helped_queries(
            "Who helped Evan get his painting published?"
        )
        self.assertTrue(any("helped evan" in q.lower() for q in helped))
        movie = retrieve_mod._movie_queries(
            "What movie did Sam watch last weekend?"
        )
        self.assertTrue(any("sam" in q.lower() and "movie" in q.lower() for q in movie))
        limiting = retrieve_mod._limiting_queries(
            "What was Sam limiting himself to in his diet?"
        )
        self.assertTrue(any("sam" in q.lower() and "diet" in q.lower() for q in limiting))
        family = retrieve_mod._family_event_queries(
            "What family event is Sam planning for next summer?"
        )
        self.assertTrue(any("family event" in q.lower() for q in family))
        offer = retrieve_mod._offer_share_queries(
            "What did Evan offer to share with Sam after talking about healthy snacks?"
        )
        self.assertTrue(any("evan" in q.lower() and "share" in q.lower() for q in offer))
        sports = retrieve_mod._sports_activity_queries(
            "What sports activity did Evan and his partner try in a recent weekend?"
        )
        self.assertTrue(any("sports" in q.lower() for q in sports))
        helped = retrieve_mod._activity_helped_queries(
            "What activity helped Evan with stress and flexibility?"
        )
        self.assertTrue(any("stress" in q.lower() for q in helped))
        escape = retrieve_mod._activity_helped_queries(
            "Which activity helps Nate escape and stimulates his imagination?"
        )
        self.assertTrue(any("nate" in q.lower() and "escape" in q.lower() for q in escape))
        sorry = retrieve_mod._why_apologize_queries(
            "Why did Evan apologize to his partner?"
        )
        self.assertTrue(any("apologize" in q.lower() for q in sorry))
        mishap = retrieve_mod._mishap_queries(
            "When did a mishap occur with Calvin's musical gear and favorite mic?"
        )
        self.assertTrue(any("mishap" in q.lower() for q in mishap))
        hobbies = retrieve_mod._hobbies_other_queries(
            "What are Dave's hobbies other than fixing cars?"
        )
        self.assertTrue(any("dave" in q.lower() and "hobb" in q.lower() for q in hobbies))
        inspired = retrieve_mod._who_inspired_queries(
            "Who inspired Dave's passion for car engineering?"
        )
        self.assertTrue(any("inspired" in q.lower() for q in inspired))
        according = retrieve_mod._according_queries(
            "According to Evan, what is important for Sam to believe in concerning his weight?"
        )
        self.assertTrue(any("weight" in q.lower() or "worth" in q.lower() for q in according))
        doctor = retrieve_mod._seek_doctor_queries(
            "What advice did Evan suggest Sam seek from a doctor?"
        )
        self.assertTrue(any("doctor" in q.lower() for q in doctor))
        dreams = retrieve_mod._dreams_queries("What are Dave's dreams?")
        self.assertTrue(any("dave" in q.lower() and "dream" in q.lower() for q in dreams))
        relax = retrieve_mod._relax_queries("What does Calvin do to relax?")
        self.assertTrue(any("calvin" in q.lower() and "relax" in q.lower() for q in relax))
        shared = retrieve_mod._shared_activities_queries(
            "What shared activities do Dave and Calvin have?"
        )
        self.assertTrue(any("dave" in q.lower() and "calvin" in q.lower() for q in shared))
        childhood = retrieve_mod._childhood_queries(
            "When Dave was a child, what did he and his father do in the garage?"
        )
        self.assertTrue(any("garage" in q.lower() for q in childhood))
        artists = retrieve_mod._childhood_queries(
            "What was the artists Calvin used to listen to when he was a kid?"
        )
        self.assertTrue(any("calvin" in q.lower() and "listen" in q.lower() for q in artists))
        returned = retrieve_mod._return_from_queries(
            "Where did Dave return from with new knowledge of different techniques of car restoration?"
        )
        self.assertTrue(any("dave" in q.lower() and "return" in q.lower() for q in returned))
        prefer = retrieve_mod._prefer_queries(
            "Would Dave prefer working on a Dodge Charger or a Subaru Forester?"
        )
        self.assertTrue(any("dodge" in q.lower() for q in prefer))
        self.assertTrue(any("subaru" in q.lower() for q in prefer))
        seeds = retrieve_mod._event_focus_seed_terms(
            "When did Calvin have a car incident?"
        )
        self.assertIn("accident", seeds)
        visiting = retrieve_mod._visiting_queries(
            "Which city was Calvin visiting in August 2023?"
        )
        self.assertTrue(any("visiting" in q.lower() for q in visiting))
        country_visit = retrieve_mod._visiting_queries(
            "Which country were Jolene and her mother visiting in 2010?"
        )
        self.assertTrue(any("jolene" in q.lower() and "visiting" in q.lower() for q in country_visit))
        self.assertTrue(any(q == "2010" for q in country_visit))
        alive = retrieve_mod._alive_status_queries(
            "Is the friend who wrote Deborah the motivational quote no longer alive?"
        )
        self.assertTrue(any("passed away" in q.lower() or q.lower() == "died" for q in alive))
        employ = retrieve_mod._employ_queries(
            "Does Dave's shop employ a lot of people?"
        )
        self.assertTrue(any("staff" in q.lower() or "employees" in q.lower() for q in employ))
        self.assertTrue(any("dave" in q.lower() and "shop" in q.lower() for q in employ))
        introduced = retrieve_mod._introduced_to_queries(
            "How did John get introduced to basketball?"
        )
        self.assertTrue(any("john" in q.lower() and "basketball" in q.lower() for q in introduced))
        self.assertTrue(any("introduced" in q.lower() for q in introduced))
        heard = retrieve_mod._hear_about_queries(
            "How did Audrey hear about the workshop on bonding with pets?"
        )
        self.assertTrue(any("audrey" in q.lower() and "hear" in q.lower() for q in heard))
        self.assertTrue(any("workshop" in q.lower() for q in heard))
        been = retrieve_mod._been_to_queries(
            "Has Tim been to North Carolina and/or Tennesee states in the US?"
        )
        self.assertTrue(any("north carolina" in q.lower() for q in been))
        self.assertTrue(any("tennesee" in q.lower() for q in been))
        self.assertTrue(any("tim" in q.lower() and "visited" in q.lower() for q in been))
        kind_project = retrieve_mod._kind_style_queries(
            "What kind of project was Jolene working on in the beginning of January 2023?"
        )
        self.assertTrue(any("working on" in q.lower() for q in kind_project))
        saved = retrieve_mod._save_during_queries(
            "What did Calvin manage to save during the flood incident?"
        )
        self.assertTrue(any("save" in q.lower() for q in saved))
        headlined = retrieve_mod._headlined_queries(
            "Who headlined the music festival that Dave attended in October?"
        )
        self.assertTrue(any("headline" in q.lower() for q in headlined))
        described = retrieve_mod._described_as_queries(
            "Which part of Tokyo is described as Tokyo's Times Square by Calvin?"
        )
        self.assertTrue(any("tokyo" in q.lower() for q in described))
        dish = retrieve_mod._dish_recommend_queries(
            "What dish does Dave recommend Calvin to try in Tokyo?"
        )
        self.assertTrue(any("dave" in q.lower() and "recommend" in q.lower() for q in dish))
        blog = retrieve_mod._blog_queries(
            "What did Dave recently start a blog about?"
        )
        self.assertTrue(any("blog" in q.lower() for q in blog))
        invite = retrieve_mod._invite_queries(
            "Who did Calvin invite to see him perform in Boston on 13 November, 2023?"
        )
        self.assertTrue(any("calvin" in q.lower() and "invite" in q.lower() for q in invite))
        mustang = retrieve_mod._how_long_queries(
            "How long did Dave's work on the Ford Mustang take?"
        )
        self.assertTrue(any("mustang" in q.lower() for q in mustang))
        help_knee = retrieve_mod._help_with_queries(
            "What suggestion did Sam give to Evan to help with his knee issue?"
        )
        self.assertTrue(any("knee" in q.lower() for q in help_knee))
        healing = retrieve_mod._while_healing_queries(
            "What activity does Evan do to keep himself busy while healing his knee?"
        )
        self.assertTrue(any("healing" in q.lower() for q in healing))
        advice = retrieve_mod._advice_queries(
            "What advice did Evan give to Sam to avoid injuries while starting weightlifting?"
        )
        self.assertTrue(any("evan" in q.lower() and "advice" in q.lower() for q in advice))
        advice_got = retrieve_mod._advice_queries(
            "What advice did James receive from the famous players he met at the tournament?"
        )
        self.assertTrue(any("famous" in q.lower() or "players" in q.lower() for q in advice_got))
        inspiring = retrieve_mod._find_inspiring_queries(
            "Why do Tim and John find LeBron inspiring?"
        )
        self.assertTrue(any("inspiring" in q.lower() for q in inspiring))
        memories = retrieve_mod._special_memories_queries(
            "What special memories does Audrey have with her childhood dog, Max?"
        )
        self.assertTrue(any("max" in q.lower() or "childhood" in q.lower() for q in memories))
        motto = retrieve_mod._motto_queries(
            "What is the motto of Evan's family?"
        )
        self.assertTrue(any("motto" in q.lower() for q in motto))
        comm = retrieve_mod._communicate_queries(
            "How does James communicate with his gaming team?"
        )
        self.assertTrue(any("communicate" in q.lower() for q in comm))
        self.assertTrue(
            retrieve_mod._is_enumeration_question("How many hikes has Joanna been on?")
        )
        photo = retrieve_mod._photo_queries(
            "What do the dancers in the photo represent?"
        )
        self.assertTrue(any("dancers" in q.lower() for q in photo))
        shared = retrieve_mod._photo_queries(
            "What did Deb share a photo of, which brought a smile to Jolene's face?"
        )
        self.assertTrue(any("deb" in q.lower() and "photo" in q.lower() for q in shared))
        picture = retrieve_mod._photo_queries(
            "What picture did Jolene share related to feeling overwhelmed?"
        )
        self.assertTrue(
            any("jolene" in q.lower() and "photo" in q.lower() for q in picture)
        )
        food_photo = retrieve_mod._photo_queries(
            "What food did Sam share a photo of on 19 August, 2023?"
        )
        self.assertTrue(any("food" in q.lower() for q in food_photo))
        wearing = retrieve_mod._wearing_queries(
            "What was I wearing at the wedding?"
        )
        self.assertTrue(any("wearing" in q.lower() for q in wearing))
        color = retrieve_mod._wearing_queries("What color was the dress?")
        self.assertTrue(any("dress" in q.lower() for q in color))
        self.assertTrue(any("color" in q.lower() for q in color))
        related = retrieve_mod._related_to_queries(
            "What picture did Jolene share related to feeling overwhelmed?"
        )
        self.assertTrue(any("overwhelmed" in q.lower() for q in related))
        listening = retrieve_mod._listening_queries(
            "Who are the musicians mentioned by Jolene that she enjoys listening to during her yoga practice?"
        )
        self.assertTrue(any("musician" in q.lower() for q in listening))
        self.assertTrue(
            any("jolene" in q.lower() and "listen" in q.lower() for q in listening)
        )
        after = retrieve_mod._after_activity_queries(
            "What activity does Deborah incorporate into her daily routine after going for a morning jog in the park?"
        )
        self.assertTrue(any("morning jog" in q.lower() for q in after))
        after_career = retrieve_mod._after_activity_queries(
            "What could John do after his basketball career?"
        )
        self.assertTrue(any("basketball career" in q.lower() for q in after_career))
        feel = retrieve_mod._help_feel_queries(
            "According to Jolene, what does exercise help her to feel?"
        )
        self.assertTrue(any("exercise" in q.lower() for q in feel))
        grounded = retrieve_mod._ground_facts_to_passages(
            [
                {
                    "text": "Gaming Marathon @16/03/2022 (session_22)",
                    "session_ids": ["session_22"],
                    "triple": (None, None, None, None, None),
                    "identified_entity": "x",
                    "chunk_ids": [],
                },
                {
                    "text": "Bowling yesterday (session_1)",
                    "session_ids": ["session_1"],
                    "triple": (None, None, None, None, None),
                    "identified_entity": "y",
                    "chunk_ids": [],
                },
            ],
            [
                "Session id: session_1.\nSession time: 3:47 pm on 17 March, 2022.\nYesterday I went bowling."
            ],
            "Which recreational activity was James pursuing on March 16, 2022?",
        )
        self.assertEqual(grounded[0]["session_ids"], ["session_1"])
        self.assertFalse(
            any(c.get("session_ids") == ["session_22"] for c in grounded)
        )
        paris_facts = retrieve_mod._ground_facts_to_passages(
            [
                {
                    "text": "Jon | VISITED | Rome (session_8)",
                    "session_ids": ["session_8"],
                    "triple": (None, None, None, None, None),
                    "identified_entity": "x",
                    "chunk_ids": [],
                },
                {
                    "text": "Jon | VISITED | Paris (session_3)",
                    "session_ids": ["session_3"],
                    "triple": (None, None, None, None, None),
                    "identified_entity": "y",
                    "chunk_ids": [],
                },
            ],
            ["Session id: session_3.\nJon was in Paris for the weekend."],
            "When was Jon in Paris?",
        )
        self.assertEqual(paris_facts[0]["session_ids"], ["session_3"])
        self.assertFalse(
            any(c.get("session_ids") == ["session_8"] for c in paris_facts)
        )
        self.assertTrue(
            retrieve_mod._question_wants_fact_grounding(
                "What activity does Evan do to keep himself busy while healing his knee?"
            )
        )
        self.assertTrue(
            retrieve_mod._question_wants_fact_grounding(
                "What kind of art does Caroline make?"
            )
        )
        self.assertTrue(
            retrieve_mod._question_wants_fact_grounding(
                "What was discussed in the LGBTQ+ counseling workshop?"
            )
        )
        self.assertTrue(
            retrieve_mod._question_wants_fact_grounding(
                "When did Caroline draw a self-portrait?"
            )
        )
        when_grounded = retrieve_mod._ground_facts_to_passages(
            [
                {
                    "text": "Caroline | MADE | Landscape @08/05/2023 (session_2)",
                    "session_ids": ["session_2"],
                    "triple": (None, None, None, None, None),
                    "identified_entity": "x",
                    "chunk_ids": [],
                },
                {
                    "text": "Caroline | MADE | Self-portrait (session_11)",
                    "session_ids": ["session_11"],
                    "triple": (None, None, None, None, None),
                    "identified_entity": "y",
                    "chunk_ids": [],
                },
            ],
            [
                "Session id: session_11.\nCaroline drew a self-portrait the week before 23 August 2023."
            ],
            "When did Caroline draw a self-portrait?",
        )
        self.assertEqual(when_grounded[0]["session_ids"], ["session_11"])
        when_both = retrieve_mod._ground_facts_to_passages(
            [
                {
                    "text": "Caroline | TALKED | Family (session_1)",
                    "session_ids": ["session_1"],
                    "triple": (None, None, None, None, None),
                    "identified_entity": "x",
                    "chunk_ids": [],
                },
                {
                    "text": "Caroline | WENT | Biking (session_8)",
                    "session_ids": ["session_8"],
                    "triple": (None, None, None, None, None),
                    "identified_entity": "y",
                    "chunk_ids": [],
                },
            ],
            [
                "Session id: session_8.\nLast week Caroline went biking with friends.",
                "Session id: session_1.\nCaroline talked with friends, family, and mentors.",
            ],
            "When did Caroline go biking with friends?",
        )
        self.assertEqual(when_both[0]["session_ids"], ["session_8"])
        self.assertFalse(
            any(c.get("session_ids") == ["session_1"] for c in when_both)
        )
        attached = retrieve_mod._attach_fact_session_passages(
            [
                "Session id: session_8.\nLast week Caroline went biking with friends."
            ],
            [
                "Session id: session_1.\nCaroline talked with friends, family, and mentors."
            ],
            "When did Caroline go biking with friends?",
        )
        self.assertIn("session_8", attached[0])
        self.assertIn("session_1", attached[-1])
        prepended = retrieve_mod._attach_fact_session_passages(
            ["Session id: session_3.\nJon was in Paris."],
            ["Session id: session_8.\nJon visited Rome."],
            "Who is Jon's closest friend?",
        )
        self.assertIn("session_8", prepended[0])
        listed = retrieve_mod._attach_fact_session_passages(
            ["Session id: session_2.\nJohn went to a homeless shelter."],
            ["Session id: session_1.\nJohn talked about politics."],
            "What type of volunteering have John and Maria both done?",
        )
        self.assertIn("session_2", listed[0])
        self.assertIn("session_1", listed[-1])
        merged = retrieve_mod._merge_sidecar_pool_passages(
            ["Session id: session_1.\nJohn talked about politics."],
            {
                "a": "Session id: session_1.\nJohn talked about politics.",
                "b": "Session id: session_2.\nMaria donated a car to a homeless shelter I volunteer at.",
            },
            {"a": 1.0, "b": 1.0},
            "What type of volunteering have John and Maria both done?",
        )
        self.assertIn("session_2", merged[0])
        self.assertIn("homeless shelter", merged[0].lower())
        heal_grounded = retrieve_mod._ground_facts_to_passages(
            [
                {
                    "text": "Evan | MADE | Swimming",
                    "session_ids": ["session_9"],
                    "triple": (None, None, None, None, None),
                    "identified_entity": "x",
                    "chunk_ids": [],
                },
                {
                    "text": "Evan watercolor painting while healing",
                    "session_ids": ["session_3"],
                    "triple": (None, None, None, None, None),
                    "identified_entity": "y",
                    "chunk_ids": [],
                },
            ],
            [
                "Session id: session_3.\nEvan keeps busy with watercolor painting while healing."
            ],
            "What activity does Evan do to keep himself busy while healing his knee?",
        )
        self.assertEqual(heal_grounded[0]["session_ids"], ["session_3"])
        before = retrieve_mod._before_traveling_queries(
            "Which city was John in before traveling to Chicago?"
        )
        self.assertTrue(any("before" in q.lower() and "chicago" in q.lower() for q in before))
        prior_city = retrieve_mod._pin_prior_location_passages(
            [
                (
                    "chi",
                    0.1,
                    "Session time: July.\nJohn traveling to Chicago next week.",
                ),
                (
                    "sea",
                    0.9,
                    "Session time: June.\nJohn was in Seattle before the trip.",
                ),
            ],
            "Which city was John in before traveling to Chicago?",
        )
        self.assertEqual(prior_city[0][0], "sea")
        weekend = retrieve_mod._weekend_of_queries(
            "Where did Andrew go during the first weekend of August 2023?"
        )
        self.assertTrue(any("weekend" in q.lower() and "august" in q.lower() for q in weekend))
        going = retrieve_mod._going_to_queries(
            "When is Andrew going to go hiking with Audrey?"
        )
        self.assertTrue(any("hiking" in q.lower() and "andrew" in q.lower() for q in going))
        dresses = retrieve_mod._dresses_up_queries(
            "What is something that Audrey often dresses up her dogs with?"
        )
        self.assertTrue(any("dresses up" in q.lower() for q in dresses))
        skill = retrieve_mod._skill_learned_queries(
            "What is a skill that Audrey learned to take care of her dogs?"
        )
        self.assertTrue(any("audrey" in q.lower() and "learned" in q.lower() for q in skill))
        typically = retrieve_mod._typically_duration_queries(
            "How long does Audrey typically walk her dogs for?"
        )
        self.assertTrue(
            any("audrey" in q.lower() and "walk" in q.lower() for q in typically)
        )
        describe = retrieve_mod._describe_queries(
            "How does Audrey describe the new beds for her dogs?"
        )
        self.assertTrue(
            any("describe" in q.lower() and "beds" in q.lower() for q in describe)
        )
        home = retrieve_mod._describe_queries(
            "How does Jolene describe their home room?"
        )
        self.assertTrue(any("home room" in q.lower() for q in home))
        self.assertFalse(any("their home room" in q.lower() for q in home))
        process = retrieve_mod._describe_queries(
            "How did Evan describe the process of creating a bird painting?"
        )
        self.assertTrue(
            any("describe" in q.lower() and "process" in q.lower() for q in process)
        )
        dog = retrieve_mod._describe_queries(
            "How did Audrey describe she dog he met at the pet store?"
        )
        self.assertTrue(any("pet store" in q.lower() for q in dog))
        together = retrieve_mod._describe_queries(
            "How do Melanie and Caroline describe their journey through life together?"
        )
        self.assertTrue(any("journey" in q.lower() for q in together))
        flavor = retrieve_mod._flavor_queries(
            "What flavor of ice cream did Nate make for his friend on 25 February, 2022?"
        )
        self.assertTrue(any("ice cream" in q.lower() and "nate" in q.lower() for q in flavor))
        genre = retrieve_mod._genre_queries(
            "What genre is Joanna's first screenplay?"
        )
        self.assertTrue(any("screenplay" in q.lower() for q in genre))
        mediums = retrieve_mod._mediums_queries(
            "What mediums does Nate use to play games?"
        )
        self.assertTrue(any("nate" in q.lower() and "play games" in q.lower() for q in mediums))
        often = retrieve_mod._how_often_queries(
            "How often does John get to see sunsets like the one he shared with Maria?"
        )
        self.assertTrue(any("john" in q.lower() and "sunsets" in q.lower() for q in often))
        checkups = retrieve_mod._how_often_queries(
            "How often does Sam get health checkups?"
        )
        self.assertTrue(any("checkup" in q.lower() for q in checkups))
        park = retrieve_mod._how_often_queries(
            "How often does Audrey take her pups to the park for practice?"
        )
        self.assertTrue(any("a week" in q.lower() for q in park))
        half = retrieve_mod._half_of_month_queries(
            "Was the first half of September 2022 a good month career-wise for Nate and Joanna?"
        )
        self.assertTrue(any("early september" in q.lower() for q in half))
        self.assertTrue(any("september 2022" in q.lower() for q in half))
        last_week = retrieve_mod._half_of_month_queries(
            "Which country was Jolene located in during the last week of August 2023?"
        )
        self.assertTrue(any("late august" in q.lower() for q in last_week))
        self.assertTrue(any("august 2023" in q.lower() for q in last_week))
        self.assertTrue(
            any("31 august, 2023" in q.lower() or "august 31, 2023" in q.lower() for q in last_week)
        )
        self.assertEqual(
            retrieve_mod._question_month_day_span(
                "Which country was Jolene located in during the last week of August 2023?"
            ),
            (2023, 8, 22, 31),
        )
        self.assertEqual(
            retrieve_mod._question_month_day_span(
                "What kind of project was Jolene working on in the beginning of January 2023?"
            ),
            (2023, 1, 1, 10),
        )
        self.assertEqual(
            retrieve_mod._question_month_day_span(
                "What was Dave doing in the first weekend of October 2023?"
            ),
            (2023, 10, 1, 10),
        )
        self.assertEqual(
            retrieve_mod._question_month_day_span(
                "Where was Dave in the last two weeks of August 2023?"
            ),
            (2023, 8, 15, 31),
        )
        first_weekend = retrieve_mod._half_of_month_queries(
            "What was Dave doing in the first weekend of October 2023?"
        )
        self.assertTrue(any("early october" in q.lower() for q in first_weekend))
        self.assertTrue(any("october 2023" in q.lower() for q in first_weekend))
        self.assertTrue(
            retrieve_mod._question_wants_first_occurrence(
                "When did Sam first go to the doctor and find out he had a weight problem?"
            )
        )
        self.assertFalse(
            retrieve_mod._question_wants_first_occurrence(
                "Which classes did Evan join in mid-August 2023?"
            )
        )
        earliest = retrieve_mod._pin_earliest_passages(
            [
                (
                    "oct",
                    0.9,
                    "Session time: 2:00 pm on 8 October, 2023.\nRetelling of the checkup.",
                ),
                (
                    "may",
                    0.2,
                    "Session time: 2:00 pm on 21 May, 2023.\nSam first went to the doctor.",
                ),
            ],
            "When did Sam first go to the doctor and find out he had a weight problem?",
        )
        self.assertEqual(earliest[0][0], "may")
        firefighter = retrieve_mod._pin_earliest_passages(
            [
                (
                    "early",
                    0.9,
                    "Session time: 2:00 pm on 3 January, 2023.\nJohn played basketball after work.",
                ),
                (
                    "fire",
                    0.2,
                    "Session time: 2:00 pm on 2 July, 2023.\nJohn had his first firefighter call-out.",
                ),
            ],
            "When did John have his first firefighter call-out?",
        )
        self.assertEqual(firefighter[0][0], "fire")
        self.assertTrue(
            retrieve_mod._question_wants_first_occurrence(
                "When Gina has lost her job at Door Dash?"
            )
        )
        lost_job = retrieve_mod._pin_earliest_passages(
            [
                (
                    "mar",
                    0.9,
                    "Session time: 2:00 pm on 16 March, 2023.\n"
                    "Gina talked about work after Door Dash.",
                ),
                (
                    "jan",
                    0.2,
                    "Session time: 2:00 pm on 16 January, 2023.\n"
                    "Gina lost her job at Door Dash.",
                ),
            ],
            "When Gina has lost her job at Door Dash?",
        )
        self.assertEqual(lost_job[0][0], "jan")
        self.assertTrue(
            retrieve_mod._question_wants_first_occurrence(
                "When did Maria start volunteering at the homeless shelter?"
            )
        )
        self.assertTrue(
            retrieve_mod._question_wants_first_occurrence(
                "When did Gina open her online clothing store?"
            )
        )
        self.assertTrue(
            retrieve_mod._question_wants_first_occurrence(
                "When did Gina team up with a local artist for some cool designs?"
            )
        )
        open_store = retrieve_mod._pin_earliest_passages(
            [
                (
                    "jun",
                    0.9,
                    "Session time: 9:38 pm on 16 June, 2023.\n"
                    "Gina: I opened an online clothing store and it's been great!",
                ),
                (
                    "mar",
                    0.2,
                    "Session time: 2:35 pm on 16 March, 2023.\n"
                    "Gina: Yay! My online clothes store is open!",
                ),
            ],
            "When did Gina open her online clothing store?",
        )
        self.assertEqual(open_store[0][0], "mar")
        volunteering = retrieve_mod._pin_earliest_passages(
            [
                (
                    "jan",
                    0.9,
                    "Session time: 2:00 pm on 28 January, 2023.\n"
                    "Maria mentioned volunteering at the homeless shelter last week.",
                ),
                (
                    "aug",
                    0.2,
                    "Session time: 2:00 pm on 4 August, 2022.\n"
                    "Maria started volunteering at the homeless shelter.",
                ),
            ],
            "When did Maria start volunteering at the homeless shelter?",
        )
        self.assertEqual(volunteering[0][0], "aug")
        self.assertTrue(
            retrieve_mod._question_wants_latest_plan(
                "When did Evan and Sam planned a trip to the beach together?"
            )
        )
        self.assertTrue(
            retrieve_mod._question_wants_latest_plan(
                "When did Calvin plan on travelling to Tokyo the second time?"
            )
        )
        self.assertTrue(
            retrieve_mod._question_wants_latest_plan(
                "When did Calvin buy his second Ferrari?"
            )
        )
        self.assertFalse(
            retrieve_mod._question_wants_latest_plan(
                "Was the second half of September 2022 a good month?"
            )
        )
        city_at = retrieve_mod._location_queries(
            "Which city was Calvin at on October 3, 2023?"
        )
        self.assertTrue(any("calvin" in q.lower() for q in city_at))
        doing = retrieve_mod._doing_queries(
            "What was Dave doing in the first weekend of October 2023?"
        )
        self.assertTrue(any("dave" in q.lower() and "doing" in q.lower() for q in doing))
        demoted = retrieve_mod._pin_non_dominant_city_passages(
            [
                ("t1", 0.9, "Calvin lives in Tokyo at his mansion."),
                ("t2", 0.8, "Calvin in Tokyo after the flood."),
                ("b1", 0.2, "Calvin visiting Boston with local artists."),
            ],
            "Which city was Calvin at on October 3, 2023?",
        )
        self.assertEqual(demoted[0][0], "b1")
        self.assertFalse(
            retrieve_mod._question_wants_dated_city(
                "Where was Calvin located in the last week of October 2023?"
            )
        )
        resided = retrieve_mod._pin_residence_passages(
            [
                ("b", 0.9, "Calvin visited Boston with a high school friend."),
                ("t", 0.2, "Calvin is located back in Tokyo at his mansion."),
            ],
            "Where was Calvin located in the last week of October 2023?",
        )
        self.assertEqual(resided[0][0], "t")
        fourth_q = retrieve_mod._ordinal_event_queries(
            "When did Nate win his fourth video game tournament?"
        )
        self.assertTrue(
            any("fourth" in q.lower() and "video" in q.lower() for q in fourth_q)
        )
        self.assertEqual(
            retrieve_mod._ordinal_event_queries(
                "Which classes did Evan join in the first weekend of October?"
            ),
            [],
        )
        ordinal_pin = retrieve_mod._pin_ordinal_event_passages(
            [
                (
                    "jan",
                    0.9,
                    "Session time: 2:00 pm on 21 January, 2022.\nNate won a tournament.",
                ),
                (
                    "jul",
                    0.2,
                    "Session time: 2:00 pm on 10 July, 2022.\nNate won his fourth video game tournament.",
                ),
            ],
            "When did Nate win his fourth video game tournament?",
        )
        self.assertEqual(ordinal_pin[0][0], "jul")
        person_pin = retrieve_mod._pin_person_and_focus_passages(
            [
                (
                    "john",
                    0.9,
                    "Session time: January.\nJohn had a shattered windshield incident.",
                ),
                (
                    "maria",
                    0.2,
                    "Session time: July.\nMaria got in a car accident near the freeway.",
                ),
            ],
            "When did Maria get in a car accident?",
        )
        self.assertEqual(person_pin[0][0], "maria")
        paris = retrieve_mod._pin_person_and_focus_passages(
            [
                (
                    "rome",
                    0.9,
                    "Session time: June.\nJon took a short trip to Rome.",
                ),
                (
                    "paris",
                    0.2,
                    "Session time: January.\nJon was in Paris for the weekend.",
                ),
            ],
            "When was Jon in Paris?",
        )
        self.assertEqual(paris[0][0], "paris")
        bio_then_event = [
            (
                "bio",
                0.9,
                "Session time: 2:00 pm on 25 May, 2023.\n"
                "Caroline talked with friends, family, and mentors about school.",
            ),
            (
                "event",
                0.2,
                "Session time: 2:00 pm on 9 June, 2023.\n"
                "Last week Caroline went biking with friends.",
            ),
        ]
        person_first = retrieve_mod._pin_person_and_focus_passages(
            bio_then_event,
            "When did Caroline go biking with friends?",
        )
        dated = retrieve_mod._pin_question_date_passages(
            person_first,
            "When did Caroline attend a pride parade in August?",
        )
        august_hits = [
            (
                "july",
                0.9,
                "Session time: 2:00 pm on 20 July, 2023.\n"
                "Caroline talked with friends about school.",
            ),
            (
                "aug",
                0.2,
                "Session time: 2:00 pm on 14 August, 2023.\n"
                "Last Friday Caroline attended a pride parade.",
            ),
        ]
        after_person = retrieve_mod._pin_person_and_focus_passages(
            august_hits,
            "When did Caroline attend a pride parade in August?",
        )
        after_date = retrieve_mod._pin_question_date_passages(
            after_person,
            "When did Caroline attend a pride parade in August?",
        )
        self.assertEqual(after_date[0][0], "aug")
        narrated = retrieve_mod._pin_relative_narration_passages(
            person_first,
            "When did Caroline go biking with friends?",
        )
        self.assertEqual(narrated[0][0], "event")
        planned = retrieve_mod._pin_relative_narration_passages(
            [
                (
                    "later",
                    0.9,
                    "Session time: 2:00 pm on 10 November, 2023.\n"
                    "Caroline and Melanie talked about friends after a hike.",
                ),
                (
                    "plan",
                    0.2,
                    "Session time: 2:00 pm on 25 May, 2023.\n"
                    "Melanie is planning to go camping next month.",
                ),
            ],
            "When is Melanie planning on going camping?",
        )
        self.assertEqual(planned[0][0], "plan")
        mixed = retrieve_mod._pin_relative_narration_passages(
            [
                (
                    "art",
                    0.9,
                    "Session time: 2:31 pm on 17 July, 2023. Session id: session_9.\n"
                    "I had a quiet weekend after we went camping with my fam "
                    "two weekends ago. It was great to unplug and hang with the kids. "
                    + ("We talked about mentorship, pride events, and painting. " * 8)
                    + "I'm putting together an LGBTQ art show next month and I'm gonna "
                    "show my paintings.",
                ),
                (
                    "plan",
                    0.2,
                    "Session time: 1:14 pm on 25 May, 2023. Session id: session_2.\n"
                    "My kids are so excited about summer break! We're thinking about "
                    "going camping next month. Any fun plans for the summer?",
                ),
            ],
            "When is Melanie planning on going camping?",
        )
        self.assertEqual(mixed[0][0], "plan")
        festival = retrieve_mod._pin_relative_narration_passages(
            [
                (
                    "jan",
                    0.9,
                    "Session time: 4:04 pm on 20 January, 2023.\n"
                    "Jon talked about opening a dance studio and a photo from last year.",
                ),
                (
                    "fest",
                    0.2,
                    "Session time: 4:04 pm on 20 January, 2023.\n"
                    "We've got some cool projects in the works. Finishing up "
                    "choreography to perform at a nearby festival next month.",
                ),
            ],
            "When is Jon's group performing at a festival?",
        )
        self.assertEqual(festival[0][0], "fest")
        pottery = retrieve_mod._pin_relative_narration_passages(
            [
                (
                    "july3",
                    0.9,
                    "Session time: 2:00 pm on 3 July, 2023. Session id: session_5.\n"
                    "Melanie talked about signing up for a pottery class yesterday.",
                ),
                (
                    "workshop",
                    0.2,
                    "Session time: 1:51 pm on 15 July, 2023. Session id: session_8.\n"
                    "Last Fri I finally took my kids to a pottery workshop.",
                ),
            ],
            "When did Melanie go to the pottery workshop?",
        )
        self.assertEqual(pottery[0][0], "workshop")
        meetup = retrieve_mod._pin_relative_narration_passages(
            [
                (
                    "bio",
                    0.9,
                    "Session time: 2:00 pm on 25 May, 2023.\n"
                    "Last week Caroline talked with friends, family, and mentors about school.",
                ),
                (
                    "event",
                    0.2,
                    "Session time: 2:00 pm on 9 June, 2023.\n"
                    "Last week Caroline met up with friends, family, and mentors.",
                ),
            ],
            "When did Caroline meet up with her friends, family, and mentors?",
        )
        self.assertEqual(meetup[0][0], "event")
        last_year = retrieve_mod._pin_relative_narration_passages(
            [
                (
                    "bio",
                    0.9,
                    "Session time: 2:00 pm on 25 May, 2023.\n"
                    "Dave talked about cars last year with family.",
                ),
                (
                    "event",
                    0.2,
                    "Session time: 2:00 pm on 12 January, 2023.\n"
                    "Dave sold the car he restored last year.",
                ),
            ],
            "When did Dave sell the car he restored last year?",
        )
        self.assertEqual(last_year[0][0], "event")
        lean = retrieve_mod._pin_temporal_action_passages(
            [
                (
                    "jan",
                    0.9,
                    "Session time: 2:00 pm on 20 January, 2023.\n"
                    "Jon talked about reading after work.",
                ),
                (
                    "may",
                    0.2,
                    "Session time: 2:00 pm on 27 May, 2023.\n"
                    'Jon started reading "The Lean Startup".',
                ),
            ],
            'When did Jon start reading "The Lean Startup"?',
        )
        self.assertEqual(lean[0][0], "may")
        opened = retrieve_mod._pin_temporal_action_passages(
            [
                (
                    "jan",
                    0.9,
                    "Session time: 2:00 pm on 20 January, 2023.\n"
                    "Gina lost her job at Door Dash and talked about work.",
                ),
                (
                    "mar",
                    0.2,
                    "Session time: 2:00 pm on 16 March, 2023.\n"
                    "Gina opened her online clothing store.",
                ),
            ],
            "When did Gina open her online clothing store?",
        )
        self.assertEqual(opened[0][0], "mar")
        duration = retrieve_mod._pin_duration_passages(
            [
                (
                    "date",
                    0.9,
                    "Session time: 2:00 pm on 13 September, 2023.\n"
                    "Melanie showed a new painting.",
                ),
                (
                    "span",
                    0.2,
                    "Session time: 2:00 pm on 15 June, 2023.\n"
                    "Melanie has been painting since 2016, about seven years.",
                ),
            ],
            "How long has Melanie been practicing art?",
        )
        self.assertEqual(duration[0][0], "span")
        book_hits = [
            (
                "bio",
                0.9,
                "Session time: 2:00 pm on 20 January, 2023.\n"
                "Jon talked with Gina about work.",
            ),
            (
                "may",
                0.2,
                "Session time: 2:00 pm on 27 May, 2023.\n"
                'Jon started reading "The Lean Startup".',
            ),
        ]
        book_q = 'When did Jon start reading "The Lean Startup"?'
        person_book = retrieve_mod._pin_person_and_focus_passages(book_hits, book_q)
        quoted = retrieve_mod._pin_quoted_title_passages(person_book, book_q)
        self.assertEqual(quoted[0][0], "may")
        earliest_book = retrieve_mod._pin_earliest_passages(book_hits, book_q)
        self.assertEqual(earliest_book[0][0], "may")
        discussed = retrieve_mod._pin_discussed_passages(
            [
                (
                    "bio",
                    0.9,
                    "Session time: 2:00 pm on 25 May, 2023.\n"
                    "Caroline talked about a safe space for people like her.",
                ),
                (
                    "ws",
                    0.2,
                    "Session time: 2:00 pm on 20 October, 2023.\n"
                    "The LGBTQ+ counseling workshop covered therapeutic methods.",
                ),
            ],
            "What was discussed in the LGBTQ+ counseling workshop?",
        )
        self.assertEqual(discussed[0][0], "ws")
        paris = retrieve_mod._pin_question_city_passages(
            [
                (
                    "rome",
                    0.9,
                    "Session time: 2:00 pm on 19 June, 2023.\n"
                    "Jon took a short trip to Rome last week.",
                ),
                (
                    "paris",
                    0.2,
                    "Session time: 2:00 pm on 28 January, 2023.\n"
                    "Jon was in Paris for the weekend.",
                ),
            ],
            "When was Jon in Paris?",
        )
        self.assertEqual(paris[0][0], "paris")
        shia = retrieve_mod._pin_secondary_noun_passages(
            [
                (
                    "bio",
                    0.9,
                    "Session time: 2:00 pm on 20 January, 2023.\n"
                    "Gina talked about fashion class.",
                ),
                (
                    "name",
                    0.2,
                    "Session time: 2:00 pm on 23 July, 2023.\n"
                    "Gina mentioned Shia Labeouf as a style reference.",
                ),
            ],
            "When did Gina mention Shia Labeouf?",
        )
        self.assertEqual(shia[0][0], "name")
        cities = retrieve_mod._diversify_city_list_passages(
            [
                (
                    "rome1",
                    0.9,
                    "Jon went to Rome last week.",
                ),
                (
                    "rome2",
                    0.8,
                    "Jon visited Rome again.",
                ),
                (
                    "paris",
                    0.2,
                    "Jon was in Paris for the weekend.",
                ),
            ],
            "Which cities has Jon visited?",
        )
        self.assertEqual({cities[0][0], cities[1][0]}, {"rome1", "paris"})
        fav = retrieve_mod._pin_favorite_passages(
            [
                (
                    "ballet",
                    0.9,
                    "Gina shared a photo of three girls in ballet costumes.",
                ),
                (
                    "contemp",
                    0.2,
                    "Gina said contemporary is her favorite dance style.",
                ),
            ],
            "What is Gina's favorite style of dance?",
        )
        self.assertEqual(fav[0][0], "contemp")
        top_pick = retrieve_mod._pin_favorite_passages(
            [
                (
                    "ballet",
                    0.9,
                    "Gina shared a photo of three girls in ballet costumes.",
                ),
                (
                    "contemp",
                    0.2,
                    "Gina said contemporary is her top pick. It's so expressive.",
                ),
            ],
            "What is Gina's favorite style of dance?",
        )
        self.assertEqual(top_pick[0][0], "contemp")
        covers = retrieve_mod._pin_image_title_passages(
            [
                (
                    "talk",
                    0.9,
                    "Session time: 2:00 pm on 25 May, 2023.\n"
                    "Melanie talked about books Caroline recommended.",
                ),
                (
                    "cover",
                    0.2,
                    "Session time: 2:00 pm on 3 July, 2023.\n"
                    'Melanie (D7:8): [image query: "Nothing is Impossible" book cover]',
                ),
            ],
            "What books has Melanie read?",
        )
        self.assertEqual(covers[0][0], "cover")
        recommend_cover = retrieve_mod._pin_image_title_passages(
            [
                (
                    "title",
                    0.9,
                    'Caroline loved "Becoming Nicole" by Amy Ellis Nutt. Highly recommend it.',
                ),
                (
                    "cover",
                    0.2,
                    'Melanie (D7:8): [image query: "charlotte\'s web book"]',
                ),
            ],
            "What book did Caroline recommend to Melanie?",
        )
        self.assertEqual(recommend_cover[0][0], "title")
        recommend = retrieve_mod._pin_recommend_title_passages(
            [
                (
                    "cover",
                    0.9,
                    'Melanie (D7:8): [image query: "charlotte\'s web book"]',
                ),
                (
                    "later",
                    0.8,
                    "Been reading that book you recommended a while ago and painting.",
                ),
                (
                    "title",
                    0.2,
                    'Caroline loved "Becoming Nicole" by Amy Ellis Nutt. Highly recommend it.',
                ),
            ],
            "What book did Caroline recommend to Melanie?",
        )
        self.assertEqual(recommend[0][0], "title")
        suggestion = retrieve_mod._recommend_queries(
            "What book did Melanie read from Caroline's suggestion?"
        )
        self.assertTrue(any("recommend" in q.lower() for q in suggestion))
        bought = retrieve_mod._pin_purchase_passages(
            [
                (
                    "talk",
                    0.9,
                    "Melanie talked about her family and pottery.",
                ),
                (
                    "shoes",
                    0.2,
                    "Just got some new shoes, too!",
                ),
                (
                    "figs",
                    0.1,
                    "These figurines I bought yesterday remind me of family love.",
                ),
            ],
            "What items has Melanie bought?",
        )
        self.assertEqual({bought[0][0], bought[1][0]}, {"shoes", "figs"})
        got_some = retrieve_mod._sidecar_ilike_needles(
            "What items has Melanie bought?"
        )
        self.assertTrue(any("got some" in n.lower() or n.lower() == "bought" for n in got_some))
        said = retrieve_mod._pin_say_about_passages(
            [
                (
                    "later",
                    0.9,
                    "Gina (D16:1): Thanks! Hard work pays off eventually.",
                ),
                (
                    "progress",
                    0.2,
                    "Jon (D3:3): Wow, Gina! You found the perfect spot for your store. Way to go, hard work's paying off!",
                ),
            ],
            "What did Jon say about Gina's progress with her store?",
        )
        self.assertEqual(said[0][0], "progress")
        promoted = retrieve_mod._pin_query_needles_passages(
            [
                (
                    "bio",
                    0.9,
                    "Session time: 2:00 pm on 20 January, 2023.\n"
                    "Gina talked about losing her Door Dash job.",
                ),
                (
                    "ads",
                    0.2,
                    "Session time: 2:00 pm on 29 January, 2023.\n"
                    "Gina launched an ad campaign to promote her clothing store.",
                ),
            ],
            retrieve_mod._promote_queries("How did Gina promote her clothes store?"),
        )
        self.assertEqual(promoted[0][0], "ads")
        represent = retrieve_mod._pin_query_needles_passages(
            [
                (
                    "studio",
                    0.9,
                    "Session time: 2:00 pm on 15 June, 2023.\n"
                    "The dancers train at Jon's new studio.",
                ),
                (
                    "fest",
                    0.2,
                    "Session time: 2:00 pm on 8 February, 2023.\n"
                    "The dancers in the photo are performing at the festival.",
                ),
            ],
            retrieve_mod._represent_for_queries(
                "What do the dancers in the photo represent?"
            ),
        )
        self.assertEqual(represent[0][0], "fest")
        floor = retrieve_mod._pin_query_needles_passages(
            [
                (
                    "bounce",
                    0.9,
                    "Jon wants a good dance floor with enough bounce.",
                ),
                (
                    "marley",
                    0.2,
                    "Jon is looking for Marley flooring in his dance studio.",
                ),
            ],
            retrieve_mod._looking_for_queries(
                "What kind of flooring is Jon looking for in his dance studio?"
            ),
        )
        self.assertEqual(floor[0][0], "marley")
        bought = retrieve_mod._what_did_person_queries(
            "What items has Melanie bought?"
        )
        self.assertTrue(any("bought" in q.lower() for q in bought))
        found = retrieve_mod._pin_query_needles_passages(
            [
                (
                    "fashion",
                    0.9,
                    "Gina found a cool new fashion piece for the store.",
                ),
                (
                    "spot",
                    0.2,
                    "On 1 February, 2023 Gina found the perfect spot for her clothing store.",
                ),
            ],
            retrieve_mod._found_with_queries(
                "What did Gina find for her clothing store on 1 February, 2023?"
            ),
        )
        self.assertEqual(found[0][0], "spot")
        clay = retrieve_mod._clause_modifier_needles(
            "What kind of pot did Mel and her kids make with clay?"
        )
        self.assertTrue(any("clay" in n.lower() for n in clay))
        self.assertTrue(any("kids" in n.lower() for n in clay))
        latest = retrieve_mod._pin_latest_passages(
            [
                (
                    "may",
                    0.9,
                    "Session time: 2:00 pm on 24 May, 2023.\nTalked about the beach.",
                ),
                (
                    "dec",
                    0.2,
                    "Session time: 2:00 pm on 9 December, 2023.\nPlanned a beach trip.",
                ),
            ],
            "When did Evan and Sam planned a trip to the beach together?",
        )
        self.assertEqual(latest[0][0], "dec")
        check_out = retrieve_mod._check_out_queries(
            "What did Evan suggest Sam to check out for insights into his dream?"
        )
        self.assertTrue(any("dream" in q.lower() for q in check_out))
        relaxing = retrieve_mod._relaxing_about_queries(
            "What did Evan find relaxing about his road trip to Jasper?"
        )
        self.assertTrue(any("jasper" in q.lower() for q in relaxing))
        span_pool = retrieve_mod._date_hits_from_pool(
            {
                "brazil": (
                    "Session time: 4:00 pm on 28 August, 2023.\n"
                    "Jolene is in Rio de Janeiro, Brazil."
                ),
                "early": (
                    "Session time: 2:00 pm on 4 August, 2023.\n"
                    "Neighborhood yoga class."
                ),
                "thai": (
                    "Session time: 2:00 pm on 15 June, 2023.\n"
                    "Meditation retreat in Thailand."
                ),
            },
            {"brazil": 0.2, "early": 0.5, "thai": 0.9},
            "Which country was Jolene located in during the last week of August 2023?",
        )
        span_ids = [hit[0] for hit in span_pool]
        self.assertEqual(span_ids[0], "brazil")
        self.assertLess(span_ids.index("brazil"), span_ids.index("early"))
        self.assertNotIn("thai", span_ids)
        mid = retrieve_mod._half_of_month_queries(
            "Which classes did Evan join in mid-August 2023?"
        )
        self.assertTrue(any("mid august" in q.lower() for q in mid))
        beginning = retrieve_mod._half_of_month_queries(
            "What kind of project was Jolene working on in the beginning of January 2023?"
        )
        self.assertTrue(any("early january" in q.lower() for q in beginning))
        country = retrieve_mod._location_queries(
            "Which country was Jolene located in during the last week of August 2023?"
        )
        self.assertTrue(any("country" in q.lower() for q in country))
        self.assertTrue(any("jolene" in q.lower() for q in country))
        self.assertTrue(any("2023" in q for q in country))
        frequent = retrieve_mod._location_queries(
            "which country has Tim visited most frequently in his travels?"
        )
        self.assertTrue(any("tim" in q.lower() and "visited" in q.lower() for q in frequent))
        self.assertTrue(any("frequent" in q.lower() for q in frequent))
        staying = retrieve_mod._location_queries(
            "Which city in Ireland will Tim be staying in during his semester abroad?"
        )
        self.assertTrue(any(q.lower() == "ireland" for q in staying))
        self.assertTrue(any("tim" in q.lower() and "ireland" in q.lower() for q in staying))
        turtle_pool = retrieve_mod._count_noun_hits_from_pool(
            {
                "s1": "Session id: session_1.\nNate said one of the turtles is recovering.",
                "s2": "Session id: session_2.\nNate adopted two more turtles last month.",
                "s3": "Session id: session_3.\nNate talked about a movie.",
            },
            {"s1": 0.9, "s2": 0.2, "s3": 0.1},
            "How many turtles does Nate have?",
        )
        self.assertEqual({hit[0] for hit in turtle_pool}, {"s1", "s2"})
        hobby = retrieve_mod._new_hobby_queries(
            "What new hobby did James become interested in on 9 July, 2022?"
        )
        self.assertTrue(any("new hobby" in q.lower() for q in hobby))
        take_up = retrieve_mod._new_hobby_queries(
            "Which new activity does Sam take up in October 2023?"
        )
        self.assertTrue(any("sam" in q.lower() for q in take_up))
        pick_up = retrieve_mod._new_hobby_queries(
            "Which hobby did Dave pick up in October 2023?"
        )
        self.assertTrue(any("dave" in q.lower() and "hobby" in q.lower() for q in pick_up))
        self.assertTrue(any("sam" in q.lower() and "take up" in q.lower() for q in take_up))
        ailment = retrieve_mod._ailment_queries(
            "Which ailment does Sam have to face due to his weight?"
        )
        self.assertTrue(any("sam" in q.lower() and "weight" in q.lower() for q in ailment))
        inspired = retrieve_mod._inspired_queries(
            "What inspired James to create the game character in the virtual world?"
        )
        self.assertTrue(any("inspired" in q.lower() for q in inspired))
        design = retrieve_mod._design_queries(
            "What did Jolene design inspired by their love for space and engines?"
        )
        self.assertTrue(any("jolene" in q.lower() and "design" in q.lower() for q in design))
        self.assertTrue(any("space" in q.lower() for q in design))
        game = retrieve_mod._suggest_game_queries(
            "What game did Jolene suggest as an awesome open-world game for the Nintendo Switch?"
        )
        self.assertTrue(any("nintendo switch" in q.lower() for q in game))
        self.assertTrue(any("open-world" in q.lower() or "open world" in q.lower() for q in game))
        cards = retrieve_mod._colored_cards_queries(
            "What is the game with different colored cards that was John talking about with James?"
        )
        self.assertTrue(any("colored cards" in q.lower() for q in cards))
        board = retrieve_mod._board_game_queries(
            "What is the board game where you have to find the imposter that John mentions to James?"
        )
        self.assertTrue(any("board game" in q.lower() for q in board))
        self.assertTrue(any("imposter" in q.lower() for q in board))
        pooled = retrieve_mod._entity_hits_from_pool(
            {
                "dogs": "Audrey's four mutts without the missing name.",
                "breeder": "Audrey got Pixie from a breeder last spring.",
            },
            {"dogs": 0.1, "breeder": 0.9},
            "Where did Audrey get Pixie from?",
        )
        self.assertEqual([hit[0] for hit in pooled], ["breeder"])
        gap = retrieve_mod._gap_fill_hits_from_pool(
            {
                "dogs": "Audrey's four mutts without the missing name.",
                "breeder": "Audrey got Pixie from a breeder last spring.",
                "walk": "Audrey walks the dogs for about an hour.",
            },
            {"dogs": 0.1, "breeder": 0.9, "walk": 0.2},
            "Where did Audrey get Pixie from?",
            [("dogs", 0.1, "Audrey's four mutts without the missing name.")],
        )
        self.assertEqual([hit[0] for hit in gap], ["breeder"])
        filled = retrieve_mod._gap_fill_hits_from_pool(
            {
                "breeder": "Audrey got Pixie from a breeder last spring.",
            },
            {"breeder": 0.9},
            "Where did Audrey get Pixie from?",
            [("breeder", 0.9, "Audrey got Pixie from a breeder last spring.")],
        )
        self.assertEqual(filled, [])

    def test_list_questions_skip_keep_term_drop(self):
        from src.services.api.controllers import retrieve as retrieve_mod

        self.assertTrue(
            retrieve_mod._list_question_keeps_all_passages(
                "What items does John collect?"
            )
        )
        self.assertTrue(
            retrieve_mod._list_question_keeps_all_passages(
                "How many turtles does Nate have?"
            )
        )
        self.assertTrue(
            retrieve_mod._list_question_keeps_all_passages(
                "What books has Nate read?"
            )
        )
        self.assertTrue(
            retrieve_mod._list_question_keeps_all_passages(
                "What advice does Gina give to Jon about running a successful business?"
            )
        )
        self.assertTrue(
            retrieve_mod._list_question_keeps_all_passages(
                "How did Gina promote her clothes store?"
            )
        )
        self.assertTrue(
            retrieve_mod._list_question_keeps_all_passages(
                "What did John buy last year?"
            )
        )
        self.assertTrue(
            retrieve_mod._list_question_keeps_all_passages(
                "What kind of classes has James joined?"
            )
        )
        self.assertTrue(
            retrieve_mod._list_question_keeps_all_passages(
                "What kind of activities did John and his mates from the online group do?"
            )
        )
        self.assertFalse(
            retrieve_mod._list_question_keeps_all_passages(
                "What kind of art does Caroline make?"
            )
        )
        self.assertTrue(
            retrieve_mod._list_question_keeps_all_passages(
                "What are some of the personalities of Audrey's four fur babies?"
            )
        )
        self.assertTrue(
            retrieve_mod._list_question_keeps_all_passages(
                "What shared activities do Dave and Calvin have?"
            )
        )
        self.assertTrue(
            retrieve_mod._list_question_keeps_all_passages(
                "What are John and James' favorite games?"
            )
        )
        self.assertTrue(
            retrieve_mod._list_question_keeps_all_passages(
                "How often does Audrey take her pups to the park for practice?"
            )
        )
        game_type = retrieve_mod._kind_style_queries(
            'What is the type of game "Xenoblade Chronicles" that Nate is playing?'
        )
        self.assertTrue(any("type of game" in q.lower() or q.lower() == "game" for q in game_type))
        type_show = retrieve_mod._kind_style_queries(
            "What type of show did Nate host where he taught vegan ice cream recipes?"
        )
        self.assertTrue(any("nate" in q.lower() and "show" in q.lower() for q in type_show))
        self.assertTrue(
            retrieve_mod._list_question_keeps_all_passages(
                "What instruments does Melanie play?"
            )
        )
        self.assertTrue(
            retrieve_mod._list_question_keeps_all_passages(
                "What subject have Caroline and Melanie both painted?"
            )
        )
        self.assertTrue(
            retrieve_mod._list_question_keeps_all_passages(
                "What LGBTQ+ events has Caroline participated in?"
            )
        )
        self.assertTrue(
            retrieve_mod._list_question_keeps_all_passages(
                "Which events has Jon participated in to promote his business venture?"
            )
        )
        self.assertTrue(
            retrieve_mod._list_question_keeps_all_passages(
                "What martial arts do John and Maria practice?"
            )
        )
        self.assertTrue(
            retrieve_mod._list_question_keeps_all_passages(
                "What type of volunteering do they do?"
            )
        )
        self.assertTrue(
            retrieve_mod._list_question_keeps_all_passages(
                "What are Joanna's hobbies?"
            )
        )
        self.assertTrue(
            retrieve_mod._list_question_keeps_all_passages(
                "What bands does Dave like?"
            )
        )
        self.assertTrue(
            retrieve_mod._list_question_keeps_all_passages(
                "What kinds of things did Evan have broken?"
            )
        )
        self.assertTrue(
            retrieve_mod._list_question_keeps_all_passages(
                "What indoor activities does Andrew enjoy?"
            )
        )
        self.assertTrue(
            retrieve_mod._list_question_keeps_all_passages(
                "what are John's goals with regards to his basketball career?"
            )
        )
        self.assertTrue(
            retrieve_mod._list_question_keeps_all_passages(
                "Which places or events have John and James planned to meet at?"
            )
        )
        self.assertTrue(
            retrieve_mod._list_question_keeps_all_passages(
                "What symbolic gifts do Deborah and Jolene have from their mothers?"
            )
        )
        self.assertTrue(
            retrieve_mod._list_question_keeps_all_passages(
                "What items did Calvin buy in March 2023?"
            )
        )
        self.assertFalse(
            retrieve_mod._list_question_keeps_all_passages(
                "When did Caroline draw a self-portrait?"
            )
        )
        self.assertEqual(
            retrieve_mod._list_passage_budget(16, "What items does John collect?"),
            32,
        )
        self.assertEqual(
            retrieve_mod._list_passage_budget(
                16, "When did Caroline draw a self-portrait?"
            ),
            16,
        )
        self.assertEqual(
            retrieve_mod._list_passage_budget(
                16,
                "How many days are there between when I need to integrate "
                "the translation API and my sprint review?",
            ),
            32,
        )
        self.assertEqual(
            retrieve_mod._list_passage_budget(
                16,
                "Walk me through the order I brought up the translation API.",
            ),
            20,
        )
        self.assertEqual(
            retrieve_mod._list_passage_budget(
                16,
                "How did my discussions progress in order? "
                "Mention ONLY and ONLY ten items.",
            ),
            28,
        )
        self.assertEqual(
            retrieve_mod._list_passage_budget(
                16,
                "Can you provide a thorough summary of the entire process "
                "involved in developing the chatbot, covering all the key "
                "challenges?",
            ),
            32,
        )
        remainders = [
            (
                "a",
                0.1,
                "Session id: session_5.\nTaking a walk around is a great way to destress.",
            ),
            (
                "b",
                0.2,
                "Session id: session_5.\nI immerse myself in concerts or my favorite albums.",
            ),
            (
                "c",
                0.3,
                "Session id: session_8.\nNah, haven't gone hiking recently.",
            ),
        ]
        dropped = retrieve_mod._diversify_passages_by_session(
            remainders, 2, recency_weight=0.0
        )
        self.assertEqual(len(dropped), 2)
        self.assertTrue(any("hiking" in hit[2] for hit in dropped))
        self.assertFalse(any("favorite albums" in hit[2] for hit in dropped))
        kept = retrieve_mod._diversify_passages_by_session(
            remainders, 2, recency_weight=0.0, keep_session_remainders=True
        )
        self.assertEqual(len(kept), 2)
        self.assertTrue(any("favorite albums" in hit[2] for hit in kept))
        creating = retrieve_mod._creating_for_queries(
            "What is Nate creating for YouTube on 9 November, 2022?"
        )
        self.assertTrue(any("youtube" in q.lower() for q in creating))
        recs = retrieve_mod._recommend_queries(
            "What recommendations has Nate received from Joanna?"
        )
        lang = retrieve_mod._besides_queries(
            "What language does Tim know besides German?"
        )
        self.assertTrue(any("tim" in q.lower() and "language" in q.lower() for q in lang))
        acquire = retrieve_mod._help_acquire_queries(
            "What did the donations help John's community acquire on 16 August, 2023?"
        )
        self.assertTrue(any("donation" in q.lower() for q in acquire))
        invite = retrieve_mod._invite_queries(
            "Who did Nate plan to invite to his gaming party in June 2022?"
        )
        self.assertTrue(any("gaming party" in q.lower() for q in invite))
        got = retrieve_mod._got_from_queries("Where did Audrey get Pixie from?")
        self.assertTrue(any("pixie" in q.lower() for q in got))
        place = retrieve_mod._photo_place_queries(
            "Where did Tim capture the photography of the sunset over the mountain range?"
        )
        self.assertTrue(any("sunset" in q.lower() for q in place))
        advice_yt = retrieve_mod._advice_queries(
            "What advice does Joanna give to Nate about making YouTube videos?"
        )
        self.assertTrue(any("youtube" in q.lower() for q in advice_yt))
        inspire_pic = retrieve_mod._inspired_queries(
            "What inspired Joanna to take a picture of the sunset in the field near Fort Wayne?"
        )
        self.assertTrue(any("sunset" in q.lower() or "picture" in q.lower() for q in inspire_pic))
        encourage = retrieve_mod._encouragement_queries(
            "What encouragement does Nate give to Joanna after her setback?"
        )
        self.assertTrue(any("nate" in q.lower() and "encourage" in q.lower() for q in encourage))
        motivated = retrieve_mod._motivated_queries(
            "What motivated Maria and John to discuss potential solutions for their community on 7 July, 2023?"
        )
        self.assertTrue(any("discuss" in q.lower() for q in motivated))
        pets = retrieve_mod._pet_discomfort_queries(
            "What pets wouldn't cause any discomfort to Joanna?"
        )
        self.assertTrue(any("joanna" in q.lower() and "pet" in q.lower() for q in pets))
        self.assertTrue(any(q.lower() == "pets" for q in pets))
        self.assertFalse(any("allergic" in q.lower() for q in pets))
        foods = retrieve_mod._pet_discomfort_queries(
            "What foods wouldn't upset Sam's stomach?"
        )
        self.assertTrue(any("foods" in q.lower() for q in foods))
        self.assertTrue(any("sam" in q.lower() and "food" in q.lower() for q in foods))
        church = retrieve_mod._new_hobby_queries(
            "What activity did Maria take up with her friends from church in August 2023?"
        )
        self.assertTrue(any("church" in q.lower() for q in church))
        tart_photo = retrieve_mod._photo_that_has_queries(
            "What dessert did Joanna share a photo of that has an almond flour crust, chocolate ganache, and fresh raspberries?"
        )
        self.assertTrue(any("almond flour" in q.lower() for q in tart_photo))
        self.assertTrue(any("ganache" in q.lower() for q in tart_photo))
        tart_q = (
            "What dessert did Joanna share a photo of that has an almond "
            "flour crust, chocolate ganache, and fresh raspberries?"
        )
        tart_needles = retrieve_mod._clause_modifier_needles(tart_q)
        self.assertIn("almond", tart_needles)
        self.assertIn("ganache", tart_needles)
        self.assertIn("raspberries", tart_needles)
        self.assertNotIn("photo", tart_needles)
        vegan_q = (
            "What type of show did Nate host where he taught vegan ice cream recipes?"
        )
        vegan_needles = retrieve_mod._clause_modifier_needles(vegan_q)
        self.assertIn("vegan", vegan_needles)
        self.assertIn("cream", vegan_needles)
        kids_q = (
            "What did John do the week before August 3, 2023 involving his kids?"
        )
        self.assertIn("kids", retrieve_mod._clause_modifier_needles(kids_q))
        letter_q = (
            "What did Joanna receive from her brother that brought back childhood memories?"
        )
        self.assertIn(
            "childhood", retrieve_mod._clause_modifier_needles(letter_q)
        )
        tart_pool = retrieve_mod._clause_hits_from_pool(
            {
                "cake": (
                    "Session id: session_9.\n"
                    "Joanna shared a dairy-free chocolate cake with strawberries."
                ),
                "tart": (
                    "Session id: session_4.\n"
                    "Almond flour crust, chocolate ganache, and fresh raspberries."
                ),
            },
            {"cake": 0.9, "tart": 0.2},
            tart_q,
        )
        self.assertEqual({hit[0] for hit in tart_pool}, {"tart"})
        camp_q = "What did Evan share a photo of that was taken on a camping trip?"
        camp_pool = retrieve_mod._clause_hits_from_pool(
            {
                "lake": (
                    "Session id: session_9.\n"
                    "Evan shared a photo of a lake from the road trip."
                ),
                "kayak": (
                    "Session id: session_4.\n"
                    "Evan shared a kayak photo from a camping trip."
                ),
            },
            {"lake": 0.9, "kayak": 0.2},
            camp_q,
        )
        self.assertEqual({hit[0] for hit in camp_pool}, {"kayak"})
        career = retrieve_mod._career_wise_queries(
            "Was the first half of September 2022 a good month career-wise for Nate and Joanna? Answer yes or no."
        )
        self.assertTrue(any("nate" in q.lower() and "career" in q.lower() for q in career))
        self.assertTrue(any("joanna" in q.lower() and "recommend" in q.lower() for q in recs))
        holiday = retrieve_mod._holiday_queries(
            "Around which US holiday did Maria get into a car accident?"
        )
        self.assertTrue(any("holiday" in q.lower() for q in holiday))
        self.assertTrue(any("car accident" in q.lower() for q in holiday))
        endorse = retrieve_mod._endorsement_queries(
            "Which outdoor gear company likely signed up John for an endorsement deal?"
        )
        self.assertTrue(any("endorsement" in q.lower() for q in endorse))
        self.assertTrue(any("outdoor gear" in q.lower() for q in endorse))
        self.assertGreaterEqual(retrieve_mod._PASSAGE_K, 40)
        park = retrieve_mod._national_park_queries(
            "Which national park could Audrey and Andrew be referring to in their conversations?"
        )
        self.assertTrue(any("national park" in q.lower() for q in park))
        pursue = retrieve_mod._pursuing_queries(
            "Which recreational activity was James pursuing on March 16, 2022?"
        )
        self.assertTrue(any("james" in q.lower() for q in pursue))
        tickets = retrieve_mod._book_tickets_queries(
            "Which country did James book tickets for in July 2022?"
        )
        self.assertTrue(any("tickets" in q.lower() for q in tickets))
        related = retrieve_mod._related_locations_queries(
            "Which Star Wars-related locations would Tim enjoy during his visit to Ireland?"
        )
        self.assertTrue(any("star wars" in q.lower() for q in related))
        stim = retrieve_mod._stimulates_queries(
            "Which activity helps Nate escape and stimulates his imagination?"
        )
        self.assertTrue(any("nate" in q.lower() and "escape" in q.lower() for q in stim))
        seminars = retrieve_mod._conducting_queries(
            "What type of seminars is John conducting?"
        )
        self.assertTrue(any("conducting" in q.lower() for q in seminars))
        self.assertTrue(any("john" in q.lower() and "seminars" in q.lower() for q in seminars))

    def test_dedupe_hits_keeps_one_chunk_per_session(self):
        from src.services.api.controllers import retrieve as retrieve_mod

        hits = [
            ("a1", 0.1, "Session id: session_1.\nGina lost her Door Dash job."),
            ("a2", 0.2, "Session id: session_1.\nGina lost her Door Dash job."),
            ("b1", 0.3, "Session id: session_2.\nJon went to Paris yesterday."),
            ("a3", 0.4, "Session id: session_1.\nGina lost her Door Dash job."),
            (
                "c1",
                0.5,
                "Session id: session_8.\nLast Fri we went to a pottery workshop.",
            ),
            (
                "c2",
                0.6,
                "Session id: session_8.\nWe even went on another camping trip.",
            ),
        ]
        deduped = retrieve_mod._dedupe_hits_by_session(hits)
        self.assertEqual([hit[0] for hit in deduped], ["a1", "b1", "c1", "c2"])
        collapsed = retrieve_mod._collapse_ids_by_session(
            ["a1", "a2", "b1", "a3", "c1", "c2"],
            {hit[0]: hit[2] for hit in hits},
        )
        self.assertEqual(collapsed, ["a1", "b1", "c1", "c2"])

    def test_sidecar_ilike_needles_include_forced_literals(self):
        from src.services.api.controllers import retrieve as retrieve_mod

        span = retrieve_mod._sidecar_ilike_needles(
            "How many days are there between when I need to integrate "
            "the translation API and my sprint review?"
        )
        joined = " ".join(span).lower()
        self.assertIn("translation api", joined)
        self.assertIn("sprint review", joined)
        tart = retrieve_mod._sidecar_ilike_needles(
            "When did Joanna make a chocolate tart with raspberries?"
        )
        self.assertTrue(any("chocolate tart" in n.lower() for n in tart))
        turtles = retrieve_mod._sidecar_ilike_needles(
            "How many turtles does Nate have?"
        )
        self.assertTrue(any(n.lower() == "turtles" for n in turtles))
        ferraris = retrieve_mod._sidecar_ilike_needles(
            "How many Ferraris does Calvin own?"
        )
        self.assertTrue(any(n.lower() == "ferrari" for n in ferraris))
        pets = retrieve_mod._sidecar_ilike_needles(
            "What pets wouldn't cause any discomfort to Joanna?"
        )
        self.assertTrue(any(n.lower() == "pets" for n in pets))
        clay = retrieve_mod._sidecar_ilike_needles(
            "What kind of pot did Mel and her kids make with clay?"
        )
        self.assertTrue(any(n.lower() == "kids" for n in clay))
        self.assertTrue(any(n.lower() == "clay" for n in clay))
        workshop = retrieve_mod._sidecar_ilike_needles(
            "What was discussed in the LGBTQ+ counseling workshop?"
        )
        self.assertTrue(any(n.lower() == "counseling" for n in workshop))
        conducting = retrieve_mod._sidecar_ilike_needles(
            "What type of seminars is John conducting?"
        )
        self.assertTrue(any(n.lower() == "conducting" for n in conducting))
        dancers = retrieve_mod._sidecar_ilike_needles(
            "What do the dancers in the photo represent?"
        )
        self.assertTrue(any("dancer" in n.lower() for n in dancers))
        self.assertTrue(any("festival" in n.lower() for n in dancers))
        audition = retrieve_mod._sidecar_ilike_needles(
            "When did Joanna have an audition for a writing gig?"
        )
        self.assertTrue(any(n.lower() == "audition" for n in audition))
        mentor = retrieve_mod._sidecar_ilike_needles(
            "When did Jon receive mentorship to promote his venture?"
        )
        self.assertTrue(any("mentorship" in n.lower() for n in mentor))
        sunset = retrieve_mod._sidecar_ilike_needles(
            "Where did Tim capture the photography of the sunset over the mountain range?"
        )
        self.assertTrue(any("sunset" in n.lower() for n in sunset))
        holiday = retrieve_mod._sidecar_ilike_needles(
            "Around which US holiday did Maria get into a car accident?"
        )
        self.assertTrue(any("holiday" in n.lower() for n in holiday))
        self.assertTrue(any("accident" in n.lower() for n in holiday))
        portrait = retrieve_mod._sidecar_ilike_needles(
            "When did Caroline draw a self-portrait?"
        )
        self.assertTrue(any("self-portrait" in n.lower() for n in portrait))
        paris = retrieve_mod._sidecar_ilike_needles("When was Jon in Paris?")
        self.assertTrue(any("paris" in n.lower() for n in paris))
        lean = retrieve_mod._sidecar_ilike_needles(
            'When did Jon start reading "The Lean Startup"?'
        )
        self.assertTrue(any("lean startup" in n.lower() for n in lean))
        dated = retrieve_mod._sidecar_ilike_needles(
            "What did Gina find for her clothing store on 1 February, 2023?"
        )
        self.assertTrue(any("february" in n.lower() for n in dated))
        camping = retrieve_mod._sidecar_ilike_needles(
            "When is Melanie planning on going camping?"
        )
        self.assertTrue(any("camping" in n.lower() for n in camping))
        doordash = retrieve_mod._sidecar_ilike_needles(
            "When Gina has lost her job at Door Dash?"
        )
        self.assertTrue(
            any("door dash" in n.lower() or "doordash" in n.lower() for n in doordash)
        )
        meetup = retrieve_mod._sidecar_ilike_needles(
            "When did Caroline meet up with her friends, family, and mentors?"
        )
        self.assertTrue(any("meet" in n.lower() for n in meetup))
        self.assertTrue(any("met up" in n.lower() for n in meetup))
        instruments = retrieve_mod._sidecar_ilike_needles(
            "What instruments does Melanie play?"
        )
        self.assertTrue(any("play" in n.lower() for n in instruments))
        destress = retrieve_mod._sidecar_ilike_needles(
            "How do Jon and Gina both like to destress?"
        )
        self.assertTrue(any("destress" in n.lower() for n in destress))
        self.assertTrue(any("stress relief" in n.lower() for n in destress))
        self.assertTrue(any("danc" in n.lower() for n in destress))
        practicing = retrieve_mod._sidecar_ilike_needles(
            "How long has Melanie been practicing art?"
        )
        self.assertTrue(
            any("creating art" in n.lower() or n.lower() == "art" for n in practicing)
        )
        cities = retrieve_mod._sidecar_ilike_needles("Which cities has Jon visited?")
        self.assertTrue(any("been to" in n.lower() or n.lower() == "visit" for n in cities))
        fam = retrieve_mod._sidecar_ilike_needles(
            "What activities has Melanie done with her family?"
        )
        self.assertTrue(any(n.lower() == "fam" for n in fam))
        promote = retrieve_mod._sidecar_ilike_needles(
            "How did Gina promote her clothes store?"
        )
        self.assertTrue(any("local artist" in n.lower() for n in promote))
        self.assertTrue(any("limited edition" in n.lower() for n in promote))
        jon_events = retrieve_mod._sidecar_ilike_needles(
            "Which events has Jon participated in to promote his business venture?"
        )
        self.assertTrue(any(n.lower() == "fair" for n in jon_events))
        self.assertTrue(any("dance competition" in n.lower() for n in jon_events))
        martial = retrieve_mod._sidecar_ilike_needles(
            "What martial arts do John and Maria practice?"
        )
        self.assertTrue(any("taekwondo" in n.lower() for n in martial))
        self.assertTrue(any("kickboxing" in n.lower() for n in martial))
        volunteer = retrieve_mod._sidecar_ilike_needles(
            "What type of volunteering do they do?"
        )
        self.assertTrue(any("volunteer" in n.lower() for n in volunteer))
        self.assertTrue(any("homeless shelter" in n.lower() for n in volunteer))
        europe = retrieve_mod._sidecar_ilike_needles(
            "What European countries has Maria been to?"
        )
        self.assertTrue(any("spain" in n.lower() for n in europe))
        self.assertTrue(any("england" in n.lower() for n in europe))
        desserts = retrieve_mod._sidecar_ilike_needles(
            "What desserts has Maria made?"
        )
        self.assertTrue(any("peach cobbler" in n.lower() for n in desserts))
        kids = retrieve_mod._sidecar_ilike_needles(
            "What are the names of John's children?"
        )
        self.assertTrue(any("kyle" in n.lower() for n in kids))
        hobbies = retrieve_mod._sidecar_ilike_needles("What are Joanna's hobbies?")
        self.assertTrue(any("hanging with" in n.lower() for n in hobbies))
        interests = retrieve_mod._sidecar_ilike_needles(
            "What kind of interests do Joanna and Nate share?"
        )
        self.assertTrue(any("dairy-free dessert" in n.lower() for n in interests))
        self.assertTrue(any("dessert recipe" in n.lower() for n in interests))
        dave_hobbies = retrieve_mod._sidecar_ilike_needles(
            "What are Dave's hobbies other than fixing cars?"
        )
        self.assertTrue(any("gone hiking" in n.lower() for n in dave_hobbies))
        self.assertTrue(any(n.lower() == "hiking" for n in dave_hobbies))
        self.assertTrue(any("photography" in n.lower() for n in dave_hobbies))
        mother = retrieve_mod._sidecar_ilike_needles(
            "What were Deborah's mother's hobbies?"
        )
        self.assertTrue(any("her hobbies" in n.lower() for n in mother))
        self.assertTrue(any("passion for cooking" in n.lower() for n in mother))
        lgbtq = retrieve_mod._sidecar_ilike_needles(
            "What LGBTQ+ events has Caroline participated in?"
        )
        self.assertTrue(any("pride parade" in n.lower() for n in lgbtq))
        self.assertTrue(any("support group" in n.lower() for n in lgbtq))
        design = retrieve_mod._sidecar_ilike_needles(
            "What did Gina design for her store?"
        )
        self.assertTrue(any("space i designed" in n.lower() for n in design))
        cities_clip = retrieve_mod._clip_span_needles(
            "Which cities has Jon visited?"
        )
        self.assertTrue(any(n.lower() == "been to" for n in cities_clip))
        opening = retrieve_mod._sidecar_ilike_needles(
            "What does Jon plan to do at the grand opening of his dance studio?"
        )
        self.assertTrue(any("savor" in n.lower() for n in opening))
        rec = retrieve_mod._sidecar_ilike_needles(
            "What book did Caroline recommend to Melanie?"
        )
        self.assertTrue(any("highly recommend" in n.lower() for n in rec))
        rec_clip = retrieve_mod._clip_span_needles(
            "What book did Caroline recommend to Melanie?"
        )
        self.assertTrue(any("highly recommend" in n.lower() for n in rec_clip))
        self.assertFalse(any(n.lower() == "melanie" for n in rec_clip))
        suggest_clip = retrieve_mod._clip_span_needles(
            "What book did Melanie read from Caroline's suggestion?"
        )
        self.assertTrue(any("highly recommend" in n.lower() for n in suggest_clip))
        self.assertFalse(any(n.lower() == "caroline" for n in suggest_clip))
        self.assertFalse(any(n.lower() == "from" for n in suggest_clip))
        self.assertFalse(
            any("caroline" in n.lower() for n in suggest_clip)
        )
        self.assertNotIn(
            "melanie",
            retrieve_mod._question_city_names(
                "What book did Caroline recommend to Melanie?"
            ),
        )
        rec_body = (
            "Session id: session_7.\n"
            "Melanie (D7:8): This book I read last year reminds me to pursue my dreams.\n"
            + ("Melanie talks about mental health. " * 40)
            + 'Caroline (D7:11): I loved "Becoming Nicole" by Amy Ellis Nutt. Highly recommend it.\n'
        )
        rec_clip_body = retrieve_mod._clip_passage_to_budget(
            rec_body,
            90,
            needles=retrieve_mod._clip_span_needles(
                "What book did Caroline recommend to Melanie?"
            ),
        )
        self.assertIn("nicole", rec_clip_body.lower())
        bands = retrieve_mod._sidecar_ilike_needles("What bands does Dave like?")
        self.assertTrue(any("headlined" in n.lower() for n in bands))
        broken = retrieve_mod._sidecar_ilike_needles(
            "What kinds of things did Evan have broken?"
        )
        self.assertTrue(any("broke down" in n.lower() for n in broken))
        self.assertFalse(any("prius" in n.lower() for n in broken))
        indoor = retrieve_mod._sidecar_ilike_needles(
            "What indoor activities does Andrew enjoy?"
        )
        self.assertTrue(any("board games" in n.lower() for n in indoor))
        self.assertTrue(any("pet shelter" in n.lower() for n in indoor))
        dinner = retrieve_mod._sidecar_ilike_needles(
            "Who did Maria have dinner with on May 3, 2023?"
        )
        self.assertTrue(any(n.lower() == "mom" for n in dinner))
        places = retrieve_mod._sidecar_ilike_needles(
            "What kind of places have Andrew and his girlfriend checked out around the city?"
        )
        self.assertTrue(any("cafe" in n.lower() for n in places))
        pets = retrieve_mod._sidecar_ilike_needles(
            "Do both James and John have pets?"
        )
        self.assertTrue(any(n.lower() in {"dog", "cat", "my pet"} for n in pets))
        instruments = retrieve_mod._play_instrument_queries(
            "What instruments does Melanie play?"
        )
        self.assertTrue(any(n.lower() == "playing my" for n in instruments))
        self.assertTrue(any(n.lower() == "play the" for n in instruments))
        self.assertFalse(any(n.lower() == "play" for n in instruments))
        gym = retrieve_mod._sidecar_ilike_needles(
            "When did Jon start to go to the gym?"
        )
        self.assertTrue(any(n.lower() == "gym" for n in gym))
        hike = retrieve_mod._sidecar_ilike_needles(
            "When did Caroline encounter people on a hike and have a negative experience?"
        )
        self.assertTrue(any("hike" in n.lower() for n in hike))
        career = retrieve_mod._sidecar_ilike_needles(
            "Would Caroline pursue writing as a career option?"
        )
        self.assertTrue(any("writing" in n.lower() for n in career))
        painted = retrieve_mod._sidecar_ilike_needles(
            "What subject have Caroline and Melanie both painted?"
        )
        self.assertTrue(any("painted" in n.lower() for n in painted))
        poetry = retrieve_mod._sidecar_ilike_needles(
            "What was the poetry reading that Caroline attended about?"
        )
        self.assertTrue(any("poetry" in n.lower() for n in poetry))
        busy = retrieve_mod._sidecar_ilike_needles(
            "What does Melanie do to keep herself busy during her pottery break?"
        )
        self.assertTrue(any("pottery" in n.lower() for n in busy))
        journey = retrieve_mod._sidecar_ilike_needles(
            "How do Melanie and Caroline describe their journey through life together?"
        )
        self.assertTrue(any("journey" in n.lower() for n in journey))
        self.assertLessEqual(len(tart), retrieve_mod._SIDECAR_ILIKE_CAP)
        buried = retrieve_mod._union_front(
            retrieve_mod._sidecar_hits_from_pool(
                {
                    "late": "Session id: session_18.\nJon talked about Rome and dance.",
                    "paris": (
                        "Session id: session_2.\n"
                        "Oh, I've been to Paris yesterday! It was sooo cool."
                    ),
                },
                {"late": 0.1, "paris": 0.9},
                retrieve_mod._sidecar_ilike_needles("When was Jon in Paris?"),
            ),
            [
                ("late", 0.1, "Session id: session_18.\nJon talked about Rome and dance."),
            ],
        )
        self.assertEqual(buried[0][0], "paris")
        flooring = retrieve_mod._sidecar_hits_from_pool(
            {
                "studio": (
                    "Session id: session_17.\n"
                    "How's the dance studio? Last week the dancers trained."
                ),
                "marley": (
                    "Session id: session_2.\n"
                    "Jon is looking for Marley flooring in his dance studio."
                ),
            },
            {"studio": 0.1, "marley": 0.9},
            retrieve_mod._sidecar_ilike_needles(
                "What kind of flooring is Jon looking for in his dance studio?"
            ),
        )
        self.assertEqual(flooring[0][0], "marley")
        goals_needles = retrieve_mod._sidecar_ilike_needles(
            "What are John's goals for his career that are not related to his basketball skills?"
        )
        self.assertTrue(
            any("endorsements" in n.lower() or "building my brand" in n.lower() for n in goals_needles)
        )
        self.assertFalse(any(n.lower() == "championship" for n in goals_needles))
        two_sessions = retrieve_mod._sidecar_hits_from_pool(
            {
                "s3": (
                    "Session id: session_3.\n"
                    "Last week, I had a nice chat with a Harry Potter fan in California."
                ),
                "s5": (
                    "Session id: session_5.\n"
                    "Just skyped with that Harry Potter fan I met in CA and had a great time."
                ),
                "bball": (
                    "Session id: session_6.\n"
                    "Winning a championship is my number one goal."
                ),
            },
            {"s3": 0.2, "s5": 0.2, "bball": 0.9},
            retrieve_mod._sidecar_ilike_needles(
                "After how many weeks did Tim reconnect with the fellow Harry Potter fan from California?"
            ),
        )
        ids = [hit[0] for hit in two_sessions]
        self.assertIn("s3", ids)
        self.assertIn("s5", ids)
        offcourt_body = (
            "Session time: 8:17 pm on 21 September, 2023.\n"
            "Session id: session_11.\n"
            + ("I love playing pro ball and my basketball career. " * 40)
            + "Off the court, I'm also looking into more endorsements and building my brand. "
            + ("Winning on the court keeps me going. " * 20)
        )
        offcourt_clip = retrieve_mod._clip_passage_to_budget(
            offcourt_body,
            90,
            needles=retrieve_mod._clip_span_needles(
                "What are John's goals for his career that are not related to his basketball skills?"
            ),
        )
        self.assertIn("building my brand", offcourt_clip.lower())
        self.assertIn("endorsements", offcourt_clip.lower())
        fishing = retrieve_mod._sidecar_ilike_needles(
            "What outdoor activities has Andrew done other than hiking in nature?"
        )
        self.assertTrue(any("fishing" in n.lower() for n in fishing))
        dogs = retrieve_mod._sidecar_ilike_needles(
            "What are the names of Audrey's dogs?"
        )
        self.assertTrue(any("pepper" in n.lower() for n in dogs))
        self.assertTrue(any("pixie" in n.lower() for n in dogs))
        lilies = retrieve_mod._sidecar_ilike_needles(
            "What kind of flowers does Audrey take care of?"
        )
        self.assertTrue(any("peruvian" in n.lower() for n in lilies))
        knee = retrieve_mod._sidecar_ilike_needles(
            "What was the reason Audrey couldn't walk her dogs for a period of time?"
        )
        self.assertTrue(any("knee injury" in n.lower() for n in knee))
        fam = retrieve_mod._pin_query_needles_passages(
            [
                (
                    "picnic",
                    0.9,
                    "Session id: session_3.\nFamily moments make life awesome.",
                ),
                (
                    "camp",
                    0.2,
                    "Session id: session_9.\n"
                    "I had a quiet weekend after we went camping with my fam two weekends ago.",
                ),
            ],
            retrieve_mod._family_alias_needles(
                "What activities has Melanie done with her family?"
            ),
        )
        self.assertEqual(fam[0][0], "camp")
        about = retrieve_mod._say_about_queries(
            "What did Jon say about Gina's progress with her store?"
        )
        self.assertTrue(any(n.lower() == "your store" for n in about))
        about_needles = retrieve_mod._sidecar_ilike_needles(
            "What did Jon say about Gina's progress with her store?"
        )
        self.assertTrue(any(n.lower() == "your store" for n in about_needles))
        self.assertFalse(any(n.lower() == "progress" for n in about_needles))
        clay = retrieve_mod._pin_person_and_focus_passages(
            [
                (
                    "rest",
                    0.9,
                    "Session id: session_8.\nMelanie (D8:32): Yeah, Caroline, my family's been great.",
                ),
                (
                    "cup",
                    0.2,
                    "Session id: session_8.\n"
                    "Mel and her kids made a cup with a dog face out of clay.",
                ),
            ],
            "What kind of pot did Mel and her kids make with clay?",
        )
        self.assertEqual(clay[0][0], "cup")
        family_needles = retrieve_mod._family_alias_needles(
            "What activities has Melanie done with her family?"
        )
        self.assertTrue(any("with the kids" in n.lower() for n in family_needles))
        self.assertEqual(
            retrieve_mod._family_alias_needles(
                "When did Evan go to Jasper with his family?"
            ),
            [],
        )
        jasper_clip = retrieve_mod._clip_span_needles(
            "When did Evan go to Jasper with his family?"
        )
        self.assertTrue(any(n.lower() == "jasper" for n in jasper_clip))
        meet = retrieve_mod._sidecar_ilike_needles(
            "Which places or events have John and James planned to meet at?"
        )
        self.assertTrue(any("baseball" in n.lower() for n in meet))
        pendant = retrieve_mod._sidecar_ilike_needles(
            "What symbolic gifts do Deborah and Jolene have from their mothers?"
        )
        self.assertTrue(any("pendant" in n.lower() for n in pendant))
        mother = retrieve_mod._sidecar_ilike_needles(
            "When did Deborah`s mother pass away?"
        )
        self.assertTrue(any("few years ago" in n.lower() for n in mother))
        self.assertTrue(any("passed away" in n.lower() for n in mother))
        adopt = retrieve_mod._sidecar_ilike_needles(
            "Which year did Audrey adopt the first three of her dogs?"
        )
        self.assertTrue(any("had them" in n.lower() for n in adopt))
        adopt_front = retrieve_mod._front_source_passages(
            [
                "Session id: session_5.\nAndrew adopted a rescue dog last month.",
                "how long have you had them?\nAudrey: I've had them for 3 years!",
            ],
            "Which year did Audrey adopt the first three of her dogs?",
        )
        self.assertIn("had them for 3 years", adopt_front[0].lower())
        fronted = retrieve_mod._front_source_passages(
            [
                "Session id: session_18.\nHow's the dance studio? Last week the dancers trained.",
                "Session id: session_2.\nJon is looking for Marley flooring in his dance studio.",
            ],
            "What kind of flooring is Jon looking for in his dance studio?",
        )
        self.assertIn("Marley flooring", fronted[0])
        floor_span = retrieve_mod._query_span_from_body(
            "Gina (D2:1): How's the dance studio going?\n"
            "Jon (D2:8): Yeah, good flooring's crucial. I'm after Marley flooring.",
            retrieve_mod._clip_span_needles(
                "What kind of flooring is Jon looking for in his dance studio?"
            ),
            120,
        )
        self.assertIsNotNone(floor_span)
        self.assertIn("Marley", floor_span)
        self.assertIn("flooring", retrieve_mod._clip_span_needles(
            "What kind of flooring is Jon looking for in his dance studio?"
        ))
        book_span = retrieve_mod._query_span_from_body(
            "Melanie (D6:4): Yesterday I took the kids to the museum. They were playing.\n"
            "Melanie (D6:10): I loved reading \"Charlotte's Web\" as a kid. That book stuck.",
            retrieve_mod._clip_span_needles("What books has Melanie read?"),
            120,
        )
        self.assertIsNotNone(book_span)
        self.assertIn("Charlotte", book_span)
        camped = retrieve_mod._front_source_passages(
            [
                "Session id: session_18.\nMelanie talked about the gym.",
                "Session id: session_4.\nMelanie camped in the mountains last year.",
                "Session id: session_6.\nHere's a pic of my family camping at the beach.",
            ],
            "Where has Melanie camped?",
        )
        self.assertIn("session_4", camped[0] + camped[1])
        self.assertIn("session_6", camped[0] + camped[1])
        france_front = retrieve_mod._front_source_passages(
            [
                "Session id: session_9.\nJolene talked about yoga and Deborah's cats.",
                "Session id: session_2.\nMom gifted the pendant in 2010 in Paris.",
                "Session id: session_11.\nI bought Seraphim a year ago in Paris.",
            ],
            "How many times has Jolene been to France?",
        )
        france_blob = "\n".join(france_front[:3])
        self.assertGreaterEqual(france_blob.lower().count("paris"), 2)
        counseling = retrieve_mod._sidecar_ilike_needles(
            "What kind of counseling and mental health services is Caroline interested in pursuing?"
        )
        self.assertTrue(any("counseling" in n.lower() for n in counseling))
        cafe = retrieve_mod._sidecar_ilike_needles(
            "What precautionary sign did Melanie see at the café?"
        )
        self.assertTrue(any(n.lower() in {"cafe", "café", "sign", "precaution"} for n in cafe))
        self.assertTrue(any("precaution" in n.lower() or n.lower() in {"cafe", "café", "sign"} for n in cafe))

    def test_kind_of_art_adds_style_query(self):
        from src.services.api.controllers import retrieve as retrieve_mod

        queries = retrieve_mod._kind_style_queries(
            "What kind of art does Caroline make?"
        )
        self.assertIn("art style", queries)
        self.assertIn("art", queries)
        self.assertTrue(
            any("caroline" in q.lower() and "art" in q.lower() for q in queries)
        )
        art_pool = retrieve_mod._kind_hits_from_pool(
            {
                "abstract": "Session id: session_4.\nCaroline makes abstract art.",
                "glass": "Session id: session_9.\nCaroline showed stained glass.",
                "gym": "Session id: session_2.\nCaroline talked about the gym.",
            },
            {"abstract": 0.9, "glass": 0.2, "gym": 0.1},
            "What kind of art does Caroline make?",
        )
        self.assertEqual({hit[0] for hit in art_pool}, {"abstract"})
        pot = retrieve_mod._kind_style_queries(
            "What kind of pot did Mel and her kids make with clay?"
        )
        self.assertTrue(any("mel" in q.lower() and "pot" in q.lower() for q in pot))
        self.assertTrue(any("clay" in q.lower() for q in pot))
        self.assertTrue(any("kids" in q.lower() for q in pot))
        training = retrieve_mod._kind_modifier_needles(
            "What type of training was the workshop Audrey signed up for in May 2023?"
        )
        self.assertIn("workshop", training)
        pot_pool = retrieve_mod._kind_hits_from_pool(
            {
                "bowl": (
                    "Session id: session_9.\n"
                    "Melanie made a bowl with a flower design in pottery class."
                ),
                "cup": (
                    "Session id: session_4.\n"
                    "Mel and her kids made a cup with a dog face out of clay."
                ),
                "gym": "Session id: session_2.\nMelanie talked about the gym.",
            },
            {"bowl": 0.9, "cup": 0.2, "gym": 0.1},
            "What kind of pot did Mel and her kids make with clay?",
        )
        self.assertEqual({hit[0] for hit in pot_pool}, {"cup"})
        pot_pin = retrieve_mod._pin_person_and_focus_passages(
            [
                (
                    "bowl",
                    0.9,
                    "Session id: session_9.\nMelanie made a bowl with a flower.",
                ),
                (
                    "cup",
                    0.2,
                    "Session id: session_4.\nMel and her kids made a clay cup.",
                ),
            ],
            "What kind of pot did Mel and her kids make with clay?",
        )
        self.assertEqual(pot_pin[0][0], "cup")
        compared = retrieve_mod._compared_to_queries(
            "What did Jon and Gina compare their entrepreneurial journeys to?"
        )
        self.assertTrue(any("compare" in q.lower() for q in compared))
        self.assertTrue(any("jon" in q.lower() and "gina" in q.lower() for q in compared))
        opening = retrieve_mod._plan_to_do_queries(
            "What does Jon plan to do at the grand opening of his dance studio?"
        )
        self.assertTrue(any("jon" in q.lower() and "plan" in q.lower() for q in opening))
        self.assertTrue(any("grand opening" in q.lower() for q in opening))
        routine = retrieve_mod._kind_style_queries(
            "What kind of yoga routine does Deborah recommend to Jolene?"
        )
        self.assertTrue(any("yoga routine" in q.lower() for q in routine))
        kinds = retrieve_mod._kind_style_queries(
            "What kinds of things did Evan have broken?"
        )
        self.assertTrue(
            any("evan" in q.lower() and "broken" in q.lower() for q in kinds)
        )
        snacks = retrieve_mod._kind_style_queries(
            "What kind of unhealthy snacks does Sam enjoy eating?"
        )
        self.assertTrue(any("unhealthy snacks" in q.lower() for q in snacks))
        rec = retrieve_mod._recommend_queries(
            "What kind of yoga routine does Deborah recommend to Jolene?"
        )
        self.assertTrue(
            any("deborah" in q.lower() and "recommend" in q.lower() for q in rec)
        )
        book = retrieve_mod._recommend_queries(
            "Which book did Tim recommend to John as a good story on 8th December, 2023?"
        )
        self.assertTrue(any("tim" in q.lower() and "recommend" in q.lower() for q in book))
        self.assertTrue(any(q.lower() == "book" for q in book))
        self.assertTrue(any("2023" in q for q in book))
        read = retrieve_mod._recommend_queries(
            "Which book did Jolene read in January 2023?"
        )
        self.assertTrue(any("jolene" in q.lower() and "read" in q.lower() for q in read))
        self.assertTrue(any(q.lower() == "book" for q in read))
        self.assertTrue(any("January 2023" in q or "January, 2023" in q for q in read))
        meet = retrieve_mod._meet_at_queries(
            "Which places or events have John and James planned to meet at?"
        )
        self.assertTrue(any("john" in q.lower() and "james" in q.lower() for q in meet))
        self.assertTrue(any("meet" in q.lower() for q in meet))

    def test_children_help_keeps_youth_mentorship_passage(self):
        from src.services.api.controllers import retrieve as retrieve_mod

        terms = retrieve_mod._focus_passage_keep_terms(
            "What events has Caroline participated in to help children?"
        )
        self.assertIn("children", terms)
        self.assertIn("youth", terms)
        self.assertIn("mentor", terms)
        ranked = [
            ("adopt", 0.9, "Caroline went to an adoption council meeting"),
            (
                "mentor",
                0.2,
                "Last weekend I joined a mentorship program for LGBTQ youth",
            ),
            ("party", 0.8, "family birthday party with kids"),
        ]
        kept = retrieve_mod._keep_focus_containing_passages(ranked, terms)
        bodies = [item[2] for item in kept]
        self.assertTrue(any("mentorship" in body for body in bodies))

    def test_destress_keep_terms_stay_on_question_words(self):
        from src.services.api.controllers import retrieve as retrieve_mod

        terms = retrieve_mod._focus_passage_keep_terms(
            "What does Melanie do to destress?"
        )
        self.assertIn("destress", terms)
        self.assertNotIn("like therapy", terms)
        self.assertNotIn("pottery", terms)
        self.assertNotIn("running", terms)

    def test_keep_matching_facts_prefers_restriction_overlap(self):
        from src.services.api.controllers import retrieve as retrieve_mod

        destress = {
            "text": "Melanie MADE destress walk TARGETED unwind",
            "triple": (
                _node("m", "Melanie"),
                _pred("r1", "MADE"),
                _node("e", "destress walk", labels=["EVENT"]),
                _pred("r2", "TARGETED"),
                _node("t", "unwind"),
            ),
        }
        violin = {
            "text": "Melanie MADE violin practice TARGETED hobby",
            "triple": (
                _node("m2", "Melanie"),
                _pred("r3", "MADE"),
                _node("e2", "violin practice", labels=["EVENT"]),
                _pred("r4", "TARGETED"),
                _node("t2", "hobby"),
            ),
        }
        kept = retrieve_mod._keep_focus_matching_facts(
            [violin, destress], ["destress"]
        )
        self.assertEqual([item["text"] for item in kept], [destress["text"]])
        bridge = {
            "identified_entity": "bridge:other",
            "text": "ASHA workers trained in mental health campaigns",
            "triple": (
                _node("x", "ASHA"),
                _pred("rb1", "MADE"),
                _node("ex", "trained", labels=["EVENT"]),
                _pred("rb2", "TARGETED"),
                _node("tx", "campaigns"),
            ),
        }
        dropped = retrieve_mod._keep_focus_matching_facts(
            [destress, bridge], ["lgbtq"]
        )
        self.assertEqual([item["text"] for item in dropped], [destress["text"]])

    def test_ordering_aspect_queries_are_generic(self):
        from src.services.api.controllers import retrieve as retrieve_mod

        queries = retrieve_mod._ordering_aspect_queries(
            "Walk me through the order I brought up the translation API and gunicorn workers."
        )
        joined = " ".join(queries).lower()
        self.assertTrue(queries)
        self.assertNotIn("gunicorn", joined)
        self.assertNotIn("deepl", joined)
        self.assertIn("early", joined)
        span = retrieve_mod._ordering_aspect_queries(
            "How many days are there between when I need to integrate "
            "the translation API and my sprint review?"
        )
        span_joined = " ".join(span).lower()
        self.assertTrue(span)
        self.assertNotIn("translation api", span_joined)
        self.assertIn("early", span_joined)
        self.assertFalse(
            retrieve_mod._is_temporal_span_question(
                "When did Caroline draw a self-portrait?"
            )
        )

    def test_historical_from_retrieved_skips_source_duplicates(self):
        from src.services.api.controllers import retrieve as retrieve_mod

        current = [
            ("p1", 0.1, "Session id: session_1. Current timeout is 30s."),
        ]
        omitted = [
            ("p0", 0.4, "Session id: session_0. Timeout was 10s."),
        ]
        pool = [
            ("p1", 0.1, "Session id: session_1. Current timeout is 30s."),
            ("p2", 0.2, "Session id: session_2. Unrelated later chat."),
        ]
        picked = retrieve_mod._historical_from_retrieved(
            current, omitted, pool, limit=10
        )
        bodies = [body for _, _, body in picked]
        self.assertEqual(
            bodies,
            [
                "Session id: session_0. Timeout was 10s.",
                "Session id: session_2. Unrelated later chat.",
            ],
        )
        self.assertNotIn(current[0][2], bodies)

    def test_historical_from_retrieved_prefers_novel_sessions(self):
        from src.services.api.controllers import retrieve as retrieve_mod

        current = [("p1", 0.1, "Session id: session_1. Now.")]
        pool = [
            ("p1b", 0.2, "Session id: session_1. Extra line in the same session."),
            ("p9", 0.3, "Session id: session_9. Late session."),
        ]
        picked = retrieve_mod._historical_from_retrieved(
            current, [], pool, limit=1
        )
        self.assertEqual(picked[0][0], "p9")
        when_picked = retrieve_mod._historical_from_retrieved(
            current,
            [],
            pool,
            limit=1,
            question="When was Jon in Paris?",
        )
        self.assertEqual(when_picked[0][0], "p1b")

    def test_historical_from_retrieved_drops_after_as_of(self):
        from datetime import datetime
        from src.services.api.controllers import retrieve as retrieve_mod

        august = (
            "Session time: 2:00 pm on 12 August, 2023.\n"
            "Session id: session_4.\nTim started learning piano."
        )
        december = (
            "Session time: 2:00 pm on 8 December, 2023.\n"
            "Session id: session_11.\nTim had been playing violin for four months."
        )
        picked = retrieve_mod._historical_from_retrieved(
            [("aug", 0.2, august)],
            [("dec", 0.1, december)],
            [],
            limit=4,
            question="What new activity has Tim started learning in August 2023?",
            as_of=datetime(2023, 8, 31, 23, 59),
        )
        bodies = " ".join(body for _, _, body in picked).lower()
        self.assertNotIn("violin", bodies)
        leaked = retrieve_mod._historical_from_retrieved(
            [("aug", 0.2, august)],
            [("dec", 0.1, december)],
            [],
            limit=4,
            question="What new activity has Tim started learning in August 2023?",
        )
        self.assertTrue(any("violin" in body.lower() for _, _, body in leaked))


class FormatHelpersTests(unittest.TestCase):
    def test_fact_allowed_as_of_drops_later_hub(self):
        from datetime import datetime
        from src.services.api.controllers import retrieve as retrieve_mod

        n = _node("a", "Tim")
        r = _pred("r1", "MADE")
        r2 = _pred("r2", "INVOLVED")
        b = _node("b", "Music")
        august = _node(
            "e1", "Piano", happened_at="2023-08-12", labels=["EVENT"]
        )
        december = _node(
            "e2", "Violin", happened_at="2023-12-08", labels=["EVENT"]
        )
        cutoff = datetime(2023, 8, 31, 23, 59)
        self.assertTrue(
            retrieve_mod._fact_allowed_as_of(n, r, august, r2, b, cutoff)
        )
        self.assertFalse(
            retrieve_mod._fact_allowed_as_of(n, r, december, r2, b, cutoff)
        )
        self.assertTrue(
            retrieve_mod._fact_allowed_as_of(n, r, december, r2, b, None)
        )
        undated = _node("e3", "Practice", labels=["EVENT"])
        self.assertTrue(
            retrieve_mod._fact_allowed_as_of(n, r, undated, r2, b, cutoff)
        )

    def test_format_includes_happened_at(self):
        from src.services.api.controllers import retrieve as retrieve_mod

        n = _node("a", "Alice")
        r = _pred("r1", "ATTENDED")
        m = _node("e", "Wedding", happened_at="2024-05-01", labels=["EVENT"])
        r2 = _pred("r2", "INVOLVED")
        b = _node("b", "Bob")
        line = retrieve_mod._format_event_fact(n, r, m, r2, b)
        self.assertIn("@2024-05-01", line)
        self.assertIn("Wedding", line)


class GetContextRetrievalTests(unittest.IsolatedAsyncioTestCase):
    async def test_retains_all_event_facts_not_just_first(self):
        from src.services.api.controllers import retrieve as retrieve_mod

        facts = [
            (
                _node("a", "Alice"),
                _pred("r1", "ATTENDED"),
                _node("e1", "Event1", happened_at="2024-01-01", labels=["EVENT"]),
                _pred("r2", "WITH"),
                _node("b", "Bob"),
            ),
            (
                _node("a", "Alice"),
                _pred("r3", "VISITED"),
                _node("e2", "Event2", happened_at="2024-02-01", labels=["EVENT"]),
                _pred("r4", "IN"),
                _node("c", "Paris", labels=["LOCATION"]),
            ),
            (
                _node("a", "Alice"),
                _pred("r5", "BOUGHT"),
                _node("e3", "Event3", labels=["EVENT"]),
                _pred("r6", "ITEM"),
                _node("d", "Book", labels=["OBJECT"]),
            ),
            (
                _node("a", "Alice"),
                _pred("r7", "MET"),
                _node("e4", "Event4", labels=["EVENT"]),
                _pred("r8", "WITH"),
                _node("f", "Carol"),
            ),
            (
                _node("a", "Alice"),
                _pred("r9", "MOVED"),
                _node("e5", "Event5", labels=["EVENT"]),
                _pred("r10", "TO"),
                _node("g", "London", labels=["LOCATION"]),
            ),
        ]

        mock_embeddings = MagicMock()
        mock_embeddings.embed_text.return_value = Vector(
            id="q", embeddings=[0.1, 0.2, 0.3], metadata={}
        )

        mock_vs = MagicMock()
        mock_vs.search_nodes.return_value = [
            Vector(
                id="n1",
                embeddings=[0.1, 0.2, 0.3],
                metadata={"uuid": "a", "name": "Alice"},
                distance=0.1,
            )
        ]
        mock_vs.search_relationships.return_value = []

        mock_graph = MagicMock()
        mock_graph.get_event_centric_neighbors.return_value = facts

        mock_data = MagicMock()
        mock_data.get_last_text_chunks.return_value = []
        mock_data.get_last_structured_data.return_value = []

        elements = ExtractElementsResponse(tokens=[], noun_chunks=[])

        with (
            patch.object(retrieve_mod, "embeddings_adapter", mock_embeddings),
            patch.object(retrieve_mod, "vector_search", mock_vs),
            patch.object(retrieve_mod, "graph_adapter", mock_graph),
            patch.object(retrieve_mod, "data_adapter", mock_data),
            patch.object(
                retrieve_mod._entity_extractor,
                "extract_elements",
                return_value=elements,
            ),
        ):
            response = await retrieve_mod.get_context(
                GetContextRequestBody(text="Alice", brain_id="brain-a", max_facts=40)
            )

        self.assertEqual(len(response.triples), 5)
        self.assertIn("@2024-01-01", response.text_context)
        self.assertIn("Paris", response.text_context)

    async def test_relationship_vector_search_seeds_facts(self):
        from src.services.api.controllers import retrieve as retrieve_mod

        fact = (
            _node("tail", "Alice"),
            _pred("r1", "ORGANIZED"),
            _node("mid", "Fundraiser", happened_at="2023-11-11", labels=["EVENT"]),
            _pred("r2", "FOR"),
            _node("tip", "Charity", labels=["ORG"]),
        )

        mock_embeddings = MagicMock()
        mock_embeddings.embed_text.return_value = Vector(
            id="q", embeddings=[0.1, 0.2, 0.3], metadata={}
        )

        mock_vs = MagicMock()
        mock_vs.search_nodes.return_value = []
        mock_vs.search_relationships.return_value = [
            Vector(
                id="rel1",
                embeddings=[0.1, 0.2, 0.3],
                metadata={"uuid": "r1", "node_ids": ["tail", "mid"]},
                distance=0.05,
            )
        ]

        mock_graph = MagicMock()
        mock_graph.get_event_centric_neighbors.return_value = [fact]

        mock_data = MagicMock()
        mock_data.get_last_text_chunks.return_value = []
        mock_data.get_last_structured_data.return_value = []

        elements = ExtractElementsResponse(tokens=[], noun_chunks=[])

        with (
            patch.object(retrieve_mod, "embeddings_adapter", mock_embeddings),
            patch.object(retrieve_mod, "vector_search", mock_vs),
            patch.object(retrieve_mod, "graph_adapter", mock_graph),
            patch.object(retrieve_mod, "data_adapter", mock_data),
            patch.object(
                retrieve_mod._entity_extractor,
                "extract_elements",
                return_value=elements,
            ),
        ):
            response = await retrieve_mod.get_context(
                GetContextRequestBody(
                    text="who organized the fundraiser",
                    brain_id="brain-a",
                )
            )

        mock_graph.get_event_centric_neighbors.assert_called()
        seed_uuids = mock_graph.get_event_centric_neighbors.call_args[0][0]
        self.assertIn("tail", seed_uuids)
        self.assertIn("mid", seed_uuids)
        self.assertEqual(len(response.triples), 1)
        self.assertIn("Fundraiser", response.text_context)

    async def test_max_facts_cap_and_dedup(self):
        from src.services.api.controllers import retrieve as retrieve_mod

        shared = (
            _node("a", "Alice"),
            _pred("r1", "ATTENDED"),
            _node("e1", "Event1", labels=["EVENT"]),
            _pred("r2", "WITH"),
            _node("b", "Bob"),
        )
        other = (
            _node("a", "Alice"),
            _pred("r3", "VISITED"),
            _node("e2", "Event2", labels=["EVENT"]),
            _pred("r4", "IN"),
            _node("c", "Paris", labels=["LOCATION"]),
        )

        mock_embeddings = MagicMock()
        mock_embeddings.embed_text.return_value = Vector(
            id="q", embeddings=[0.1, 0.2, 0.3], metadata={}
        )
        mock_vs = MagicMock()
        mock_vs.search_nodes.return_value = [
            Vector(
                id="n1",
                embeddings=[0.1, 0.2, 0.3],
                metadata={"uuid": "a", "name": "Alice"},
                distance=0.2,
            )
        ]
        mock_vs.search_relationships.return_value = []
        mock_graph = MagicMock()
        mock_graph.get_event_centric_neighbors.return_value = [shared, shared, other]
        mock_data = MagicMock()
        mock_data.get_last_text_chunks.return_value = []
        mock_data.get_last_structured_data.return_value = []
        elements = ExtractElementsResponse(tokens=[], noun_chunks=[])

        with (
            patch.object(retrieve_mod, "embeddings_adapter", mock_embeddings),
            patch.object(retrieve_mod, "vector_search", mock_vs),
            patch.object(retrieve_mod, "graph_adapter", mock_graph),
            patch.object(retrieve_mod, "data_adapter", mock_data),
            patch.object(
                retrieve_mod._entity_extractor,
                "extract_elements",
                return_value=elements,
            ),
        ):
            response = await retrieve_mod.get_context(
                GetContextRequestBody(text="Alice", brain_id="brain-a", max_facts=1)
            )

        self.assertEqual(len(response.triples), 1)

    async def test_context_path_does_not_emit_dossier_lines(self):
        from src.services.api.controllers import retrieve as retrieve_mod

        fact = (
            _node("a", "Alice"),
            _pred("r1", "KNOWS"),
            _node("e1", "Meeting", labels=["EVENT"]),
            _pred("r2", "WITH"),
            _node("b", "Bob"),
        )

        mock_embeddings = MagicMock()
        mock_embeddings.embed_text.return_value = Vector(
            id="q", embeddings=[0.1, 0.2, 0.3], metadata={}
        )
        mock_vs = MagicMock()
        mock_vs.search_nodes.return_value = [
            Vector(
                id="n1",
                embeddings=[0.1, 0.2, 0.3],
                metadata={"uuid": "a", "name": "Alice"},
                distance=0.1,
            )
        ]
        mock_vs.search_relationships.return_value = []
        mock_graph = MagicMock()
        mock_graph.get_event_centric_neighbors.return_value = [fact]
        mock_data = MagicMock()
        mock_data.get_last_text_chunks.return_value = []
        mock_data.get_last_structured_data.return_value = []
        elements = ExtractElementsResponse(
            tokens=[{"text": "Alice", "lemma": "Alice", "pos": "PROPN"}],
            noun_chunks=[],
        )

        with (
            patch.object(retrieve_mod, "embeddings_adapter", mock_embeddings),
            patch.object(retrieve_mod, "vector_search", mock_vs),
            patch.object(retrieve_mod, "graph_adapter", mock_graph),
            patch.object(retrieve_mod, "data_adapter", mock_data),
            patch.object(
                retrieve_mod._entity_extractor,
                "extract_elements",
                return_value=elements,
            ),
            patch(
                "src.core.search.entity_info.EventSynergyRetriever"
            ) as synergy_cls,
        ):
            response = await retrieve_mod.get_context(
                GetContextRequestBody(
                    text="Where does Alice's friend live?",
                    brain_id="brain-a",
                )
            )

        synergy_cls.assert_not_called()
        self.assertFalse(
            any(line.startswith("[dossier:") for line in response.text_context.splitlines())
        )
        self.assertEqual(len(response.triples), 1)


class EventSynergyHardeningTests(unittest.TestCase):
    def test_explores_top_k_branches_not_only_greedy_best(self):
        alice = _node("a", "Alice")
        wrong = _node("w", "Wrong")
        mid = _node("m", "Bridge")
        goal = _node("g", "Goal")
        rel_wrong = _pred("rw", "DISTRACTOR")
        rel_wrong.properties = {"v_id": "v_wrong"}
        rel_bridge = _pred("rb", "VIA")
        rel_bridge.properties = {"v_id": "v_bridge"}
        rel_goal = _pred("rg", "REACHES")
        rel_goal.properties = {"v_id": "v_goal"}

        neighbors = {
            "a": [(rel_wrong, wrong), (rel_bridge, mid)],
            "m": [(rel_goal, goal)],
            "w": [],
            "g": [],
        }

        embeddings = {
            "v_wrong": [1.0, 0.0, 0.0],
            "v_bridge": [0.8, 0.2, 0.0],
            "v_goal": [0.0, 1.0, 0.0],
        }
        query_embedding = [0.0, 1.0, 0.0]

        def fake_get_by_ids(ids, store="relationships", brain_id="default"):
            vid = ids[0]
            return [
                Vector(id=vid, embeddings=embeddings[vid], metadata={})
            ]

        with (
            patch(
                "src.core.search.entity_info.graph_adapter.get_neighbors",
                side_effect=lambda nodes, brain_id="default", **kwargs: {
                    nodes[0]: neighbors.get(nodes[0], [])
                },
            ),
            patch(
                "src.core.search.entity_info.vector_store_adapter.get_by_ids",
                side_effect=fake_get_by_ids,
            ),
            patch(
                "src.core.search.entity_info.cosine_similarity",
                side_effect=lambda a, b: sum(x * y for x, y in zip(a, b)),
            ),
        ):
            retriever = EventSynergyRetriever("brain-a")
            path = retriever._recursive_explorer(
                "a",
                query_embedding,
                depth=3,
                visited_ids=set(),
                work_counter=[0],
                branch_factor=3,
            )

        self.assertGreaterEqual(len(path), 2)
        hop_names = [hop[0][0].name for hop in path]
        self.assertIn("VIA", hop_names)
        self.assertIn("REACHES", hop_names)

    def test_work_cap_stops_exploration(self):
        nodes = {f"n{i}": _node(f"n{i}", f"N{i}") for i in range(20)}
        rels = {}
        for i in range(19):
            pred = _pred(f"r{i}", f"REL{i}")
            pred.properties = {"v_id": f"v{i}"}
            rels[f"n{i}"] = [(pred, nodes[f"n{i+1}"])]
        rels["n19"] = []

        with (
            patch(
                "src.core.search.entity_info.graph_adapter.get_neighbors",
                side_effect=lambda nodes_arg, brain_id="default", **kwargs: {
                    nodes_arg[0]: rels.get(nodes_arg[0], [])
                },
            ),
            patch(
                "src.core.search.entity_info.vector_store_adapter.get_by_ids",
                side_effect=lambda ids, store="relationships", brain_id="default": [
                    Vector(id=ids[0], embeddings=[1.0, 0.0], metadata={})
                ],
            ),
            patch(
                "src.core.search.entity_info.cosine_similarity",
                return_value=0.5,
            ),
            patch("src.core.search.entity_info._MAX_EXPLORATION_WORK", 3),
        ):
            retriever = EventSynergyRetriever("brain-a")
            work = [0]
            retriever._recursive_explorer(
                "n0",
                [1.0, 0.0],
                depth=20,
                visited_ids=set(),
                work_counter=work,
                branch_factor=1,
            )
            self.assertLessEqual(work[0], 3)


class ContextPassageModeTests(unittest.TestCase):
    def test_search_off_keeps_ilike_lexical_leg(self):
        from src.services.api.controllers import retrieve as retrieve_mod

        mock_embeddings = MagicMock()
        mock_embeddings.embed_text.return_value = Vector(
            id="q", embeddings=[0.1], metadata={}
        )
        mock_vs = MagicMock()
        mock_vs.search_data.return_value = [
            Vector(id="d", metadata={"resource_id": "dense-1"}, distance=0.2)
        ]
        ilike_chunk = TextChunk(id="ilike-1", text="ilike hit about license")
        mock_data = MagicMock()
        mock_data.search.return_value = SimpleNamespace(text_chunks=[ilike_chunk])
        mock_data.get_text_chunks_by_ids.return_value = (
            [TextChunk(id="dense-1", text="dense body")],
            [],
        )

        with (
            patch.object(retrieve_mod, "embeddings_adapter", mock_embeddings),
            patch.object(retrieve_mod, "vector_search", mock_vs),
            patch.object(retrieve_mod, "data_adapter", mock_data),
            patch.object(retrieve_mod.config, "search_enabled", False),
            patch.object(retrieve_mod.config, "context_passage_mode", "hybrid"),
        ):
            hits = retrieve_mod._retrieve_passages("license", "brain-a", limit=8)

        mock_data.search.assert_called()
        mock_data.search_bm25.assert_not_called()
        self.assertTrue(any(item[0] == "ilike-1" for item in hits))

    def test_search_on_hybrid_uses_bm25(self):
        from src.services.api.controllers import retrieve as retrieve_mod

        mock_embeddings = MagicMock()
        mock_embeddings.embed_text.return_value = Vector(
            id="q", embeddings=[0.1], metadata={}
        )
        mock_vs = MagicMock()
        mock_vs.search_data.return_value = [
            Vector(id="d", metadata={"resource_id": "dense-1"}, distance=0.2)
        ]
        bm25_chunk = TextChunk(id="bm25-1", text="bm25 hit about license")
        mock_data = MagicMock()
        mock_data.search_bm25.return_value = [(bm25_chunk, 5.0)]
        mock_data.get_text_chunks_by_ids.return_value = (
            [TextChunk(id="dense-1", text="dense body")],
            [],
        )

        with (
            patch.object(retrieve_mod, "embeddings_adapter", mock_embeddings),
            patch.object(retrieve_mod, "vector_search", mock_vs),
            patch.object(retrieve_mod, "data_adapter", mock_data),
            patch.object(retrieve_mod.config, "search_enabled", True),
            patch.object(retrieve_mod.config, "context_passage_mode", "hybrid"),
        ):
            hits = retrieve_mod._retrieve_passages("license", "brain-a", limit=8)

        mock_data.search_bm25.assert_called()
        mock_data.search.assert_not_called()
        ids = [item[0] for item in hits]
        self.assertIn("bm25-1", ids)
        self.assertIn("dense-1", ids)

    def test_hybrid_date_query_adds_ilike_sidecar(self):
        from src.services.api.controllers import retrieve as retrieve_mod

        mock_embeddings = MagicMock()
        mock_embeddings.embed_text.return_value = Vector(
            id="q", embeddings=[0.1], metadata={}
        )
        mock_vs = MagicMock()
        mock_vs.search_data.return_value = []
        bm25_chunk = TextChunk(id="bm25-date", text="unrelated")
        ilike_chunk = TextChunk(
            id="ilike-date",
            text="Session time: 3:47 pm on 17 March, 2022.\nYesterday I went bowling.",
        )
        mock_data = MagicMock()
        mock_data.search_bm25.return_value = [(bm25_chunk, 5.0)]
        mock_data.search.return_value = SimpleNamespace(text_chunks=[ilike_chunk])

        with (
            patch.object(retrieve_mod, "embeddings_adapter", mock_embeddings),
            patch.object(retrieve_mod, "vector_search", mock_vs),
            patch.object(retrieve_mod, "data_adapter", mock_data),
            patch.object(retrieve_mod.config, "search_enabled", True),
            patch.object(retrieve_mod.config, "context_passage_mode", "hybrid"),
        ):
            hits = retrieve_mod._retrieve_passages(
                "16 March, 2022", "brain-a", limit=8
            )

        mock_data.search_bm25.assert_called()
        mock_data.search.assert_called()
        ids = [item[0] for item in hits]
        self.assertIn("ilike-date", ids)

    def test_hybrid_proper_noun_query_adds_ilike_sidecar(self):
        from src.services.api.controllers import retrieve as retrieve_mod

        mock_embeddings = MagicMock()
        mock_embeddings.embed_text.return_value = Vector(
            id="q", embeddings=[0.1], metadata={}
        )
        mock_vs = MagicMock()
        mock_vs.search_data.return_value = []
        bm25_chunk = TextChunk(id="bm25-fr", text="unrelated")
        ilike_chunk = TextChunk(
            id="ilike-fr",
            text="Jolene visited France with her mother in 2010.",
        )
        mock_data = MagicMock()
        mock_data.search_bm25.return_value = [(bm25_chunk, 5.0)]
        mock_data.search.return_value = SimpleNamespace(text_chunks=[ilike_chunk])

        with (
            patch.object(retrieve_mod, "embeddings_adapter", mock_embeddings),
            patch.object(retrieve_mod, "vector_search", mock_vs),
            patch.object(retrieve_mod, "data_adapter", mock_data),
            patch.object(retrieve_mod.config, "search_enabled", True),
            patch.object(retrieve_mod.config, "context_passage_mode", "hybrid"),
        ):
            hits = retrieve_mod._retrieve_passages("France", "brain-a", limit=8)

        mock_data.search_bm25.assert_called()
        mock_data.search.assert_called()
        self.assertIn("ilike-fr", [item[0] for item in hits])
        self.assertTrue(retrieve_mod._query_looks_like_literal("France"))
        self.assertTrue(retrieve_mod._query_looks_like_literal("car fixed"))
        self.assertTrue(retrieve_mod._query_looks_like_literal("lost job"))
        self.assertTrue(
            retrieve_mod._query_looks_like_literal("international tournament")
        )
        self.assertTrue(retrieve_mod._query_looks_like_literal("self-portrait"))
        self.assertTrue(
            retrieve_mod._query_looks_like_literal("video game tournament win")
        )
        self.assertFalse(retrieve_mod._query_looks_like_literal("license"))

    def test_search_on_ilike_freezes_old_lexical_leg(self):
        from src.services.api.controllers import retrieve as retrieve_mod

        mock_embeddings = MagicMock()
        mock_embeddings.embed_text.return_value = Vector(
            id="q", embeddings=[0.1], metadata={}
        )
        mock_vs = MagicMock()
        mock_vs.search_data.return_value = []
        ilike_chunk = TextChunk(id="ilike-2", text="legacy ilike")
        mock_data = MagicMock()
        mock_data.search.return_value = SimpleNamespace(text_chunks=[ilike_chunk])

        with (
            patch.object(retrieve_mod, "embeddings_adapter", mock_embeddings),
            patch.object(retrieve_mod, "vector_search", mock_vs),
            patch.object(retrieve_mod, "data_adapter", mock_data),
            patch.object(retrieve_mod.config, "search_enabled", True),
            patch.object(retrieve_mod.config, "context_passage_mode", "ilike"),
        ):
            hits = retrieve_mod._retrieve_passages("license", "brain-a", limit=8)

        mock_data.search.assert_called()
        mock_data.search_bm25.assert_not_called()
        self.assertEqual(hits[0][0], "ilike-2")


if __name__ == "__main__":
    unittest.main()

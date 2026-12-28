from __future__ import annotations

import os
import sys
import unittest
from datetime import datetime
from types import SimpleNamespace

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

from src.services.api.controllers import retrieve as retrieve_mod
from src.utils.dates import parse_date_string


class HistoryModeTests(unittest.TestCase):
    def test_ordering_query_wants_history(self):
        self.assertTrue(
            retrieve_mod._wants_historical_facts(
                "Can you list the order in which I brought up aspects?"
            )
        )

    def test_first_sprint_wants_history(self):
        self.assertTrue(
            retrieve_mod._wants_historical_facts("When does my first sprint end?")
        )

    def test_have_i_contradiction_probe_wants_history(self):
        self.assertTrue(
            retrieve_mod._wants_historical_facts(
                "Have I integrated Flask-Login for session management?"
            )
        )

    def test_knowledge_update_stays_current_only(self):
        self.assertFalse(
            retrieve_mod._wants_historical_facts(
                "What is the average response time of the dashboard API?"
            )
        )
        self.assertFalse(
            retrieve_mod._wants_historical_facts(
                "How many commits have been merged into the main branch?"
            )
        )
        self.assertFalse(
            retrieve_mod._wants_historical_facts(
                "What is the deadline for completing my language detection module?"
            )
        )
        self.assertFalse(
            retrieve_mod._wants_historical_facts(
                "What is the current timeout?"
            )
        )
        self.assertFalse(
            retrieve_mod._wants_historical_facts(
                "What was my personal best time in the charity 5K run?"
            )
        )
        self.assertFalse(
            retrieve_mod._wants_historical_facts(
                "How many pets did Andrew have, as of September 2023?"
            )
        )
        self.assertFalse(
            retrieve_mod._wants_historical_facts(
                "When was the most recent electrical safety inspection?"
            )
        )
        self.assertFalse(
            retrieve_mod._wants_historical_facts(
                "How many new LinkedIn connections have you logged so far?"
            )
        )
        self.assertFalse(
            retrieve_mod._wants_historical_facts(
                "How many introductory problems on Euclidean parallel lines have I completed, and what score did I achieve?"
            )
        )
        self.assertTrue(
            retrieve_mod._wants_historical_facts(
                "Have I completed the translation microservice that supports 12 languages?"
            )
        )
        self.assertFalse(
            retrieve_mod._wants_historical_facts(
                "How much budget do I have left for the wedding?"
            )
        )

    def test_current_truth_wins_over_have_i(self):
        self.assertFalse(
            retrieve_mod._wants_historical_facts(
                "Have I now updated the timeout to 30 seconds?"
            )
        )

    def test_when_did_and_list_questions_keep_earlier_sessions(self):
        self.assertTrue(
            retrieve_mod._wants_historical_facts(
                "When did Melanie run a charity race?"
            )
        )
        self.assertTrue(
            retrieve_mod._wants_historical_facts(
                "When is Melanie planning on going camping?"
            )
        )
        self.assertTrue(
            retrieve_mod._wants_historical_facts(
                "What does Melanie do to destress?"
            )
        )
        self.assertTrue(
            retrieve_mod._wants_historical_facts(
                "What activities does Melanie partake in?"
            )
        )

    def test_knowledge_update_still_beats_what_questions(self):
        self.assertFalse(
            retrieve_mod._wants_historical_facts(
                "What is the average response time of the dashboard API now?"
            )
        )

    def test_default_locomo_question_keeps_history(self):
        self.assertTrue(
            retrieve_mod._wants_historical_facts("What is Caroline's identity?")
        )
        self.assertTrue(
            retrieve_mod._wants_historical_facts(
                "When did Caroline draw a self-portrait?"
            )
        )

    def test_dated_as_of_questions_are_current_truth(self):
        self.assertFalse(
            retrieve_mod._wants_historical_facts(
                "What new activity has Tim started learning in August 2023?"
            )
        )
        self.assertFalse(
            retrieve_mod._wants_historical_facts(
                "Which new activity does Sam take up in October 2023?"
            )
        )
        self.assertFalse(
            retrieve_mod._wants_historical_facts(
                "Which city was Calvin visiting in August 2023?"
            )
        )
        self.assertFalse(
            retrieve_mod._wants_historical_facts(
                "Was the first half of September 2022 a good month career-wise for Nate and Joanna?"
            )
        )
        self.assertTrue(
            retrieve_mod._wants_historical_facts(
                "Which countries has Deborah traveled to?"
            )
        )

    def test_fact_predicates_include_superseded_in_history_mode(self):
        current = SimpleNamespace(properties={}, deprecated=False)
        old = SimpleNamespace(properties={"invalid_at": "2024-03-31"}, deprecated=False)
        self.assertFalse(
            retrieve_mod._fact_predicates_allowed(old, current, include_history=False)
        )
        self.assertTrue(
            retrieve_mod._fact_predicates_allowed(old, current, include_history=True)
        )


class SessionIdParseTests(unittest.TestCase):
    def test_session_and_batch_turn_ids(self):
        text = "Session id: session_12. Unit id: b3_t2. Also session_4."
        ids = retrieve_mod._session_ids_from_text(text)
        self.assertIn("session_12", ids)
        self.assertIn("session_4", ids)
        self.assertIn("session_b3_t2", ids)

    def test_explode_packed_session_stamps_keeps_middle(self):
        packed = (
            "Session id: session_1.\nuser: early milestone core setup\n\n"
            "Session id: session_40.\nuser: middle milestone transaction crud\n\n"
            "Session id: session_80.\nuser: late milestone deploy tests\n"
        )
        spans = retrieve_mod._session_stamp_spans(packed)
        self.assertEqual(len(spans), 3)
        self.assertIn("session_40", spans[1])
        exploded = retrieve_mod._explode_hits_by_session_stamps(
            [("packed", 0.2, packed)]
        )
        self.assertEqual(len(exploded), 3)
        ids = {
            retrieve_mod._session_ids_from_text(hit[2])[0]
            for hit in exploded
            if retrieve_mod._session_ids_from_text(hit[2])
        }
        self.assertEqual(ids, {"session_1", "session_40", "session_80"})
        diversified = retrieve_mod._diversify_passages_by_session(
            exploded, limit=2, recency_weight=0.0
        )
        kept = {
            retrieve_mod._session_ids_from_text(hit[2])[0]
            for hit in diversified
            if retrieve_mod._session_ids_from_text(hit[2])
        }
        self.assertGreaterEqual(len(kept), 2)

    def test_explode_long_packed_chunk_keeps_first_and_last(self):
        packed = "\n\n".join(
            f"Session id: session_{i}.\nuser: milestone {i} evidence"
            for i in range(1, 31)
        )
        spans = retrieve_mod._session_stamp_spans(packed)
        self.assertEqual(len(spans), 30)
        selected = retrieve_mod._select_session_spans(spans, 12)
        self.assertEqual(len(selected), 12)
        self.assertIn("session_1", selected[0])
        self.assertIn("session_30", selected[-1])
        middles = " ".join(selected[1:-1])
        self.assertRegex(middles, r"session_(1[0-9]|2[0-9])")
        exploded = retrieve_mod._explode_hits_by_session_stamps(
            [("packed", 0.2, packed)],
            max_spans=12,
        )
        self.assertGreaterEqual(len(exploded), 12)
        self.assertLessEqual(len(exploded), 30)
        bodies = " ".join(hit[2] for hit in exploded)
        self.assertIn("session_1", bodies)
        self.assertIn("session_30", bodies)
        self.assertTrue(any(f"session_{i}" in bodies for i in range(10, 21)))
        selected_indexes = retrieve_mod._select_session_span_indexes(30, 12)
        neighbor_indexes = retrieve_mod._adjacent_span_indexes(selected_indexes, 30)
        self.assertGreater(len(neighbor_indexes), len(selected_indexes))
        self.assertEqual(len(exploded), len(neighbor_indexes))

    def test_explode_keeps_adjacent_spans_of_stratified_sample(self):
        packed = "\n\n".join(
            f"Session id: session_{i}.\nuser: milestone {i} evidence"
            for i in range(1, 21)
        )
        exploded = retrieve_mod._explode_hits_by_session_stamps(
            [("packed", 0.2, packed)],
            max_spans=5,
        )
        ids = {
            retrieve_mod._session_ids_from_text(hit[2])[0]
            for hit in exploded
            if retrieve_mod._session_ids_from_text(hit[2])
        }
        self.assertIn("session_1", ids)
        self.assertIn("session_20", ids)
        self.assertIn("session_2", ids)
        self.assertIn("session_19", ids)

    def test_explode_single_session_unchanged(self):
        body = "Session id: session_3.\nuser: only one turn in this chunk\n"
        exploded = retrieve_mod._explode_hits_by_session_stamps(
            [("one", 0.1, body)]
        )
        self.assertEqual(len(exploded), 1)
        self.assertEqual(exploded[0][0], "one")

    def test_comprehensive_summary_budget_and_aspects(self):
        question = (
            "Can you provide a detailed and comprehensive summary of the "
            "entire process involved in developing and optimizing the "
            "language translation services, covering all key technical "
            "decisions?"
        )
        self.assertTrue(retrieve_mod._is_comprehensive_summary_question(question))
        self.assertEqual(retrieve_mod._list_passage_budget(16, question), 32)
        self.assertTrue(retrieve_mod._ordering_aspect_queries(question))
        self.assertTrue(
            retrieve_mod._is_comprehensive_summary_question(
                "Can you give me a clear summary of how my understanding "
                "developed over our conversations?"
            )
        )
        self.assertTrue(
            retrieve_mod._is_comprehensive_summary_question(
                "Can you summarize how my experience with motivation "
                "developed over time through my fitness journey?"
            )
        )
        self.assertFalse(
            retrieve_mod._is_comprehensive_summary_question(
                "What is the current timeout?"
            )
        )

    def test_temporal_first_and_months_are_span_questions(self):
        first = (
            "Which happened first: when I solved the characteristic "
            "equation or when I applied the initial conditions?"
        )
        self.assertTrue(retrieve_mod._is_temporal_span_question(first))
        needles = retrieve_mod._temporal_span_needles(first)
        joined = " ".join(needles).lower()
        self.assertIn("characteristic equation", joined)
        self.assertIn("initial conditions", joined)
        self.assertEqual(retrieve_mod._list_passage_budget(16, first), 20)
        months = (
            "How many months are there between my team scrimmage and "
            "the field booking I made?"
        )
        self.assertTrue(retrieve_mod._is_temporal_span_question(months))
        elapsed = (
            "How much time passed between our 25 km hike in Uludağ and "
            "the 20 km hike Bruce and I completed?"
        )
        self.assertTrue(retrieve_mod._is_temporal_span_question(elapsed))

    def test_long_list_ordering_budget(self):
        question = (
            "How did my discussions about integrating and optimizing "
            "language and translation services progress in order? "
            "Mention ONLY and ONLY ten items."
        )
        self.assertTrue(retrieve_mod._is_ordering_question(question))
        self.assertTrue(retrieve_mod._is_long_list_ordering_question(question))
        self.assertEqual(retrieve_mod._list_passage_budget(16, question), 32)
        self.assertEqual(retrieve_mod._list_passage_budget(14, question), 32)
        short = (
            "Walk me through the order I brought up the translation API."
        )
        self.assertFalse(retrieve_mod._is_long_list_ordering_question(short))
        self.assertEqual(retrieve_mod._list_passage_budget(16, short), 20)

    def test_which_n_and_versions_keep_all_passages(self):
        which = (
            "Which three mathematicians did I mention in relation to "
            "challenging the parallel postulate?"
        )
        versions = (
            "What versions of the frontend framework, backend runtime, "
            "and database did I say I was starting the project with?"
        )
        which_versions = (
            "Which versions of the programming language, backend framework, "
            "database, and frontend library did I say I was using for my project?"
        )
        libraries = "Which libraries are we currently using in the project?"
        technologies = "What technologies are used in my current setup?"
        middleware = "Which middleware would you recommend for designing an API for my project?"
        images = "What images are used in the current deployment setup?"
        self.assertTrue(retrieve_mod._list_question_keeps_all_passages(which))
        self.assertTrue(retrieve_mod._list_question_keeps_all_passages(versions))
        self.assertTrue(retrieve_mod._list_question_keeps_all_passages(which_versions))
        self.assertTrue(retrieve_mod._list_question_keeps_all_passages(libraries))
        self.assertTrue(retrieve_mod._list_question_keeps_all_passages(technologies))
        self.assertTrue(retrieve_mod._list_question_keeps_all_passages(middleware))
        self.assertTrue(retrieve_mod._list_question_keeps_all_passages(images))
        self.assertEqual(retrieve_mod._list_passage_budget(16, which), 32)
        self.assertEqual(retrieve_mod._list_passage_budget(16, versions), 32)
        self.assertEqual(retrieve_mod._list_passage_budget(16, which_versions), 32)
        self.assertEqual(retrieve_mod._list_passage_budget(16, libraries), 32)
        self.assertEqual(retrieve_mod._list_passage_budget(16, technologies), 32)
        self.assertEqual(retrieve_mod._list_passage_budget(16, middleware), 32)
        self.assertEqual(retrieve_mod._list_passage_budget(16, images), 32)

    def test_planning_howto_budget_and_aspects(self):
        planning = (
            "I'm planning to set up a translation feature in my app that "
            "needs to respond quickly. Can you help me with the best way "
            "to implement the API calls?"
        )
        howto = "What are some ways I can manage problems that come up when my API calls fail?"
        tools = "What tools can I use to create graphs and plots for math problems?"
        optimize = (
            "Considering my use of Redis caching, how can I optimize my "
            "system to reduce API latency?"
        )
        self.assertTrue(retrieve_mod._is_planning_howto_question(planning))
        self.assertTrue(retrieve_mod._is_planning_howto_question(howto))
        self.assertTrue(retrieve_mod._is_planning_howto_question(tools))
        self.assertTrue(retrieve_mod._is_planning_howto_question(optimize))
        self.assertEqual(retrieve_mod._list_passage_budget(16, planning), 24)
        self.assertEqual(retrieve_mod._list_passage_budget(16, howto), 24)
        self.assertEqual(retrieve_mod._list_passage_budget(16, optimize), 24)
        self.assertTrue(retrieve_mod._ordering_aspect_queries(planning))
        self.assertFalse(
            retrieve_mod._is_planning_howto_question(
                "What is the current timeout?"
            )
        )
        guided = (
            "How did you guide me through confirming whether a triangle "
            "fits the properties of a shape on a curved surface?"
        )
        self.assertTrue(retrieve_mod._is_planning_howto_question(guided))
        self.assertEqual(retrieve_mod._list_passage_budget(16, guided), 24)
        suggest = (
            "How would you suggest organizing my scraper and API code "
            "to make it easier to update and expand later on?"
        )
        approach = (
            "How should I approach error handling and deployment "
            "strategies to keep the system reliable?"
        )
        self.assertTrue(retrieve_mod._is_planning_howto_question(suggest))
        self.assertTrue(retrieve_mod._is_planning_howto_question(approach))
        self.assertEqual(retrieve_mod._list_passage_budget(16, suggest), 24)
        self.assertEqual(retrieve_mod._list_passage_budget(16, approach), 24)
        looking = "I'm looking to secure my cryptocurrency holdings. What options should I consider for storing my assets?"
        ways = "What are some good ways to unwind before bed that I could try?"
        plan = "Can you help me plan my workout schedule for a typical day?"
        info = (
            "What information should I look at to understand how well "
            "my API calls are performing?"
        )
        self.assertTrue(retrieve_mod._is_planning_howto_question(looking))
        self.assertTrue(retrieve_mod._is_planning_howto_question(ways))
        self.assertTrue(retrieve_mod._is_planning_howto_question(plan))
        self.assertTrue(retrieve_mod._is_planning_howto_question(info))
        self.assertEqual(retrieve_mod._list_passage_budget(16, looking), 24)
        self.assertEqual(retrieve_mod._list_passage_budget(16, ways), 24)
        self.assertEqual(retrieve_mod._list_passage_budget(16, plan), 24)
        self.assertEqual(retrieve_mod._list_passage_budget(16, info), 24)
        decide = (
            "I'm trying to decide on a neighborhood to move to. "
            "What factors should I consider when comparing different areas?"
        )
        self.assertTrue(retrieve_mod._is_planning_howto_question(decide))
        self.assertEqual(retrieve_mod._list_passage_budget(16, decide), 24)
        self.assertFalse(
            retrieve_mod._is_planning_howto_question(
                "Can you help me solve the differential equation dy/dx + y = e^x?"
            )
        )

    def test_memory_ie_skip_restriction_and_needles(self):
        port = (
            "Which port did I say my memory store was running on when I "
            "mentioned the connection error?"
        )
        prefix = "What prefix did I say all my API endpoints should have?"
        url = "What is the URL I set as the API endpoint for fetching stock prices?"
        friends = "How long have I been friends with Omar?"
        timeout = "What is the current timeout?"
        self.assertTrue(retrieve_mod._is_memory_ie_question(port))
        self.assertTrue(retrieve_mod._is_memory_ie_question(prefix))
        self.assertTrue(retrieve_mod._is_memory_ie_question(url))
        self.assertTrue(retrieve_mod._skip_restriction_pack(port))
        self.assertEqual(retrieve_mod._list_passage_budget(16, port), 24)
        needles = " ".join(retrieve_mod._did_i_say_needles(port)).lower()
        self.assertIn("port", needles)
        prefix_needles = " ".join(retrieve_mod._did_i_say_needles(prefix)).lower()
        self.assertIn("prefix", prefix_needles)
        url_needles = " ".join(retrieve_mod._did_i_say_needles(url)).lower()
        self.assertIn("url", url_needles)
        self.assertTrue(retrieve_mod._is_temporal_span_question(friends))
        self.assertEqual(retrieve_mod._list_passage_budget(16, friends), 20)
        self.assertFalse(retrieve_mod._is_memory_ie_question(timeout))
        self.assertFalse(retrieve_mod._skip_restriction_pack(timeout))
        first = (
            "What vector field did I first mention when asking about "
            "divergence and curl?"
        )
        pairs = (
            "What were the two pairs of numbers I mentioned having already "
            "solved the GCD for using the Euclidean algorithm?"
        )
        self.assertTrue(retrieve_mod._is_memory_ie_question(first))
        self.assertTrue(retrieve_mod._is_memory_ie_question(pairs))
        self.assertEqual(retrieve_mod._list_passage_budget(16, first), 24)
        first_needles = " ".join(retrieve_mod._did_i_say_needles(first)).lower()
        self.assertIn("vector field", first_needles)
        pairs_needles = " ".join(retrieve_mod._did_i_say_needles(pairs)).lower()
        self.assertIn("pairs", pairs_needles)
        when = "When did I meet Sarah at the conference?"
        self.assertTrue(retrieve_mod._is_memory_ie_question(when))
        self.assertEqual(retrieve_mod._list_passage_budget(16, when), 24)
        implemented = (
            "Have I implemented the language detection microservice "
            "using franc v6.1.0 before?"
        )
        completed = (
            "Have I completed the translation microservice that supports "
            "12 languages with 98% accuracy using the DeepL API v2?"
        )
        self.assertTrue(retrieve_mod._is_contradiction_probe_question(implemented))
        self.assertTrue(retrieve_mod._is_contradiction_probe_question(completed))
        self.assertTrue(retrieve_mod._skip_restriction_pack(implemented))
        self.assertTrue(retrieve_mod._skip_restriction_pack(completed))
        self.assertEqual(retrieve_mod._list_passage_budget(16, implemented), 20)
        self.assertEqual(retrieve_mod._list_passage_budget(16, completed), 20)
        self.assertTrue(retrieve_mod._ordering_aspect_queries(implemented))
        self.assertFalse(retrieve_mod._is_contradiction_probe_question(when))
        self.assertFalse(
            retrieve_mod._is_contradiction_probe_question(
                "What is the current timeout?"
            )
        )
        integrated = "Have I integrated Flask-Login for session management?"
        self.assertTrue(retrieve_mod._is_contradiction_probe_question(integrated))
        self.assertTrue(retrieve_mod._skip_restriction_pack(integrated))

    def test_skip_restriction_pack_for_ordering_and_summary(self):
        ordering = (
            "How did my discussions about translation services progress "
            "in order? Mention ONLY and ONLY ten items."
        )
        summary = (
            "Can you give me a clear summary of how my understanding "
            "developed over our conversations?"
        )
        timeout = "What is the current timeout?"
        self.assertTrue(retrieve_mod._skip_restriction_pack(ordering))
        self.assertTrue(retrieve_mod._skip_restriction_pack(summary))
        self.assertFalse(retrieve_mod._skip_restriction_pack(timeout))
        ttl = (
            "What is the TTL value set for caching recent translations "
            "in my Redis implementation?"
        )
        considering = (
            "Considering my needs for batch processing articles, dynamic "
            "query updates, and performance optimization, how does my "
            "requirements collectively shape the next milestone?"
        )
        brief = (
            "Can you give me a brief summary of how I planned and used "
            "the Japan Rail Pass during my trip?"
        )
        overview = (
            "Can you give me a detailed overview of how I can effectively "
            "establish and maintain a meal prepping routine?"
        )
        self.assertTrue(retrieve_mod._is_knowledge_update_question(ttl))
        self.assertFalse(retrieve_mod._is_knowledge_update_question(timeout))
        self.assertTrue(retrieve_mod._skip_restriction_pack(ttl))
        self.assertTrue(retrieve_mod._is_multi_session_question(considering))
        self.assertTrue(retrieve_mod._skip_restriction_pack(considering))
        self.assertTrue(retrieve_mod._is_comprehensive_summary_question(brief))
        self.assertTrue(retrieve_mod._is_comprehensive_summary_question(overview))
        self.assertEqual(retrieve_mod._list_passage_budget(16, ttl), 20)
        self.assertEqual(retrieve_mod._list_passage_budget(16, considering), 20)
        self.assertEqual(retrieve_mod._list_passage_budget(16, brief), 32)
        packed = [
            ("early", 0.4, "Session id: session_1.\nuser: core setup milestone"),
            (
                "late",
                0.1,
                "Session id: session_80.\nuser: translation services deploy",
            ),
        ]
        terms = ["translation services"]
        packed_order = retrieve_mod._pack_restriction_complete_passages(packed, terms)
        self.assertEqual(packed_order[0][0], "late")
        self.assertEqual(packed_order[1][0], "early")
        which = (
            "Which three mathematicians did I mention in relation to "
            "challenging the parallel postulate?"
        )
        self.assertFalse(retrieve_mod._use_session_remainders(which))
        self.assertFalse(retrieve_mod._use_session_remainders(ordering))
        self.assertTrue(
            retrieve_mod._use_session_remainders(
                "When is the grand opening of the dance studio?"
            )
        )
        ranked = [
            ("early", 0.4, "Session id: session_1.\nuser: core setup milestone"),
            (
                "late",
                0.1,
                "Session id: session_80.\nuser: translation services deploy",
            ),
        ]
        dropped = retrieve_mod._keep_focus_containing_passages(
            ranked, ["translation services"]
        )
        self.assertEqual([hit[0] for hit in dropped], ["late"])
        kept_all = retrieve_mod._keep_focus_containing_passages(ranked, [])
        self.assertEqual([hit[0] for hit in kept_all], ["early", "late"])


class PassageCurrentTruthTests(unittest.TestCase):
    def test_locomo_and_lme_session_times_parse(self):
        locomo = retrieve_mod._passage_event_time(
            "Session time: 1:56 pm on 8 May, 2023.\nSession id: session_8.\n"
        )
        lme = retrieve_mod._passage_event_time(
            "Session time: 2023/05/20 (Sat) 01:41.\nSession id: answer_fea2e4d3.\n"
        )
        beam = retrieve_mod._passage_event_time(
            "Session id: session_12.\nuser (time_anchor=March-15-2024): timeout is 15s\n"
        )
        self.assertEqual(locomo, datetime(2023, 5, 8, 13, 56))
        self.assertEqual(lme, datetime(2023, 5, 20, 1, 41))
        self.assertEqual(beam, datetime(2024, 3, 15))

    def test_packed_clip_keeps_first_and_last_session(self):
        filler = " ".join(f"filler{i}" for i in range(400))
        packed = (
            "Session id: session_1.\n"
            f"{filler}\n"
            "Session id: session_80.\n"
            "user (time_anchor=May-28-2024): late milestone about camping permits\n"
        )
        clipped = retrieve_mod._clip_passage_to_budget(
            packed, 60, needles=["unrelated needle"]
        )
        lowered = clipped.lower()
        self.assertIn("session_1", lowered)
        self.assertIn("session_80", lowered)

    def test_packed_beam_date_pin_sees_late_time_anchor(self):
        filler = "\n".join(f"user: filler line {i}" for i in range(20))
        packed = (
            "Session id: session_1.\n"
            f"{filler}\n"
            "user (time_anchor=March-15-2024): timeout is now 30s\n"
        )
        times = retrieve_mod._passage_event_times(packed)
        self.assertTrue(any(t.date() == datetime(2024, 3, 15).date() for t in times))
        pooled = retrieve_mod._date_hits_from_pool(
            {"packed": packed, "other": "Session time: 1:00 pm on 1 January, 2024.\n"},
            {"packed": 0.9, "other": 0.1},
            "What was the timeout on March 15, 2024?",
        )
        self.assertEqual([hit[0] for hit in pooled], ["packed"])

    def test_short_numeric_update_omits_stale_timeout(self):
        old = (
            "Session time: 2024/03/01 10:00.\nSession id: session_1.\n"
            "user (time_anchor=March-01-2024): timeout is 15s"
        )
        new = (
            "Session time: 2024/03/15 10:00.\nSession id: session_8.\n"
            "user (time_anchor=March-15-2024): timeout is now 30s"
        )
        self.assertTrue(retrieve_mod._passages_compete(old, new))
        kept, omitted = retrieve_mod._select_current_truth_passages(
            [("old", 0.1, old), ("new", 0.2, new)],
            include_history=False,
            now=datetime(2024, 3, 20),
        )
        self.assertEqual([hit[0] for hit in kept], ["new"])
        self.assertEqual([hit[0] for hit in omitted], ["old"])
        hist_kept, hist_omitted = retrieve_mod._select_current_truth_passages(
            [("old", 0.1, old), ("new", 0.2, new)],
            include_history=True,
            now=datetime(2024, 3, 20),
        )
        self.assertEqual(hist_omitted, [])
        self.assertEqual({hit[0] for hit in hist_kept}, {"old", "new"})

    def test_older_competing_claim_omitted_from_default(self):
        old = (
            "Session time: 2024/03/01 10:00.\nSession id: session_1.\n"
            "The dashboard API average response time is 400 milliseconds after the cache "
            "warmup and the timeout is 15 seconds on the gateway."
        )
        new = (
            "Session time: 2024/03/15 10:00.\nSession id: session_8.\n"
            "The dashboard API average response time is 120 milliseconds after the cache "
            "warmup and the timeout is 30 seconds on the gateway."
        )
        kept, omitted = retrieve_mod._select_current_truth_passages(
            [("old", 0.1, old), ("new", 0.2, new)],
            include_history=False,
            now=datetime(2024, 3, 20),
        )
        self.assertEqual([hit[0] for hit in kept], ["new"])
        self.assertEqual([hit[0] for hit in omitted], ["old"])

    def test_history_mode_keeps_both_competing_claims(self):
        old = (
            "Session time: 2024/03/01 10:00.\nSession id: session_1.\n"
            "The dashboard API average response time is 400 milliseconds after the cache "
            "warmup and the timeout is 15 seconds on the gateway."
        )
        new = (
            "Session time: 2024/03/15 10:00.\nSession id: session_8.\n"
            "The dashboard API average response time is 120 milliseconds after the cache "
            "warmup and the timeout is 30 seconds on the gateway."
        )
        kept, omitted = retrieve_mod._select_current_truth_passages(
            [("old", 0.1, old), ("new", 0.2, new)],
            include_history=True,
            now=datetime(2024, 3, 20),
        )
        self.assertEqual(omitted, [])
        self.assertEqual({hit[0] for hit in kept}, {"old", "new"})

    def test_history_mode_preserves_pin_order_when_recency_off(self):
        rome = (
            "Session time: 2:00 pm on 19 June, 2023.\n"
            "Jon took a short trip to Rome last week."
        )
        paris = (
            "Session time: 2:00 pm on 28 January, 2023.\n"
            "Jon was in Paris for the weekend."
        )
        kept, omitted = retrieve_mod._select_current_truth_passages(
            [("paris", 0.2, paris), ("rome", 0.9, rome)],
            include_history=True,
            recency_weight=0.0,
        )
        self.assertEqual(omitted, [])
        self.assertEqual([hit[0] for hit in kept], ["paris", "rome"])

    def test_corpus_relative_recency_ranks_2023_updates(self):
        old = (
            "Session time: 2023/05/01 10:00.\nSession id: session_1.\n"
            "The dashboard API average response time is 400 milliseconds after the cache "
            "warmup and the timeout is 15 seconds on the gateway."
        )
        new = (
            "Session time: 2023/06/01 10:00.\nSession id: session_8.\n"
            "The dashboard API average response time is 120 milliseconds after the cache "
            "warmup and the timeout is 30 seconds on the gateway."
        )
        kept, omitted = retrieve_mod._select_current_truth_passages(
            [("old", 0.2, old), ("new", 0.2, new)],
            include_history=False,
        )
        self.assertEqual([hit[0] for hit in kept], ["new"])
        self.assertEqual([hit[0] for hit in omitted], ["old"])
        corpus_now = retrieve_mod._corpus_now_from_hits(
            [("old", 0.2, old), ("new", 0.2, new)]
        )
        self.assertEqual(corpus_now.date(), datetime(2023, 6, 1).date())
        newer = retrieve_mod._passage_recency_score(new, now=corpus_now)
        older = retrieve_mod._passage_recency_score(old, now=corpus_now)
        self.assertGreater(newer, older)
        self.assertGreater(newer, 0.9)

    def test_as_of_cutoff_drops_later_competing_claim(self):
        september = (
            "Session time: 2023/09/10 10:00.\nSession id: session_4.\n"
            "Andrew still just has Toby, one dog, in the apartment."
        )
        october = (
            "Session time: 2023/10/20 10:00.\nSession id: session_9.\n"
            "Andrew adopted Buddy so he now has two pets, Toby and Buddy."
        )
        as_of = retrieve_mod._question_as_of_datetime(
            "How many pets did Andrew have, as of September 2023?"
        )
        self.assertEqual(as_of.date(), datetime(2023, 9, 30).date())
        currently = retrieve_mod._question_as_of_datetime(
            "What is John currently doing as a volunteer in August 2023?"
        )
        self.assertEqual(currently.date(), datetime(2023, 8, 31).date())
        visiting = retrieve_mod._question_as_of_datetime(
            "Which city was Calvin visiting in August 2023?"
        )
        self.assertEqual(visiting.date(), datetime(2023, 8, 31).date())
        year_visit = retrieve_mod._question_as_of_datetime(
            "Which country were Jolene and her mother visiting in 2010?"
        )
        self.assertEqual(year_visit.date(), datetime(2010, 12, 31).date())
        started = retrieve_mod._question_as_of_datetime(
            "What new activity has Tim started learning in August 2023?"
        )
        self.assertEqual(started.date(), datetime(2023, 8, 31).date())
        take_up = retrieve_mod._question_as_of_datetime(
            "Which new activity does Sam take up in October 2023?"
        )
        self.assertEqual(take_up.date(), datetime(2023, 10, 31).date())
        pick_up = retrieve_mod._question_as_of_datetime(
            "Which hobby did Dave pick up in October 2023?"
        )
        self.assertEqual(pick_up.date(), datetime(2023, 10, 31).date())
        first_half = retrieve_mod._question_as_of_datetime(
            "Was the first half of September 2022 a good month career-wise for Nate and Joanna? Answer yes or no."
        )
        self.assertEqual(first_half.date(), datetime(2022, 9, 15).date())
        last_week = retrieve_mod._question_as_of_datetime(
            "Which country was Jolene located in during the last week of August 2023?"
        )
        self.assertEqual(last_week.date(), datetime(2023, 8, 31).date())
        self.assertIsNone(
            retrieve_mod._question_as_of_datetime(
                "What is John currently doing as a volunteer?"
            )
        )
        kept, omitted = retrieve_mod._select_current_truth_passages(
            [("sep", 0.2, september), ("oct", 0.1, october)],
            include_history=False,
            as_of=as_of,
            now=as_of,
        )
        self.assertEqual([hit[0] for hit in kept], ["sep"])
        self.assertEqual([hit[0] for hit in omitted], ["oct"])

    def test_session_mmr_covers_distinct_sessions(self):
        hits = [
            (
                f"s{i}-a",
                0.1,
                f"Session time: 2024/03/15 10:00.\nSession id: session_9.\n"
                f"late session filler about the dashboard gateway timeout number {i} "
                f"milliseconds cache warmup extra tokens here",
            )
            for i in range(6)
        ] + [
            (
                "early",
                0.4,
                "Session time: 2024/01/02 10:00.\nSession id: session_1.\n"
                "early budget tracker sprint deadline and first ordering aspect",
            )
        ]
        diversified = retrieve_mod._diversify_passages_by_session(
            hits, limit=4, now=datetime(2024, 3, 20)
        )
        session_ids = {
            retrieve_mod._session_ids_from_text(hit[2])[0] for hit in diversified
        }
        self.assertIn("session_1", session_ids)
        self.assertGreaterEqual(len(session_ids), 2)
        pinned = retrieve_mod._diversify_passages_by_session(
            [
                (
                    "maria",
                    0.9,
                    "Session time: 2023/07/02 10:00.\nSession id: session_21.\n"
                    "Maria got in a car accident.",
                ),
                (
                    "john",
                    0.05,
                    "Session time: 2023/01/10 10:00.\nSession id: session_4.\n"
                    "John had a shattered windshield.",
                ),
            ]
            + [
                (
                    f"fill{i}",
                    0.02,
                    f"Session time: 2023/03/01 10:00.\nSession id: session_{i}.\n"
                    f"filler passage {i}",
                )
                for i in range(8)
            ],
            limit=3,
            recency_weight=0.0,
        )
        self.assertEqual(pinned[0][0], "maria")

    def test_chronological_neighbors_fill_skipped_sessions(self):
        selected = [
            (
                "late",
                0.1,
                "Session id: session_10.\nlate aspect of the ordering list",
            ),
            (
                "early",
                0.4,
                "Session id: session_1.\nearly aspect of the ordering list",
            ),
        ]
        pool = selected + [
            (
                "mid-prev",
                0.8,
                "Session id: session_9.\nneighbor just before the late session",
            ),
            (
                "unrelated",
                0.2,
                "Session id: session_5.\nneither neighbor nor selected",
            ),
        ]
        filled = retrieve_mod._fill_chronological_session_neighbors(
            selected, pool, limit=4
        )
        ids = [hit[0] for hit in filled]
        self.assertIn("late", ids)
        self.assertIn("early", ids)
        self.assertIn("mid-prev", ids)
        self.assertNotIn("unrelated", ids)
        self.assertLessEqual(len(filled), 4)

    def test_sort_passages_chronologically_by_session(self):
        late = "Session id: session_12.\nlate milestone deploy"
        early = "Session id: session_2.\nearly milestone setup"
        mid = "Session id: session_7.\nmiddle milestone crud"
        ordered = retrieve_mod._sort_passages_chronologically([late, early, mid])
        self.assertEqual(ordered, [early, mid, late])
        question = (
            "How did my discussions progress in order? "
            "Mention ONLY and ONLY ten items."
        )
        self.assertTrue(retrieve_mod._skip_restriction_pack(question))
        fronted = retrieve_mod._front_source_passages(
            [late, early, mid], question
        )
        chronological = retrieve_mod._sort_passages_chronologically(fronted)
        self.assertEqual(chronological[0], early)
        self.assertEqual(chronological[-1], late)

    def test_pin_timeline_endpoints_fronts_earliest_and_latest(self):
        late = "Session id: session_12.\nlate milestone deploy"
        early = "Session id: session_2.\nearly milestone setup"
        mid = "Session id: session_7.\nmiddle milestone crud"
        other = "Session id: session_4.\nside discussion"
        question = (
            "How did my discussions progress in order? "
            "Mention ONLY and ONLY ten items."
        )
        self.assertTrue(retrieve_mod._skip_restriction_pack(question))
        pinned = retrieve_mod._pin_timeline_endpoints(
            [mid, other, late, early], question
        )
        self.assertEqual(pinned[0], early)
        self.assertEqual(pinned[1], late)
        self.assertEqual(set(pinned[2:]), {mid, other})
        untouched = retrieve_mod._pin_timeline_endpoints(
            [mid, other, late, early], "What is the project name?"
        )
        self.assertEqual(untouched, [mid, other, late, early])

    def test_trim_keeps_timeline_endpoints_under_tight_budget(self):
        late = "Session id: session_12.\n" + ("late milestone deploy. " * 80)
        early = "Session id: session_2.\n" + ("early milestone setup. " * 80)
        fillers = [
            f"Session id: session_{index}.\n" + ("middle filler words. " * 80)
            for index in range(4, 10)
        ]
        question = (
            "How did my discussions progress in order? "
            "Mention ONLY and ONLY ten items."
        )
        pinned = retrieve_mod._pin_timeline_endpoints(
            [*fillers, late, early], question
        )
        self.assertEqual(pinned[0], early)
        self.assertEqual(pinned[1], late)
        kept, _, _, _ = retrieve_mod._trim_reader_memory(
            topic_block=[],
            text_lines=[],
            source_passages=pinned,
            historical_context=[],
            historical_ids=[],
            budget=160,
            query=question,
        )
        self.assertTrue(any("early milestone" in body for body in kept))
        self.assertTrue(any("late milestone" in body for body in kept))


class BeamDateStampTests(unittest.TestCase):
    def test_hyphenated_beam_anchor_parses(self):
        self.assertEqual(
            parse_date_string("March-15-2024"),
            datetime(2024, 3, 15),
        )

    def test_normalized_beam_anchor_parses(self):
        self.assertEqual(
            parse_date_string("March 15, 2024"),
            datetime(2024, 3, 15),
        )


if __name__ == "__main__":
    unittest.main()

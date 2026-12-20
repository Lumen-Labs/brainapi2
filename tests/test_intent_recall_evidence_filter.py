from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from src.constants.data import TextChunk
from src.constants.embeddings import Vector
from src.core.intent import retrieve as intent
from src.core.intent.recall_numeric import (
    constraint_state,
    number_anchors,
    strip_template,
)


@dataclass(frozen=True)
class Case:
    group: int
    name: str
    question: str
    evidence: str
    distractor: str
    wrong_number: str = ""


CASES = (
    Case(
        1,
        "acme-renewal",
        "When is Acme renewal due?",
        "Acme renewal is due Friday, assigned to Elena.",
        "Acme opened an office in Austin.",
    ),
    Case(
        1,
        "boreal-invoice",
        "Who approved the Boreal invoice?",
        "Silvia approved the Boreal invoice.",
        "Boreal launched an app.",
    ),
    Case(
        1,
        "lyra-maintenance",
        "When is Lyra maintenance scheduled?",
        "Lyra maintenance is scheduled Monday.",
        "Lyra posted a job ad.",
    ),
    Case(
        1,
        "orbit-safety",
        "Where is the Orbit safety folder?",
        "The Orbit safety folder is in the staff archive.",
        "Orbit launched its newsletter.",
    ),
    Case(
        1,
        "atlas-manager",
        "Who manages Atlas onboarding?",
        "Nico manages Atlas onboarding.",
        "Atlas bought a new keyboard.",
    ),
    Case(
        1,
        "ceres-incident",
        "What caused the Ceres login incident?",
        "The Ceres login incident was caused by a stale key.",
        "Ceres opened a design office.",
    ),
    Case(
        2,
        "acme-renewal-paraphrase",
        "Who owns the Acme contract extension?",
        "Acme renewal is due Friday, assigned to Elena.",
        "Acme opened an office in Austin.",
    ),
    Case(
        2,
        "boreal-invalid-paraphrase",
        "Why was the Boreal permit rejected?",
        "The Boreal license application failed because the signature was missing.",
        "Boreal launched an app.",
    ),
    Case(
        2,
        "lyra-launch-paraphrase",
        "When will the Lyra product debut?",
        "Lyra goes live on Monday.",
        "Lyra posted a job ad.",
    ),
    Case(
        2,
        "orbit-storage-paraphrase",
        "Where is the Orbit financial paperwork kept?",
        "Orbit receipts are archived in the blue binder.",
        "Orbit launched its newsletter.",
    ),
    Case(
        2,
        "atlas-pay-paraphrase",
        "Who authorizes Atlas salary adjustments?",
        "Atlas compensation raises require Vera's approval.",
        "Atlas bought a new keyboard.",
    ),
    Case(
        2,
        "ceres-failure-paraphrase",
        "Why did the Ceres sign-in outage occur?",
        "Ceres authentication broke after the certificate expired.",
        "Ceres opened a design office.",
    ),
    Case(
        3,
        "we-know",
        "What do we know about Acme renewal?",
        "Acme renewal is due Friday, assigned to Elena.",
        "Acme opened an office in Austin.",
    ),
    Case(
        3,
        "we-have",
        "What do we have about Boreal invoices?",
        "Boreal invoices go to Silvia for approval.",
        "Boreal launched an app.",
    ),
    Case(
        3,
        "my",
        "What do we know about my Lyra launch?",
        "Lyra launch moved to Monday.",
        "Lyra posted a job ad.",
    ),
    Case(
        3,
        "our",
        "What do we know about our Orbit receipts?",
        "Orbit receipts are archived in the blue binder.",
        "Orbit launched its newsletter.",
    ),
    Case(
        3,
        "me",
        "Do we have anything for me about Atlas onboarding?",
        "Atlas onboarding is managed by Nico.",
        "Atlas bought a new keyboard.",
    ),
    Case(
        3,
        "it",
        "What do we have about it, Ceres login?",
        "Ceres login broke after the certificate expired.",
        "Ceres opened a design office.",
    ),
    Case(
        4,
        "top-three",
        "What are the top 3 Atlas launch risks?",
        "Atlas launch risks include supplier delays.",
        "Atlas bought a new keyboard.",
    ),
    Case(
        4,
        "list-five",
        "List 5 Lyra onboarding blockers.",
        "Lyra onboarding blockers include missing access.",
        "Lyra posted a job ad.",
    ),
    Case(
        4,
        "past-two-weeks",
        "What happened with Acme renewal in the last 2 weeks?",
        "Acme renewal is due Friday, assigned to Elena.",
        "Acme opened an office in Austin.",
    ),
    Case(
        4,
        "in-two-weeks",
        "What is coming up for Boreal renewal in 2 weeks?",
        "Boreal renewal is scheduled for Friday.",
        "Boreal launched an app.",
    ),
    Case(
        4,
        "page-year-shaped",
        "What does page 2026 say about Orbit access policy?",
        "Orbit access policy requires staff approval.",
        "Orbit launched its newsletter.",
    ),
    Case(
        4,
        "version-number",
        "What changed in Ceres version 18 login controls?",
        "Ceres login controls now require hardware keys.",
        "Ceres opened a design office.",
    ),
    Case(
        5,
        "currency",
        "Who approved the $48,213 Boreal invoice?",
        "Silvia approved the USD 48213.00 Boreal invoice.",
        "Boreal launched an app.",
        "Silvia approved the USD 51842 Boreal invoice.",
    ),
    Case(
        5,
        "percentage",
        "Who set Atlas yield at 12.5%?",
        "Lia set Atlas yield at 12.50 percent.",
        "Atlas bought a new keyboard.",
        "Lia set Atlas yield at 12.6 percent.",
    ),
    Case(
        5,
        "unit",
        "Who approved the Ceres freezer at -5 °C?",
        "Vera approved the Ceres freezer at −5 °C.",
        "Ceres opened a design office.",
        "Vera approved the Ceres freezer at 5 °C.",
    ),
    Case(
        5,
        "month-and-year",
        "Who signed Lyra renewal on 18 March 2026?",
        "Nico signed Lyra renewal on March 18, 2026.",
        "Lyra posted a job ad.",
        "Nico signed Lyra renewal on March 18, 2025.",
    ),
    Case(
        5,
        "duration",
        "Who approved the Orbit notice period of 2 weeks?",
        "Maria approved the Orbit notice period of 2 weeks.",
        "Orbit launched its newsletter.",
        "Maria approved the Orbit notice period of 4 weeks.",
    ),
    Case(
        5,
        "counted-object",
        "Who counted 48,213 amber pebbles at Kestrel Point?",
        "Mira catalogued 48 213 amber pebbles at Kestrel Point.",
        "Kestrel changed office doors.",
        "Mira catalogued 51,842 amber pebbles at Kestrel Point.",
    ),
)


@dataclass
class FixtureGraph:
    rows: list[dict]

    def search_relationships(self, *, query_text, brain_id, **_kwargs):
        assert brain_id == "fixture-brain"
        return [
            row
            for row in self.rows
            if query_text.casefold() in row["description"].casefold()
        ]

    def get_neighbors(self, seeds, *, brain_id):
        assert brain_id == "fixture-brain"
        return {
            seed: [
                (
                    SimpleNamespace(
                        uuid=row["uuid"],
                        name=row["name"],
                        description=row["description"],
                        properties=row["properties"],
                    ),
                    SimpleNamespace(uuid=row["object_uuid"], name="", labels=[]),
                )
                for row in self.rows
                if seed == row["subject_uuid"]
            ]
            for seed in seeds
        }


@dataclass
class FixtureData:
    chunks: list[TextChunk]

    def get_text_chunks(self, *, query_text, brain_id, **_kwargs):
        assert brain_id == "fixture-brain"
        return [
            c for c in self.chunks if query_text.casefold() in c.text.casefold()
        ], []

    def search_bm25(self, query, brain_id, *, limit):
        assert query and brain_id == "fixture-brain" and limit
        return [(chunk, 10.0 - i) for i, chunk in enumerate(self.chunks)]

    def get_text_chunks_by_ids(self, ids, with_observations, brain_id):
        assert not with_observations and brain_id == "fixture-brain"
        return [chunk for chunk in self.chunks if str(chunk.id) in ids], []


def collect_fixture(
    monkeypatch,
    kind: str,
    question: str,
    candidates,
    *,
    recall: bool = True,
    verified=(),
    service=False,
    degraded=False,
):
    """Call the actual collector/reranker and passage fusion with local adapter stubs."""
    from src.services.api.controllers import retrieve as controller

    def verification(fact_id):
        return {"verification_state": "verified"} if fact_id in verified else {}

    docs = (
        [
            TextChunk(id=fact_id, text=body, metadata=verification(fact_id))
            for fact_id, body, _ in candidates
        ]
        if kind == "passage"
        else []
    )
    rows = (
        [
            {
                "kind": "relationship",
                "uuid": fact_id,
                "subject_uuid": f"subject-{fact_id}",
                "object_uuid": f"object-{fact_id}",
                "name": "",
                "description": body,
                "properties": {
                    "subject_name": "",
                    "fact_text": body,
                    **verification(fact_id),
                },
            }
            for fact_id, body, _ in candidates
        ]
        if kind == "graph"
        else []
    )
    data = FixtureData(docs)
    monkeypatch.setattr(controller.config, "search_enabled", True)
    monkeypatch.setattr(controller.config, "context_passage_mode", "hybrid")
    monkeypatch.setattr(
        controller, "_embed_query_vector", lambda _: SimpleNamespace(embeddings=[0.1])
    )
    monkeypatch.setattr(controller, "data_adapter", data)
    monkeypatch.setattr(
        controller,
        "vector_search",
        SimpleNamespace(
            search_data=lambda *_, **__: [
                Vector(id=fact_id, distance=distance, metadata={"resource_id": fact_id})
                for fact_id, _, distance in candidates
                if kind == "passage"
            ],
            search_nodes=lambda *_, **__: [
                Vector(id=f"subject-{fact_id}", distance=distance, metadata={})
                for fact_id, _, distance in candidates
                if kind == "graph"
            ],
            search_relationships=lambda *_, **__: [],
        ),
    )
    if degraded:
        def unavailable(*_args, **_kwargs):
            raise TimeoutError("fixture backend unavailable")

        monkeypatch.setattr(controller, "_seed_nodes_for_text", unavailable)
    if service:
        from src.core.intent.service import recall_facts

        return recall_facts(
            question=question,
            brain_id="fixture-brain",
            graph=FixtureGraph(rows),
            data=data if kind == "passage" else None,
        )
    return intent.collect_intent_facts(
        query=question,
        brain_id="fixture-brain",
        graph=FixtureGraph(rows),
        data=data if kind == "passage" else None,
        recall=recall,
    )


def case_candidates(case: Case):
    return [
        ("expected", case.evidence, 0.071235678 if case.group == 2 else 0.41),
        ("same-entity", case.distractor, 0.44),
        ("unrelated", "The picnic starts at noon at Elm Park.", 0.75),
        *([("wrong-number", case.wrong_number, 0.02)] if case.wrong_number else []),
    ]


@pytest.mark.parametrize("kind", ["passage", "graph"])
@pytest.mark.parametrize("case", CASES, ids=lambda c: f"g{c.group}-{c.name}")
def test_recall_matrix(monkeypatch, case, kind):
    facts, _ = collect_fixture(monkeypatch, kind, case.question, case_candidates(case))
    ids = [fact.fact_id for fact in facts]
    assert ids == ["expected"]


def test_real_passage_distance_not_fused_or_absent(monkeypatch):
    factual = "Lina scheduled the project launch on Monday."
    candidates = [
        ("dense-proof", factual, 0.071235678),
        *[(f"absent-{i}", factual, None) for i in range(10)],
        ("far", factual, 0.46),
    ]
    facts, distances = collect_fixture(
        monkeypatch,
        "passage",
        "What did we decide about Proton release ownership?",
        candidates,
    )
    assert [fact.fact_id for fact in facts] == ["dense-proof"]
    assert distances["dense-proof"] == 0.071235678
    assert distances["far"] == 0.46
    assert all(f"absent-{i}" not in distances for i in range(10))


@pytest.mark.parametrize("kind", ["graph", "passage"])
def test_tier_one_beats_close_tier_two(monkeypatch, kind):
    monkeypatch.setattr(intent, "verified_rank_boost", lambda: 10.0)
    facts, _ = collect_fixture(
        monkeypatch,
        kind,
        "Acme renewal due date?",
        [
            ("close", "Acme contract extends Friday.", 0.01),
            ("lexical", "Acme renewal is due Friday.", 0.49),
        ],
        verified=("close",),
    )
    assert [fact.fact_id for fact in facts] == ["lexical", "close"]
    assert facts[-1].status == "verified"


def test_single_anchor_query_and_rank_only_number(monkeypatch):
    facts, _ = collect_fixture(
        monkeypatch,
        "passage",
        "Renewal",
        [
            ("one-anchor", "Renewal: Friday.", None),
            ("noise", "The office is closed.", None),
        ],
    )
    assert [fact.fact_id for fact in facts] == ["one-anchor"]
    facts, _ = collect_fixture(
        monkeypatch,
        "passage",
        "Top 3 Atlas launch risks?",
        [
            ("no-number", "Atlas launch risks include delays.", None),
            ("matching-number", "Atlas launch risks include 3 delays.", None),
        ],
    )
    assert [fact.fact_id for fact in facts] == ["matching-number", "no-number"]


def test_check_mode_keeps_old_candidates_and_passage_distance_shape(monkeypatch):
    question = "What do we know about Atlas budget of $40?"
    candidates = [
        ("literal-other-amount", "Atlas budget of $60.", 0.06),
        ("matching-amount", "Atlas budget of $40.", 0.42),
    ]
    check, check_distances = collect_fixture(
        monkeypatch, "passage", question, candidates, recall=False
    )
    assert [fact.fact_id for fact in check] == [
        "matching-amount",
        "literal-other-amount",
    ]
    assert check_distances == {}
    recall, _ = collect_fixture(monkeypatch, "passage", question, candidates)
    assert [fact.fact_id for fact in recall] == ["matching-amount"]
    assert {"we", "know", "about"} <= set(intent.query_terms(question))
    assert not (
        {"we", "know", "about"} & set(intent.query_terms(question, recall=True))
    )


@pytest.mark.parametrize(
    "query,hard,soft",
    [
        ("top 3 risks", {}, {"3"}),
        ("top 3 agents", {}, {"3"}),
        ("there were 42", {}, {"42"}),
        ("40-seat license", {"count:seat": {"40"}}, set()),
        ("40 seats and 15 users", {"count:seat": {"40"}, "count:user": {"15"}}, set()),
        (
            "40 licences and 3 members",
            {"count:license": {"40"}, "count:member": {"3"}},
            set(),
        ),
        ("5 agents and 3 units", {"count:agent": {"5"}, "count:unit": {"3"}}, set()),
        (
            "16 GB and 40 requests/min",
            {"unit:gb": {"16"}, "rate:requests/min": {"40"}},
            set(),
        ),
        ("40 requests per minute", {"rate:requests/min": {"40"}}, set()),
        ("at 3 p.m. or 15:00", {"time:clock": {"15:00"}}, set()),
        ("at 12 am or 12:05 PM", {"time:clock": {"00:00", "12:05"}}, set()),
        ("at 09:30", {"time:clock": {"09:30"}}, set()),
        ("in the last 2 weeks at 3 pm", {"time:clock": {"15:00"}}, {"2"}),
        ("give me 2026 search results", {}, {"2026"}),
        ("in the last 2 weeks", {}, {"2"}),
        ("in 2 weeks", {}, {"2"}),
        ("at least 2 weeks' notice", {"unit:week": {"2"}}, set()),
        (
            "March 18, 2026",
            {"date-day": {"18"}, "date-month": {"3"}, "date-year": {"2026"}},
            set(),
        ),
        (
            "2026-03-08",
            {"date-year": {"2026"}, "date-month": {"3"}, "date-day": {"8"}},
            set(),
        ),
        ("as of 2026-03-08", {}, set()),
        ("Who counted 48,213 amber pebbles?", {"count:pebble": {"48213"}}, set()),
        ("-5 kg and 12.5%", {"unit:kg": {"-5"}, "percent": {"12.5"}}, set()),
        ("USD 48,213.00", {"currency:usd": {"48213"}}, set()),
        ("length 20kg", {"unit:kg": {"20"}}, set()),
        ("compare last 2 plans; plan 3", {"attribute:plan": {"3"}}, {"2"}),
        (
            "version v2, tier 1",
            {"attribute:version": {"2"}, "attribute:tier": {"1"}},
            set(),
        ),
        ("price: $40 and next 5 results", {"attribute:price": {"40"}}, {"5"}),
    ],
)
def test_numeric_anchor_roles(query, hard, soft):
    assert number_anchors(query) == (hard, soft)


@pytest.mark.parametrize("kind", ["graph", "passage"])
@pytest.mark.parametrize(
    "label,left,right", [("tier", "1", "2"), ("version", "2", "3")]
)
def test_numeric_conflicts_need_the_same_slot(monkeypatch, kind, label, left, right):
    question = f"What do we know about Acme renewal {label} {left}?"
    candidates = [
        ("expected", f"Acme renewal {label} {left} was approved.", 0.40),
        (
            "conflict",
            f"Acme renewal {label} {right} was approved for plan {left}.",
            0.02,
        ),
        ("missing", "Acme extended the contract on Friday.", 0.03),
        ("other-slot", f"Acme contract extensions use plan {left}.", 0.04),
    ]
    facts, _ = collect_fixture(monkeypatch, kind, question, candidates)
    assert [fact.fact_id for fact in facts] == ["expected", "missing", "other-slot"]
    expected, _ = number_anchors(question)
    other, _ = number_anchors(f"plan {left}")
    conflicting, _ = number_anchors(f"{label} {right}, plan {left}")
    assert constraint_state(expected, other) == "missing"
    assert constraint_state(expected, conflicting) == "conflict"


def test_recall_template_only_strips_a_prefix():
    assert strip_template("Tell me about Acme") == "acme"
    assert strip_template("What do we know about Acme") == "acme"
    assert strip_template("Notes: tell me about Acme") == "notes: tell me about acme"


def test_numeric_date_not_day_or_month_permutation():
    expected, _ = number_anchors("on 2026-03-08")
    correct, _ = number_anchors("8 March 2026")
    wrong, _ = number_anchors("3 August 2026")
    assert constraint_state(expected, correct) == "match"
    assert constraint_state(expected, wrong) == "conflict"


@pytest.mark.parametrize("kind", ["graph", "passage"])
@pytest.mark.parametrize(
    "question,correct,conflict",
    [
        (
            "Who approved the Acme 40 seat license?",
            "Elena approved the Acme 40-seat license.",
            "Elena approved the Acme 15 seat license.",
        ),
        (
            "Who approved the Acme meeting at 5 pm?",
            "Elena approved the Acme meeting at 17:00.",
            "Elena approved the Acme meeting at 3 pm.",
        ),
    ],
    ids=["seat-license", "clock-time"],
)
def test_recall_rejects_close_conflicting_count_or_clock(
    monkeypatch, kind, question, correct, conflict
):
    facts, _ = collect_fixture(
        monkeypatch,
        kind,
        question,
        [("correct", correct, 0.41), ("conflict", conflict, 0.02)],
    )
    assert [fact.fact_id for fact in facts] == ["correct"]


def test_seat_and_license_quantities_are_not_interchangeable():
    seat_query, _ = number_anchors("40 seat license")
    license_evidence, _ = number_anchors("15 licences")
    assert constraint_state(seat_query, license_evidence) == "missing"


def test_clock_time_and_duration_are_not_interchangeable():
    clock_query, _ = number_anchors("5 pm")
    duration_evidence, _ = number_anchors("15 minutes")
    assert constraint_state(clock_query, duration_evidence) == "missing"


def test_invalid_clock_forms_do_not_create_constraints():
    for value in ("15 pm", "25:00", "1:60", "12:30:45"):
        hard, _ = number_anchors(value)
        assert "time:clock" not in hard


@pytest.mark.parametrize("kind", ["graph", "passage"])
@pytest.mark.parametrize(
    "question,evidence,unrelated",
    [
        ("How much does the premium subscription cost?", "The Pro plan is priced at $49 monthly.", "The Pro plan renewed on Tuesday."),
        ("Which company runs our salaries?", "Gusto handles payroll.", "Gusto opened a new office."),
        ("What is the Acme license cost?", "Acme licences are priced at €25 a month.", "Acme licences renew in July."),
        ("Who processes Boreal salaries?", "Boreal payroll is run by Nina.", "Boreal moved its headquarters."),
        ("What is the new warranty pricing?", "The protection policy costs £40 per year.", "The protection policy is managed by Noor."),
        ("Where do I file the salary change?", "Payroll updates go in the employee portal.", "The employee portal lists holidays."),
        ("Who approves the Atlas subscription cost?", "Atlas plan pricing is approved by Vera.", "Atlas plan is owned by Kaia."),
        ("How much is the Ceres support plan priced at?", "Ceres support costs $40.", "Ceres support starts on Thursday."),
    ],
)
def test_supported_paraphrase_proxy(monkeypatch, kind, question, evidence, unrelated):
    facts, _ = collect_fixture(monkeypatch, kind, question, [
        ("expected", evidence, 0.15),
        ("noise", unrelated, 0.30),
    ])
    assert [fact.fact_id for fact in facts] == ["expected"]


@pytest.mark.parametrize("kind", ["graph", "passage"])
@pytest.mark.parametrize(
    "question,candidates,expected",
    [
        ("How many seats on the Acme plan?", [("seat-record", "Acme has 25 seats.", 0.15)], {"seat-record"}),
        ("Does the Acme plan have 25 seats?", [("seat-record", "Acme has 25 seats.", 0.15), ("wrong", "Acme has 20 seats.", 0.02)], {"seat-record"}),
        ("What time is the standup?", [("first", "Standup at 9:30am.", 0.15), ("second", "Standup at 09:30.", 0.15)], {"first", "second"}),
        ("Is the standup at 09:30?", [("first", "Standup at 9:30am.", 0.15), ("second", "Standup at 09:30.", 0.15), ("wrong", "Standup at 10am.", 0.02)], {"first", "second"}),
    ],
)
def test_requested_seat_and_clock_examples(monkeypatch, kind, question, candidates, expected):
    facts, _ = collect_fixture(monkeypatch, kind, question, candidates)
    assert {fact.fact_id for fact in facts} == expected


@pytest.mark.parametrize("kind", ["graph", "passage"])
@pytest.mark.parametrize(
    "question,candidates,degraded,expected",
    [
        ("Anything about Acme?", [], False, True),
        ("What is our office dog's name?", [("invoice", "Acme invoice is due Friday.", 0.48)], False, True),
        ("What is the Acme renewal price?", [("owner", "Acme renewal is owned by Elena.", 0.04), ("date", "Acme renewal is due Friday.", 0.15)], False, True),
        ("Anything about Acme?", [], True, None),
    ],
)
def test_recall_no_match_tri_state(monkeypatch, kind, question, candidates, degraded, expected):
    result = collect_fixture(monkeypatch, kind, question, candidates, service=True, degraded=degraded)
    assert result.no_match is expected
    assert not result.facts
    if expected is True:
        assert result.text == f"No matching facts in this brain for: {question}"


@pytest.mark.parametrize(
    "template",
    ["{} 7", "top {} 3", "May {} 5", "counted {} 25 objects", "USD {} 5",
     "tier {} 2", "7 {} seats", "7 {} requests/min", "7 {} GB", "in the last {} 2 weeks"],
)
@pytest.mark.parametrize("filler", [" " * 50_000, "a " * 20_000], ids=["spaces", "words"])
def test_numeric_context_processing_is_bounded(filler, template):
    from time import perf_counter

    text = template.format(filler)
    # Repeat only after a scheduler-delayed sample; do not time fixture setup.
    for _ in range(3):
        start = perf_counter()
        number_anchors(text)
        intent.lexical_query(text)
        if perf_counter() - start < 0.050:
            break
    else:
        pytest.fail("numeric context parsing exceeded 50 ms in three samples")

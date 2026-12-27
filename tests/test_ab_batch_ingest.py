"""Offline-only checks: the experiment never needs live endpoints during pytest."""

import json
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from scripts import ab_batch_ingest as ab
from scripts.ab_batch_metrics import (
    candidate_pairs,
    compare,
    graph_metrics,
    matched,
    merge_metrics,
)

FIXTURE = json.loads(ab.FIXTURE.read_text())
BRAIN = "abfaa" + "b" * 16


def node(i, name, family, vector):
    return {"id": i, "name": name, "family": family, "ckey": str(i), "vector": vector}


NODES = [
    node(1, "FAA", "ORG", [1, 0]),
    node(2, "Federal Aviation Administration", "ORG", [0, 1]),
    node(3, "Airport", "PLACE", [1, 0]),
    node(4, "AIM", "DOCUMENT", [1, 0]),
]
EDGES = [
    {"tail": 1, "predicate": "manages", "tip": 3, "sources": ["abc", "abc", "def"]},
    {"tail": 2, "predicate": "manages", "tip": 3, "sources": ["ghi"]},
]


def test_corpus_and_answers():
    ids = [int(i) for i, _, _ in FIXTURE["units"]]
    assert ids == [
        i
        for low, high in [
            (1, 5),
            (9, 13),
            (16, 18),
            (25, 25),
            (31, 34),
            (55, 57),
            (88, 92),
            (94, 96),
            (99, 102),
            (108, 110),
            (120, 123),
        ]
        for i in range(low, high + 1)
    ]
    assert all(
        FIXTURE["sources"][ref].startswith("https://www.faa.gov/")
        for _, ref, _ in FIXTURE["units"]
    )
    texts = [text for _, _, text in FIXTURE["units"]]
    for _, *p in FIXTURE["gold"]:
        assert matched({"source_passages": texts}, p)
        assert not matched({"source_passages": texts, "degraded": ["partial"]}, p)
    assert not matched({"source_passages": ["blue", "taxiway"]}, ["taxiway", "blue"])


def test_candidates_and_components():
    metrics = graph_metrics(NODES, EDGES, lambda _: True)
    assert metrics["duplicate_pairs_per_100"] == 25
    assert metrics["unconnected_duplicates"] == 0
    assert metrics["largest_component_share"] == 0.75
    assert metrics["isolated"] == 1
    assert metrics["tiny_component_facts"] == 0
    assert metrics["corroborated_share"] == 0.5
    assert metrics["cross_chunk_link_rate"] == 0.5
    assert metrics["triples"] == [("1", "MANAGES", "3"), ("2", "MANAGES", "3")]
    disconnected = graph_metrics(NODES, EDGES[:1], lambda _: True)
    assert disconnected["unconnected_duplicates"] == 1
    assert disconnected["tiny_component_facts"] == 1
    assert graph_metrics(NODES, EDGES, lambda _: False)["duplicate_pairs_per_100"] == 0
    assert (
        len(
            list(
                candidate_pairs([NODES[0], node(5, "Administration", "ORG", [1, 0.1])])
            )
        )
        == 1
    )
    assert len(list(candidate_pairs([NODES[0], node(1, "Other", "ORG", [0, 1])]))) == 1
    with pytest.raises(ValueError):
        list(candidate_pairs([node(4, "X", "ORG", [0, 0])]))


def test_cluster_sample_and_tiers():
    ledger = [
        {"canonical": str(i), "surface": str(i), "method": method, "type": "ORG"}
        for i in range(60)
        for method in ("new", "llm")
    ]
    yes = merge_metrics(ledger, lambda _: True)
    assert len(yes["false_merge_sample"]) == 50
    assert yes["merge_precision"] == 1
    assert yes["tier_mix"] == {"new": 0.5, "llm": 0.5}
    assert merge_metrics(ledger[::-1], lambda _: True) == yes
    assert merge_metrics(ledger[::2], lambda _: True)["merge_precision"] is None


def test_only_fresh_local_destinations(monkeypatch):
    client = Mock()
    with pytest.raises(ValueError):
        ab.request(client, "existing", "/ingest/")
    client.request.assert_not_called()
    monkeypatch.setenv("AB_API_PORT", "8080@not-local")
    with pytest.raises(ValueError):
        ab.port("API", 8000)


@pytest.mark.parametrize(
    "status", ["rollback_failed", "publish_partial", "partial_failed"]
)
def test_failed_publication_is_not_counted(monkeypatch, status):
    responses = iter([{"task_id": "task"}, {"status": status}])
    monkeypatch.setattr(ab, "request", lambda *a: next(responses))
    with pytest.raises(RuntimeError, match=status):
        ab.ingest_one(None, BRAIN, None, "S", ("/ingest/", {}))


def test_wrong_mode_wrong_cap_or_skipped_unit():
    batch = {
        "resolve_mode": "batch",
        "resolve_state": "resolved",
        "extract_concurrency": 4,
        "units": {"u": {"state": "complete"}},
    }
    for arm in ("B1", "A16"):
        with pytest.raises(RuntimeError):
            ab.check_run(arm, 1, batch)
    batch["units"]["u"]["revision_status"] = "skipped_ambiguous"
    with pytest.raises(RuntimeError):
        ab.check_run("B4", 1, batch)


@pytest.mark.parametrize("arm", ab.ARMS)
def test_loopback_arm_in_memory(monkeypatch, arm):
    tasks = {}
    observed = []
    corpus = [t for _, _, t in FIXTURE["units"]]

    def handle(req):
        assert req.url.host == "127.0.0.1"
        assert req.url.params["brain_id"].startswith("abfaa")
        if req.url.path == "/retrieve/context":
            return httpx.Response(
                200, json={"source_passages": corpus, "no_match": False}
            )
        if req.method == "GET":
            return httpx.Response(200, json={"status": "completed"})
        body = json.loads(req.content)
        observed.append(req.url.path)
        task = str(id(req))
        count = len(body.get("documents", [None]))
        assert not body["skip_enrichment"]
        row = {
            "status": "completed",
            "units": {str(i): {"state": "complete"} for i in range(count)},
        }
        if arm.startswith("B"):
            assert count == 20 and body["resolve_mode"] == "batch"
            row.update(
                resolve_mode="batch",
                resolve_state="resolved",
                resolve_usage={
                    "calls": 1,
                    "input_tokens": 8,
                    "output_tokens": 2,
                    "cached_tokens": 0,
                },
                extract_concurrency=4 if arm == "B4" else 16,
                merge_ledger=[
                    {
                        "method": "exact",
                        "canonical": "C",
                        "surface": "FAA",
                        "type": "ORG",
                    }
                ],
            )
        elif arm == "A16":
            assert count == 40 and body["resolve_mode"] == "legacy"
        else:
            assert body["data"]["text_data"] in corpus
        tasks[task] = row
        return httpx.Response(202, json={"task_id": task})

    mongo = defaultdict(
        lambda: {
            "ingest_runs": SimpleNamespace(
                find_one=lambda query, _: tasks.get(query.get("_id"))
            )
        }
    )
    cache = Mock()
    cache.hget.return_value = json.dumps(
        {
            "data": json.dumps(
                {
                    "cost": {
                        "stages": {
                            "scout": {"latency_ms": 10, "calls": 1, "input_tokens": 8},
                            "embed": {"calls": 1},
                        }
                    }
                }
            )
        }
    )
    judge = Mock(calls=0, tokens=0, return_value=True)
    monkeypatch.setattr(ab, "read_graph", lambda *args: (NODES, EDGES))
    with httpx.Client(
        base_url="http://127.0.0.1", transport=httpx.MockTransport(handle)
    ) as client:
        row = ab.run_arm(arm, FIXTURE, client, mongo, cache, None, Mock(), judge)
    assert len(row["gold"]) == 30 and row["gold_rate"] == 1
    assert row["metered_llm_calls"] == 40 and row["metered_llm_tokens"] == 320
    assert row["stages"]["scout"]["latency_ms"] == 400
    assert row["ingest_llm_calls"] == (42 if arm.startswith("B") else 40)
    assert row["ingest_llm_tokens"] == (340 if arm.startswith("B") else 320)
    assert observed == (
        ["/ingest/batch"] * 2
        if arm.startswith("B")
        else ["/ingest/batch"]
        if arm == "A16"
        else ["/ingest/"] * 40
    )


def test_acceptance_rejects_small_sample_and_regressions():
    rows = {
        name: {
            **graph_metrics(NODES, EDGES, lambda _: False),
            "statuses": {"completed": 1},
            "units_per_hour": 2 if name.startswith("B") else 1,
            "gold_rate": 0.8,
            "gold": [{"degraded": False}],
            "false_merge_sample": [{}] * 50,
            "merge_precision": 0.98,
            "missing_costs": 0,
        }
        for name in ab.ARMS
    }
    assert compare(rows)
    assert rows["B4"]["throughput_gain_pct"] == 100
    assert rows["B1"]["jaccard_vs_s"] == 1
    for field, value in (
        ("false_merge_sample", [{}] * 49),
        ("merge_precision", 0.97),
        ("gold_rate", 0.7),
        ("unconnected_duplicates", 1),
        ("missing_costs", 1),
        ("isolated", 2),
    ):
        assert not compare({**rows, "B1": {**rows["B1"], field: value}})


def test_unknown_tokens_are_not_zero():
    cache = Mock()
    cache.hget.return_value = json.dumps(
        {"data": {"cost": {"stages": {"architect": {"calls": 1}}}}}
    )
    row = ab.read_costs(
        cache,
        BRAIN,
        [
            {
                "units": {"unit": {}},
                "resolve_mode": "batch",
                "resolve_usage": {
                    "calls": 1,
                    "input_tokens": None,
                    "output_tokens": None,
                },
            }
        ],
    )
    assert row["ingest_llm_calls"] == 2
    assert row["ingest_llm_tokens"] is None


def test_reject_unknown_judgement_and_stop_at_budget():
    judge = object.__new__(ab.Judge)
    judge.client = Mock()
    judge.limit = 1
    judge.calls = judge.tokens = 0
    judge.client.complete.return_value = SimpleNamespace(total_tokens=5, text="unsure")
    with pytest.raises(ValueError):
        judge([])
    with pytest.raises(RuntimeError, match="budget"):
        judge([])
    assert judge.calls == 1 and judge.tokens == 5


def test_do_not_retry_an_ambiguous_submission():
    client = Mock()
    client.request.return_value = httpx.Response(
        503, json={"detail": "Database unavailable"}
    )
    with pytest.raises(RuntimeError, match="503"):
        ab.request(client, BRAIN, "/ingest/", {})
    client.request.assert_called_once()


def test_snapshot_join_normalizes_prefixed_ids(monkeypatch):
    import sys
    from unittest.mock import MagicMock

    identity = SimpleNamespace(
        canonical_key=lambda _: "key", type_family=lambda _: "ORG"
    )
    monkeypatch.setitem(sys.modules, "src.core.saving.batch_identity", identity)
    graph = MagicMock()
    session = graph.session.return_value.__enter__.return_value
    session.run.return_value.data.side_effect = [
        [{"id": "a", "uuid": "u", "type": "Company", "name": "Company"}],
        [],
    ]
    milvus = Mock()
    it = milvus.query_iterator.return_value
    it.next.side_effect = [[{"uuid": "node:u", "embeddings": [1, 2]}], []]
    nodes, edges = ab.read_graph(graph, milvus, BRAIN)
    assert not edges and nodes[0]["vector"] == [1, 2]
    assert nodes[0]["ckey"] == "key"
    it.close.assert_called_once()
    assert "HUB_BRIDGE" in session.run.call_args.args[0]


def test_report_rejects_reused_brain(tmp_path):
    for arm in ab.ARMS:
        (tmp_path / f"{arm}.json").write_text(json.dumps({"arm": arm, "brain": BRAIN}))
    with pytest.raises(ValueError, match="Incompatible"):
        ab.report(tmp_path, "fixture")


def test_provider_exceptions_not_printed(monkeypatch, capfd, tmp_path):
    import sys

    monkeypatch.setattr(
        ab, "execute", Mock(side_effect=RuntimeError("private diagnostic"))
    )
    monkeypatch.setattr(
        sys, "argv", ["ab_batch_ingest.py", "run4", "--out", str(tmp_path)]
    )
    assert ab.main() == 2
    assert "private diagnostic" not in capfd.readouterr().err

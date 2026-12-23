"""Offline, candidate-injected tests; no model, database or worker imports."""

import hashlib
from random import Random

import pytest

from src.core.saving.batch_identity import (
    canonical_key,
    normalize_name,
    resolve_mentions,
    strong_ids,
    type_family,
)
from src.core.saving.identity import stable_node_id


def mention(mid, surface, kind="Organization", **attrs):
    return {"mention_id": mid, "surface": surface, "type": kind, **attrs}


def choose_first(_profile, choices):
    return choices[0]["id"]


def test_key_normalization():
    m = mention("x", " “The   Ａcme-Labs, S.r.l.” ", "company")
    assert type_family(m["type"]) == "ORG"
    assert normalize_name(m["surface"]) == "acme labs"
    assert canonical_key(m) == hashlib.sha256(b"acme labs|ORG").hexdigest()
    assert canonical_key(m) == canonical_key(mention("y", "ACME Labs Inc.", "agency"))


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("https://www.example.org/", "example.org"),
        ("https://doi.org/10.1000/Xy", "10.1000/xy"),
        ("A@EXAMPLE.ORG", "a@example.org"),
        ("FAA Form 8710-1", "Form No. 8710-1"),
        ("14 CFR 61.57", "Recent experience, 14 C.F.R. § 61.57"),
    ],
)
def test_identifiers(a, b):
    one, two = mention("a", a), mention("b", b)
    assert strong_ids(one) == strong_ids(two) != []
    assert canonical_key(one) == canonical_key(two)
    assert len(resolve_mentions([one, two])["nodes"]) == 1


def test_same_name_different_ids_and_untyped_bridge():
    rows = [
        mention(str(i), "Same regulation", "Regulation", strong_ids=ids)
        for i, ids in enumerate(
            [{"citation": "14 CFR 61.57"}, {}, {"citation": "14 CFR 61.59"}]
        )
    ]
    result = resolve_mentions(rows, decide=choose_first)
    assert len(result["nodes"]) == 2
    assert result["by_mention"]["0"] != result["by_mention"]["2"]
    replay = resolve_mentions(rows, existing=result["nodes"].values())
    assert result["by_mention"] == replay["by_mention"]


def test_same_citation_with_different_wording_and_conflicting_neighbour():
    names = ["Recency 14 CFR 61.57", "14 CFR §61.57 flying", "Recency 14 CFR 61.59"]
    rows = [
        mention(str(i), n, "Regulation", name_embedding=[1, 0])
        for i, n in enumerate(names)
    ]
    result = resolve_mentions(rows, decide=choose_first)["by_mention"]
    assert result["0"] == result["1"] != result["2"]


def test_acronym_canonical_replay_shuffle_and_cache():
    a, b = (
        mention("a", "FAA", description="Agency"),
        mention("b", "Federal Aviation Administration", description="US regulator"),
    )
    rows = [a, b, mention("c", "The FAA, Inc."), mention("d", "Airports", "Place")]
    result = resolve_mentions(rows, decide=choose_first)
    assert len(result["nodes"]) == 2
    uuid = result["by_mention"]["a"]
    assert uuid == result["by_mention"]["b"] == result["by_mention"]["c"]
    rep = result["nodes"][uuid]
    assert uuid == stable_node_id(rep["name"], rep["type"])
    assert rep["ckey"] == min(canonical_key(a), canonical_key(b))
    assert set(rep["description"].split(" | ")) == {"Agency", "US regulator"}
    assert rep["aliases_norm"] == ["faa", "federal aviation administration"]
    assert [r["method"] for r in result["ledger"]].count("llm") == 1
    for seed in range(3):
        Random(seed).shuffle(rows)
        assert resolve_mentions(rows, decide=choose_first) == result
    assert (
        resolve_mentions(rows, existing=result["nodes"].values())["nodes"]
        == result["nodes"]
    )
    first = resolve_mentions([b])
    second = resolve_mentions([a], recent=first["nodes"].values(), decide=choose_first)
    assert first["by_mention"]["b"] == second["by_mention"]["a"]


def test_no_guessing_missing_or_rejected_decision():
    rows = [mention("a", "FAA"), mention("b", "Federal Aviation Administration")]
    for callback in (None, lambda *_: None, lambda *_: "not a candidate"):
        assert len(resolve_mentions(rows, decide=callback)["nodes"]) == 2


def test_type_conflict_cannot_link_crossing_alias_bridge():
    a = mention("a", "Alpha labs", aliases=["Beta labs"])
    b = mention("b", "Beta labs", aliases=["Gamma labs"])
    c = mention("c", "Gamma labs", "person")
    ids = resolve_mentions([a, b, c])["by_mention"]
    assert ids["a"] == ids["b"] != ids["c"]


def test_event_time_and_no_fuzzy_identity():
    rows = [
        mention(str(i), name, "event", happened_at=date, name_embedding=[1, 0])
        for i, (name, date) in enumerate(
            [
                ("Flight review", "2026-02-01"),
                ("Flight review", "01/02/2026"),
                ("Flight review", "2026-02-02"),
                ("Flight reviews", "2026-02-02"),
                ("Flight review", "2026-02-02T15:00:00"),
            ]
        )
    ]
    result = resolve_mentions(rows, decide=choose_first)
    assert len(result["nodes"]) == 4
    assert result["by_mention"]["0"] == result["by_mention"]["1"]


def test_representative_bounded_and_only_one_call():
    seen = []

    def decide(profile, candidates):
        seen.append((profile, candidates))
        return candidates[-1]["id"], "stub"

    seeds = [
        {
            "name": f"Flight Agency {i}",
            "type": "ORG",
            "uuid": str(i),
            "name_embedding": [1, 0],
            "description": "x" * 1000,
        }
        for i in range(8)
    ]
    mentions = [
        mention(f"a{i}", "Flight Office", description="y" * 1000, name_embedding=[1, 0])
        for i in range(10)
    ]
    result = resolve_mentions(mentions, existing=seeds, decide=decide)
    assert len(seen) == 1
    profile, candidates = seen[0]
    assert len(candidates) == 5
    assert len(profile["members"]) == 3
    assert all(len(p["description"]) <= 400 for p in [profile, *candidates])
    assert set(result["nodes"]) == {candidates[-1]["id"]}
    assert [r["model"] for r in result["ledger"]].count("stub") == 1


def test_legacy_and_cache_same_uuid_fixed_labels():
    old = {
        "uuid": "old",
        "name": "Air Agency",
        "type": "agency",
        "labels": ["Agency", "Org"],
        "properties": {"aliases_norm": ["faa"]},
    }
    stale = {**old, "name": "Old air agency"}
    result = resolve_mentions([mention("a", "FAA")], recent=[stale], existing=[old])
    assert result["nodes"]["old"]["name"] == "Air Agency"
    assert result["nodes"]["old"]["labels"] == old["labels"]


@pytest.mark.parametrize(
    ("one", "two", "vector", "count"),
    [
        ("FAA Office", "FAA Branch", [0.95, 0.2], 1),
        ("FAA Office", "FAA Branch", [0.1, 0.8], 2),
        ("Af", "Ax", [1, 0], 2),
        ("aaaaaaa", "aaaaa", [1, 0], 2),
        ("Flight school", "Flight desk", [0.0, 0.0], 2),
    ],
)
def test_cosine_threshold_and_short_names(one, two, vector, count):
    rows = [
        mention("a", one, name_embedding=[1, 0]),
        mention("b", two, name_embedding=vector),
    ]
    assert len(resolve_mentions(rows)["nodes"]) == count


def test_duplicate_mention_ids_raise_not_overwrite():
    with pytest.raises(ValueError, match="Duplicate"):
        resolve_mentions([mention("dup", "A"), mention("dup", "B")])


def test_source_uuid_supersedes_legacy_name():
    ref = {"uuid": "published", "name": "Earlier name", "type": "ORG"}
    newer = mention("m", "New public name", source_uuid="published")
    result = resolve_mentions([newer], existing=[ref])
    assert result["by_mention"]["m"] == "published"
    assert result["nodes"]["published"]["aliases"] == ["New public name"]


def test_vector_only_graph_hit_with_no_token_overlap():
    m = mention("m", "US aviation authority", name_embedding=[1, 0])
    published = {
        "uuid": "u",
        "name": "Air Agency",
        "type": "ORG",
        "hit_for": [canonical_key(m)],
    }
    cached = {**published, "name_embedding": [1, 0]}
    result = resolve_mentions([m], existing=[published], recent=[cached])
    assert result["by_mention"]["m"] == "u"
    assert result["ledger"][0]["score"] == 1


def test_existing_nodes_never_coalesced_by_alias():
    refs = [
        {
            "uuid": str(i),
            "name": "Agency " + str(i),
            "type": "ORG",
            "aliases": ["Agency"],
        }
        for i in [1, 2]
    ]
    result = resolve_mentions(
        [mention("a", "Agency 1"), mention("b", "Agency 2")], existing=refs
    )
    assert result["by_mention"] == {"a": "1", "b": "2"}

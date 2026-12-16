"""Offline context-render replay with public FAR text from the checked-in eval corpus.

Only datastore responses are stubbed. Both arms call the actual POST route.
This is a fixed evidence-pool fixture, not a test of live retrieval or an LLM.
"""

import json
from pathlib import Path
from statistics import median
from unittest.mock import patch

from test_context_retrieve_fallback import _client, _stubbed_adapters

from src.constants.data import TextChunk
from src.core.intent.compact_context import count_context_tokens

_DATA = Path(__file__).resolve().parents[1] / "evals/datasets/versioned_rules"
# Deliberately keep answer passages at ranks 4–7 so top-3 truncation would fail.
_CASES = {
    "vr-far-asof-far-13.003-v1": 4,
    "vr-far-asof-far-13.106-1-v1": 5,
    "vr-far-asof-far-13.201-v7": 6,
    "vr-far-asof-far-13.402-v2": 7,
    "vr-far-asof-far-15.403-4-v4": 6,
    "vr-far-asof-far-16.203-4-v2": 7,
}


def _records(name):
    with (_DATA / f"{name}.jsonl").open(encoding="utf-8") as file:
        return {row["id"]: row for line in file if (row := json.loads(line))}


def _passage(doc):
    return f"## {doc['title']}\n\n{doc['text']}"


def test_replay_public_far_contexts_via_post():
    from src.services.api.controllers import retrieve as retrieve_mod

    corpus = _records("corpus")
    questions = _records("questions")
    print(
        "\ncase | full tokens | compact tokens | full phrase | compact phrase\n---|---:|---:|---:|---:"
    )
    full_sizes, small_sizes, full_coverage, small_coverage = [], [], [], []
    client = _client()
    for case, rank in _CASES.items():
        question = questions[case]
        gold = question["gold"].casefold()
        target = corpus[question["source_doc"]]
        distractors = [
            doc
            for doc in corpus.values()
            if doc["id"].startswith(("far-19.", "far-25.", "far-42.", "far-52."))
            and len(doc["text"]) > 1800
            and gold not in doc["text"].casefold()
        ][:14]
        assert len(distractors) == 14
        bodies = [
            (_passage(a) + "\n\n" + _passage(b), a)
            for a, b in zip(distractors[::2], distractors[1::2])
        ]
        bodies.insert(rank - 1, (_passage(target), target))
        chunks = [
            TextChunk(
                id=doc["id"],
                text=text,
                metadata={"source_key": doc["id"], "source_title": doc["title"]},
            )
            for text, doc in bodies
        ]
        ranks = [(chunk.id, i + 0.1, chunk.text) for i, chunk in enumerate(chunks)]
        with _stubbed_adapters(retrieve_mod, []) as (_emb, _vs, _g, data):
            data.get_text_chunks_by_ids.return_value = (chunks, [])
            with patch.object(retrieve_mod, "_retrieve_passages", return_value=ranks):
                payload = {"text": question["question"], "include_history": False}
                full = client.post("/retrieve/context", json=payload)
                small = client.post(
                    "/retrieve/context", json={**payload, "context_format": "compact"}
                )
        assert full.status_code == small.status_code == 200
        baseline, compact = full.json(), small.json()
        full_text, compact_text = (
            baseline.pop("text_context"),
            compact.pop("text_context"),
        )
        assert baseline == compact
        assert gold not in " ".join(baseline["source_passages"][:3]).casefold()
        full_sizes.append(count_context_tokens(full_text))
        small_sizes.append(count_context_tokens(compact_text))
        full_coverage.append(gold in full_text.casefold())
        small_coverage.append(gold in compact_text.casefold())
        print(
            f"{case} | {full_sizes[-1]} | {small_sizes[-1]} | {int(full_coverage[-1])} | {int(small_coverage[-1])}"
        )
    print(
        f"Median / total | {median(full_sizes):g} | {median(small_sizes):g} | {sum(full_coverage)}/{len(_CASES)} | {sum(small_coverage)}/{len(_CASES)}"
    )
    assert full_coverage == small_coverage == [True] * len(_CASES)
    assert max(small_sizes) <= 3000
    assert median(small_sizes) < median(full_sizes)

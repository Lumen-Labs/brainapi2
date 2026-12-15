"""Offline brainapi_undated arm against the real ASGI API and a disposable worker.

Use ONLY with disposable loopback PostgreSQL/pgvector and Redis. No API keys,
network model calls, graph enrichment, production settings, or claims.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import runpy
import sys
import time
from datetime import timedelta
from pathlib import Path
from uuid import uuid4

from evals.adapters.brainapi import BrainAPIAdapter
from evals.client import BrainAPIClient, TimedResult
from evals.config import Settings
from evals.datasets.loader import load_corpus, load_questions
from evals.metrics import score_prediction


class LocalEmbeddings:
    def embed_text(self, text):
        vector = [0.0] * 64
        for word in re.findall(r"\w+", text.lower()):
            vector[hashlib.sha256(word.encode()).digest()[0] % 64] += 1
        norm = math.sqrt(sum(x * x for x in vector)) or 1.0
        return [x / norm for x in vector]

    def embed_texts(self, texts):
        return [self.embed_text(text) for text in texts]


class LocalClient(BrainAPIClient):
    def __init__(self, http, headers, recover):
        self.http = http
        self.headers = headers
        self.recover = recover

    def _request(self, method, path, *, json=None, params=None, allow_http_error=False):
        for _ in range(20):
            start = time.perf_counter()
            response = self.http.request(
                method, path, json=json, params=params, headers=self.headers
            )
            if response.status_code != 503:
                if not allow_http_error:
                    response.raise_for_status()
                return TimedResult(
                    response.json() if response.content else None,
                    (time.perf_counter() - start) * 1000,
                    response.status_code,
                )
            self.recover()
            time.sleep(0.1)
        raise RuntimeError(f"Local API remained unavailable: {path}")

    def wait_for_task(self, task_id, brain_id, **_):
        for _ in range(240):
            self.recover()  # drive the production reconciler without waiting for its scheduler
            result = self.get_task(task_id, brain_id)
            if result.data.get("status") in {"completed", "failed", "partial_failed"}:
                return result
            time.sleep(0.25)
        raise TimeoutError(f"Local task did not finish: {task_id}")


def main():
    if (
        len(sys.argv) not in {2, 3}
        or sys.argv[1] not in {"0", "1"}
        or (len(sys.argv) == 3 and sys.argv[2] != "--legacy-precedence")
    ):
        raise SystemExit(
            "usage: python -m evals.local_effective_dates_smoke 0|1 [--legacy-precedence]"
        )
    legacy_precedence = len(sys.argv) == 3
    if any(
        os.getenv(service) not in {"localhost", "127.0.0.1"}
        for service in ("POSTGRES_HOST", "REDIS_HOST")
    ):
        raise SystemExit("provide disposable PostgreSQL and Redis on loopback only")
    for secret in (
        "AWS_ACCESS_KEY_ID",
        "AWS_SESSION_TOKEN",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "EVAL_LLM_API_KEY",
    ):
        if os.getenv(secret):
            raise SystemExit(f"Do not run with a configured {secret}")
    runpy.run_path("tests/conftest.py")
    lock_dir = Path(os.environ["INGEST_PUBLICATION_LOCK_DIR"])
    lock_dir.mkdir(parents=True, exist_ok=True)
    enabled = sys.argv[1]
    os.environ.update(
        DATA_DB="postgresql",
        VECTOR_DB="postgresql",
        GRAPH_DB="networkx",
        BRAINPAT_TOKEN="qa-disposable-system",
        DEFAULT_BRAIN_FALLBACK="false",
        BRAIN_CREATION_ALLOWED="false",
        CELERY_BACKEND="redis",
        STAGED_INGESTION_ENABLED="1",
        STAGED_ENRICHMENT_ENABLED="1",
        INGEST_EFFECTIVE_DATES_ENABLED=enabled,
        EVAL_EMBEDDING_PROVIDER="hash",
        EVAL_RERANKER="lexical",
        **{
            f"EMBEDDING_{store}_DIMENSION": "64"
            for store in ("NODES", "TRIPLETS", "OBSERVATIONS", "DATA", "RELATIONSHIPS")
        },
    )
    from celery.contrib.testing.worker import start_worker
    from fastapi.testclient import TestClient

    from src.core.instances import (
        data_adapter,
        embeddings_adapter,
        graph_adapter,
        vector_store_adapter,
    )
    from src.core.saving.ingest_runtime import recover_brain
    from src.services.api.app import app
    from src.workers.app import ingestion_app
    from src.workers.queues import CORE_WORKER_QUEUE_NAMES

    embeddings_adapter.add_client(LocalEmbeddings())
    docs = [doc for doc in load_corpus("versioned_rules") if doc.get("ci_smoke")]
    queries = load_questions("versioned_rules", split="smoke")

    with (
        start_worker(
            ingestion_app,
            pool="solo",
            concurrency=1,
            perform_ping_check=False,
            queues=CORE_WORKER_QUEUE_NAMES,
            loglevel="WARNING",
        ),
        TestClient(app) as http,
    ):

        def new_brain():
            brain = f"qae{uuid4().hex[:8]}"
            create = http.post(
                "/system/brains",
                headers={"BrainPAT": os.environ["BRAINPAT_TOKEN"]},
                json={"brain_id": brain},
            )
            create.raise_for_status()
            headers = {"BrainPAT": create.json()["pat"], "X-Brain-ID": brain}

            def recover():
                recover_brain(
                    brain,
                    data_adapter.data,
                    vector_store_adapter.vector_store,
                    graph_adapter.graph,
                )

            return brain, LocalClient(http, headers, recover)

        brain, local = new_brain()
        arm = BrainAPIAdapter(
            Settings.load(),
            brain_id=brain,
            client=local,
            skip_enrichment=True,
            undated=True,
            answerer="extractive",
        )
        stats = arm.ingest(docs)
        scores = []
        for question in queries:
            result = arm.query(question)
            scores.append(
                {
                    "id": question["id"],
                    "correct": score_prediction(result.answer, question)["correct"],
                    "passages": len(result.passages),
                    "degraded": result.raw.get("degraded"),
                }
            )
        print(
            "OFFLINE_ARM",
            json.dumps(
                {
                    "flag": enabled,
                    "arm": arm.name,
                    "corpus_docs": len(docs),
                    "correct": sum(bool(row["correct"]) for row in scores),
                    "queries": scores,
                    "ingest": stats,
                },
                default=str,
            ),
        )

        # Second, synthetic path for the real as_of endpoint: exact, month,
        # anchored relative and fallback. Query a unique name per source.
        cases = [
            (
                "Heliotrope",
                "Heliotrope fee applies from 2024-06-02.",
                {},
                "2024-06-01",
                "2024-06-02",
            ),
            (
                "Pepperwood",
                "Pepperwood fee applies from March 2024.",
                {},
                "2024-03-31",
                "2024-04-01",
            ),
            (
                "Chive",
                "Chive fee applies from yesterday.",
                {"document_date": "2024-03-01"},
                "2024-02-28",
                "2024-02-29",
            ),
            (
                "Blackthorn",
                "Blackthorn policy lists 731 tickets.",
                {},
                "2024-06-02",
                "2099-01-01",
            ),
            (
                "Rue",
                "Rue fee applies from 2024-06-02.",
                {"valid_at": "2023-01-01"},
                "2022-12-31",
                "2023-01-01",
            ),
        ]
        for name, line, meta, before, after in cases:
            brain, local = new_brain()
            accepted = local.ingest_text(
                line,
                brain,
                skip_enrichment=True,
                meta_keys=meta,
                source_timestamp="2024-01-01" if name == "Rue" else None,
            )
            assert accepted.status_code == 202
            assert (
                local.wait_for_task(accepted.data["task_id"], brain).data["status"]
                == "completed"
            )
            outcomes = []
            for as_of in (before, after):
                response = local.retrieve_context(
                    name, brain, extra_body={"as_of": as_of}
                )
                outcomes.append(line in (response.data.get("source_passages") or []))
            assert outcomes == ([False, True] if enabled == "1" else [False, False]), (
                name,
                outcomes,
            )
            print("OFFLINE_SYNTHETIC", enabled, name, outcomes)

        # Identical dated mismatch on old main, candidate and flag-off API.
        for term, text, stated in (
            (
                "Kumquat",
                "Effective on May 1, 2027, Kumquat reports amber status.",
                "2027-05-01",
            ),
            ("Rhubarb", "Rhubarb takes effect on 5 may 2027.", "2027-05-05"),
        ):
            brain, local = new_brain()
            publication = "2027-01-01"
            accepted = local.ingest_text(
                text, brain, source_timestamp=publication, skip_enrichment=True
            )
            assert (
                local.wait_for_task(accepted.data["task_id"], brain).data["status"]
                == "completed"
            )
            test_dates = ("2026-12-31", publication, "2027-04-30", stated)
            observed = [
                text
                in (
                    local.retrieve_context(
                        term, brain, extra_body={"as_of": date}
                    ).data.get("source_passages")
                    or []
                )
                for date in test_dates
            ]
            chunks, count = data_adapter.get_text_chunks(
                brain_id=brain, query_text=term
            )
            assert count == len(chunks) == 1
            metadata = chunks[0].metadata
            if enabled == "1" and not legacy_precedence:
                assert observed == [False, False, False, True]
                assert metadata["source_timestamp"] == publication + "T00:00:00Z"
                assert metadata["valid_at_source"] == "extracted"
                assert metadata["valid_at"] == stated
            else:
                assert observed == [False, True, True, True]
                assert metadata.get("valid_at_source") == (
                    "source_timestamp" if enabled == "1" else None
                )
            print(
                "OFFLINE_DATED_MISMATCH",
                enabled,
                legacy_precedence,
                term,
                test_dates,
                observed,
                metadata.get("valid_from"),
                metadata.get("valid_at_source"),
            )

        # Publication order determines the revision; the effective dates
        # still set the exact no-overlap boundary for passages and facts.
        if enabled == "1" and not legacy_precedence:
            from unittest.mock import patch

            from src.constants.agents import (
                ArchitectAgentEntity,
                ArchitectAgentRelationship,
            )
            from src.constants.kg import IdentificationParams
            from src.core.saving.auto_kg import EnrichmentOrchestrationResult
            from src.core.saving.identity import stable_node_id, stamp_provenance
            from src.core.saving.validity import is_valid_at, parse_instant
            from src.workers.tasks import ingestion

            brain, local = new_brain()
            revisions = (
                (
                    "Purslane policy sets Tier 1, effective on 1 April 2027.",
                    "2027-04-20",
                ),
                (
                    "Purslane policy sets Tier 2, effective on May 1, 2027.",
                    "2027-04-21",
                ),
            )
            arrivals = (
                *revisions,
                (
                    "Purslane policy sets Tier 3, effective on 2 March 2027.",
                    "2027-04-19",
                ),
                revisions[1],
            )

            def enrich_fixture(
                text, *, brain_id, source_chunk_id, source_timestamp, source_key, **_
            ):
                # Stub only model extraction, not the HTTP worker, stamping,
                # persistence, publication, supersession, or retrieval path.
                tier = re.search(r"Tier [123]", text)[0]
                actor = ArchitectAgentEntity(
                    uuid=stable_node_id("Purslane", "POLICY"),
                    name="Purslane",
                    type="POLICY",
                )
                target = ArchitectAgentEntity(
                    uuid=stable_node_id(tier, "TIER"), name=tier, type="TIER"
                )
                edge = ArchitectAgentRelationship(
                    tail=actor,
                    tip=target,
                    name="HAS_STATUS",
                    flow_key="purslane",
                    description=text,
                    properties=stamp_provenance(
                        {},
                        source_chunk_id=source_chunk_id,
                        source_timestamp=source_timestamp,
                        source_key=source_key,
                    ),
                )
                return EnrichmentOrchestrationResult(
                    session_id=None,
                    ingestion_session_id="offline-policy-test",
                    brain_id=brain_id,
                    enrichment_relationships=[edge.model_dump(mode="json")],
                )

            with (
                patch.object(ingestion.observations_agent, "observe", return_value=[]),
                patch.object(
                    ingestion, "enrich_kg_from_input", side_effect=enrich_fixture
                ),
            ):
                for index, (line, published) in enumerate(arrivals):
                    accepted = local.ingest_text(
                        line,
                        brain,
                        source_timestamp=published,
                        skip_enrichment=False,
                        meta_keys={"source_id": "purslane-memo"},
                    )
                    task = local.wait_for_task(accepted.data["task_id"], brain).data
                    assert task["status"] == "completed"
                    assert task.get("revision_status") == (
                        "skipped_stale" if index == 2 else None
                    ), task

            subject = graph_adapter.get_by_identification_params(
                IdentificationParams(name="Purslane", entity_types=["POLICY"]),
                brain_id=brain,
            )
            edges = {}
            for tier in ("Tier 1", "Tier 2"):
                target = graph_adapter.get_by_identification_params(
                    IdentificationParams(name=tier, entity_types=["TIER"]),
                    brain_id=brain,
                )
                rows = graph_adapter.list_relationships(
                    subject.uuid, target.uuid, brain_id=brain
                )
                assert len(rows) == 1, (tier, rows)
                edges[tier] = rows[0][1].properties
            assert not graph_adapter.get_by_identification_params(
                IdentificationParams(name="Tier 3", entity_types=["TIER"]),
                brain_id=brain,
            )
            for index, date in enumerate(("2027-04-30", "2027-05-01")):
                out = local.retrieve_context(
                    "Purslane", brain, extra_body={"as_of": date}
                ).data
                passages = out.get("source_passages") or []
                assert (
                    revisions[index][0] in passages
                    and revisions[1 - index][0] not in passages
                ), (date, passages)
                assert arrivals[2][0] not in passages, (date, passages)
                graph_tiers = [
                    tier
                    for tier, props in edges.items()
                    if is_valid_at(props, parse_instant(date))
                ]
                assert graph_tiers == [f"Tier {index + 1}"], (date, graph_tiers, edges)
                print("OFFLINE_DATED_REVISION", date, passages, graph_tiers)
            chunks, count = data_adapter.get_text_chunks(
                brain_id=brain, query_text="Purslane"
            )
            assert (
                count == len(chunks) == 2
            )  # neither late historical source nor replay duplicated a row
            old = next(chunk for chunk in chunks if chunk.text == revisions[0][0])
            assert (
                old.metadata["valid_to"]
                == edges["Tier 1"]["valid_to"]
                == "2027-05-01T00:00:00Z"
            )

            for correction, boundary, origin in (
                (
                    "Purslane policy sets Tier 2, effective on 1 March 2027.",
                    "2027-03-01", "extracted",
                ),
                ("Corrected Purslane policy sets Tier 2.", "2027-02-01", "source_timestamp"),
            ):
                old_text = "Purslane policy sets Tier 1, effective on May 1, 2027."
                brain, local = new_brain()
                with (
                    patch.object(ingestion.observations_agent, "observe", return_value=[]),
                    patch.object(ingestion, "enrich_kg_from_input", side_effect=enrich_fixture),
                ):
                    for line, published in (
                        (old_text, "2027-01-01"), (correction, "2027-02-01"),
                    ):
                        accepted = local.ingest_text(
                            line, brain, source_timestamp=published,
                            meta_keys={"source_id": "purslane-correction"},
                        )
                        task = local.wait_for_task(accepted.data["task_id"], brain).data
                        assert task["status"] == "completed" and not task.get("revision_status")
                chunks, count = data_adapter.get_text_chunks(
                    brain_id=brain, query_text="Purslane"
                )
                assert count == len(chunks) == 2, (origin, chunks)
                old = next(chunk for chunk in chunks if chunk.text == old_text)
                new = next(chunk for chunk in chunks if chunk.text == correction)
                boundary_stamp = boundary + "T00:00:00Z"
                assert old.metadata["valid_from"] == "2027-05-01T00:00:00Z"
                assert old.metadata["valid_to"] == boundary_stamp
                assert new.metadata["valid_from"] == boundary_stamp
                assert new.metadata["valid_at_source"] == origin
                assert not new.metadata.get("valid_to")

                subject = graph_adapter.get_by_identification_params(
                    IdentificationParams(name="Purslane", entity_types=["POLICY"]),
                    brain_id=brain,
                )
                intervals = []
                for tier in ("Tier 1", "Tier 2"):
                    target = graph_adapter.get_by_identification_params(
                        IdentificationParams(name=tier, entity_types=["TIER"]), brain_id=brain,
                    )
                    rows = graph_adapter.list_relationships(subject.uuid, target.uuid, brain_id=brain)
                    assert len(rows) == 1, (tier, rows)
                    intervals.append(rows[0][1].properties)
                before = (parse_instant(boundary) - timedelta(days=1)).date().isoformat()
                for date, expected in ((before, False), (boundary, True), ("2027-05-01", True)):
                    passages = (
                        local.retrieve_context("Purslane", brain, extra_body={"as_of": date})
                        .data.get("source_passages") or []
                    )
                    assert old_text not in passages and (correction in passages) == expected
                    assert [
                        is_valid_at(properties, parse_instant(date)) for properties in intervals
                    ] == [False, expected]
                assert intervals[0]["valid_to"] == intervals[1]["valid_from"] == boundary_stamp
                print("OFFLINE_CORRECTION", origin, boundary_stamp, "passage and graph verified")

            accepted = local._request(
                "POST", "/ingest/batch", json={
                    "skip_enrichment": True,
                    "documents": [{
                        "source_id": "purslane-correction",
                        "text": "Purslane policy sets Tier 3, effective on June 1, 2027.",
                        "source_timestamp": "2027-01-15",
                    }, {
                        "source_id": "distinct-memo",
                        "text": "Saffron policy sets Tier 4.",
                    }],
                },
            )
            state = local.wait_for_task(accepted.data["task_id"], brain).data
            assert state["status"] == "completed"
            assert state["items"] == [
                {"index": 0, "status": "skipped_stale"},
                {"index": 1, "status": "published"},
            ], state
            print("OFFLINE_CORRECTION_BATCH", state["items"])

            brain, local = new_brain()
            mixed_revisions = (
                ("Mulberry applies from May 1, 2027: dated policy.", "2026-04-04", None),
                ("Corrected Mulberry policy: undated revision.", None, None),
                ("Delayed Mulberry policy: stale revision.", "2026-04-03", "skipped_stale"),
            )
            for line, published, expected in mixed_revisions:
                accepted = local.ingest_text(
                    line, brain, source_timestamp=published, skip_enrichment=True,
                    meta_keys={"source_id": "mulberry-mixed-dates"},
                )
                task = local.wait_for_task(accepted.data["task_id"], brain).data
                assert task["status"] == "completed" and task.get("revision_status") == expected
            chunks, count = data_adapter.get_text_chunks(
                brain_id=brain, query_text="Mulberry",
            )
            assert count == len(chunks) == 2
            live = [chunk.text for chunk in chunks if not chunk.metadata.get("valid_to")]
            assert live == [mixed_revisions[1][0]], live
            print("OFFLINE_CORRECTION_MIXED", live, mixed_revisions[-1][2])

            def submit_revision(text, source, timestamp, *, override=False, explicit=None):
                return local._request("POST", "/ingest/", json={
                    "data": {"data_type": "text", "text_data": text},
                    "meta_keys": {
                        "source_id": source, **({"valid_at": explicit} if explicit else {}),
                    },
                    "source_timestamp": timestamp, "revision_override": override,
                    "skip_enrichment": True,
                }).data["task_id"]

            tied = submit_revision("Reviewed Mulberry override.", "mulberry-mixed-dates", "2026-04-04")
            state = local.wait_for_task(tied, brain).data
            assert state["revision_status"] == "skipped_ambiguous"
            assert "revision_override=true" in state["revision_hint"]
            overridden = submit_revision(
                "Reviewed Mulberry override.", "mulberry-mixed-dates", "2026-04-04",
                override=True,
            )
            state = local.wait_for_task(overridden, brain).data
            assert state["status"] == "completed" and not state.get("revision_status")
            chunks, _ = data_adapter.get_text_chunks(brain_id=brain, query_text="Mulberry")
            live = [chunk for chunk in chunks if not chunk.metadata.get("valid_to")]
            assert len(live) == 1 and live[0].metadata["revision_override_applied"] is True

            for coarse in ("March 2027", "2027"):
                brain, local = new_brain()
                prev = submit_revision("Existing Quince policy.", "quince", "2026-01-01")
                assert local.wait_for_task(prev, brain).data["status"] == "completed"
                text = f"The Quince policy is effective in {coarse}."
                coarse_id = submit_revision(text, "quince", None)
                state = local.wait_for_task(coarse_id, brain).data
                assert state["revision_status"] == "skipped_ambiguous"
                assert "meta_keys.valid_at" in state["revision_hint"]
                chunks, count = data_adapter.get_text_chunks(brain_id=brain, query_text="Quince")
                assert count == len(chunks) == 1 and not chunks[0].metadata.get("valid_to")
                exact = submit_revision(text, "quince", None, explicit="2027-03-15")
                state = local.wait_for_task(exact, brain).data
                assert state["status"] == "completed" and not state.get("revision_status")
                chunks, count = data_adapter.get_text_chunks(brain_id=brain, query_text="Quince")
                before = next(chunk for chunk in chunks if chunk.text.startswith("Existing"))
                assert count == 2 and before.metadata["valid_to"] == "2027-03-15T00:00:00Z"
            print("OFFLINE_REVISION_OVERRIDE_COARSE", "verified")

            # Both HTTP tasks stage against an empty source while publication
            # is withheld. Release them in order using the real publication gate.
            from src.core.saving import (
                ingest_access_gate,
                ingest_cancellation,
                ingest_publication,
            )

            brain, local = new_brain()
            first = submit_revision("First Tamarind policy.", "tamarind", "2027-01-01")
            second = submit_revision("Second Tamarind policy.", "tamarind", "2027-02-01")
            runs = ingest_cancellation._runs(brain)
            for _ in range(160):
                staged = [runs.find_one({"_id": task}) for task in (first, second)]
                if all(run and run["status"] == "publishing" for run in staged):
                    break
                time.sleep(0.1)
            else:
                raise RuntimeError("Both test revisions did not stage")
            _, count = data_adapter.get_text_chunks(brain_id=brain, query_text="Tamarind")
            assert count == 0
            def publish(task):
                return ingest_publication.publish_staged_run(
                    brain, task, ingest_access_gate.publication_gate, data_adapter.data,
                    vector_store_adapter.vector_store, graph_adapter.graph,
                )

            with patch.object(
                ingest_publication, "replay_vector_operation",
                side_effect=RuntimeError("test interruption after the first passage write"),
            ):
                try:
                    publish(first)
                except RuntimeError as exc:
                    assert str(exc) == "test interruption after the first passage write"
                else:
                    raise AssertionError("Expected replay interruption")
            _, count = data_adapter.get_text_chunks(brain_id=brain, query_text="Tamarind")
            assert count == 1
            publish(first)  # Its own persisted passage must not cause a second basis check.
            publish(second)
            state = local.get_task(second, brain).data
            assert state["status"] == "completed"
            assert state["revision_status"] == "skipped_ambiguous" and state["revision_hint"]
            chunks, count = data_adapter.get_text_chunks(brain_id=brain, query_text="Tamarind")
            assert count == len(chunks) == 1 and chunks[0].text == "First Tamarind policy."
            retry = submit_revision("Second Tamarind policy.", "tamarind", "2027-02-01")
            state = local.wait_for_task(retry, brain).data
            assert state["status"] == "completed" and not state.get("revision_status")
            chunks, count = data_adapter.get_text_chunks(brain_id=brain, query_text="Tamarind")
            assert count == len(chunks) == 2
            assert [chunk.text for chunk in chunks if not chunk.metadata.get("valid_to")] == [
                "Second Tamarind policy."
            ]
            print("OFFLINE_REVISION_STAGE_RACE", "stale basis skipped before writes; restage succeeded")

        brain, local = new_brain()
        triple = lambda actor, org: {
            "subject": {"name": actor, "type": "PERSON"},
            "subj_event": {"name": "JOINED"},
            "object": {"name": org, "type": "ORGANIZATION"},
        }
        accepted = local._request(
            "POST",
            "/ingest/structured",
            json={
                "mode": "deterministic",
                "text": "Ava joined Lumen on 2022-01-01; Bo joined Mercury on 2025-01-01.",
                "data": [triple("Ava", "Lumen"), triple("Bo", "Mercury")],
            },
        )
        assert (
            local.wait_for_task(accepted.data["task_id"], brain).data["status"]
            == "completed"
        )
        from src.constants.kg import IdentificationParams
        from src.core.saving.validity import is_valid_at, parse_instant

        for actor, org, date, is_early in (
            ("Ava", "Lumen", "2022-01-01", True),
            ("Bo", "Mercury", "2025-01-01", False),
        ):
            left, right = [
                graph_adapter.get_by_identification_params(
                    IdentificationParams(name=name, entity_types=[label]),
                    brain_id=brain,
                )
                for name, label in ((actor, "PERSON"), (org, "ORGANIZATION"))
            ]
            rows = graph_adapter.list_relationships(
                left.uuid, right.uuid, brain_id=brain
            )
            assert len(rows) == 1, (actor, org, rows)
            props = rows[0][1].properties
            if enabled == "1":
                assert props["valid_at_source"] == "extracted"
                assert props["valid_at"] == date
                assert props["valid_at_precision"] == "day"
            observed = is_valid_at(props, parse_instant("2023-01-01"))
            assert observed == (enabled == "1" and is_early), (actor, props)
            print("OFFLINE_FACT", enabled, actor, observed)


if __name__ == "__main__":
    main()

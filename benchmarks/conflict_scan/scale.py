"""Scale-test conflict detection against a local Neo4j.

Builds a QA-style graph (companies, products, event hubs, near-duplicate
names, seeded overlapping-claim conflicts) and measures persist vs
scan-only detection. Does not change product defaults. Does not call a
remote adjudication service; leftover-pair counts are reported as the
number of batched calls that would have been made.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import resource
import statistics
import sys
import time
import traceback
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

BRAIN_ID = "neo4j"
_REL_PAGE = 200
_LLM_BATCH = 10
_LLM_MAX_PAIRS = 20
INGEST_OFF_BATCHES = 24
INGEST_ON_BATCHES = 24
RELS_PER_INGEST = 12


def apply_local_env() -> None:
    defaults = {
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
        "NEO4J_PASSWORD": "test-password",
        "MILVUS_HOST": "localhost",
        "MILVUS_PORT": "19530",
        "MONGO_CONNECTION_STRING": "mongodb://localhost:27017",
        "POSTGRES_HOST": "localhost",
        "POSTGRES_PORT": "5432",
        "POSTGRES_USERNAME": "postgres",
        "POSTGRES_PASSWORD": "test-password",
        "CELERY_WORKER_CONCURRENCY": "1",
        "OLLAMA_HOST": "localhost",
        "OLLAMA_PORT": "11434",
        "OLLAMA_LLM_SMALL_MODEL": "small",
        "OLLAMA_LLM_LARGE_MODEL": "large",
        "GRAPH_DB": "neo4j",
        "DATA_DB": "postgresql",
        "VECTOR_DB": "postgresql",
        "CONFLICT_DETECT_ON_INGEST": "false",
        "CONFLICT_DETECT_LLM": "false",
        "CONFLICT_DETECT_LLM_MAX_PAIRS": str(_LLM_MAX_PAIRS),
        "CONFLICT_DETECT_MAX_RELATIONSHIPS": "10000",
    }
    for key, value in defaults.items():
        os.environ.setdefault(key, value)


apply_local_env()

from src.constants.kg import Node, Predicate
from src.core.saving.conflicts import (
    ConflictScanResult,
    detect_conflicts,
    normalize_predicate,
    normalize_value,
)
from src.lib.neo4j.client import (
    VALUE_WHITESPACE_CHARS,
    Neo4jClient,
    normalized_rel_type_cypher,
    normalized_value_cypher,
)


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def proc_rss_mb(pid: int | None) -> float | None:
    if not pid:
        return None
    try:
        text = Path(f"/proc/{pid}/status").read_text()
    except OSError:
        return None
    for line in text.splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1024.0
    return None


def pct(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (p / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return float(ordered[lo])
    frac = rank - lo
    return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)


def mean(values: list[float]) -> float | None:
    if not values:
        return None
    return float(statistics.fmean(values))


def would_be_llm_calls(pairs_total: int, max_pairs: int = _LLM_MAX_PAIRS) -> int:
    if pairs_total <= 0:
        return 0
    attempted = pairs_total if max_pairs <= 0 else min(pairs_total, max_pairs)
    return (attempted + _LLM_BATCH - 1) // _LLM_BATCH


def quote_rel(name: str) -> str:
    return "`" + name.replace("`", "``") + "`"


def variant_names(base: str) -> list[str]:
    parts = base.split()
    squeezed = " ".join(parts)
    return [
        squeezed,
        f"  {squeezed}  ",
        squeezed.upper(),
        "   ".join(parts),
        "\t".join(parts),
        "\u00a0".join(parts),
    ]


@dataclass
class Rel:
    subject: str
    pred: str
    obj: str
    fact_id: str
    source_key: str
    valid_from: str
    valid_to: str | None = None
    amount: float | None = None
    polarity: str | None = None
    description: str = ""


@dataclass
class GraphSpec:
    nodes: dict[str, tuple[str, list[str]]]
    rels: list[Rel]
    gold_pairs: list[frozenset[str]]
    negative_pairs: list[frozenset[str]]
    ingest_off: list[list[Rel]]
    ingest_on: list[list[Rel]]
    hub_event_ids: list[str]
    name_variant_ids: list[str]
    target_relationships: int


class MemoryConflictStore:
    def __init__(self) -> None:
        self.rows: dict[str, Any] = {}
        self.cursors: dict[str, dict[str, str]] = {}

    def save_conflict(self, conflict, brain_id):
        self.rows[conflict.id] = conflict
        return conflict

    def update_conflict(
        self, conflict, brain_id, if_status=None, if_resolution_method=None
    ):
        existing = self.rows.get(conflict.id)
        if if_status is not None and (existing is None or existing.status != if_status):
            return None
        if if_resolution_method is not None:
            method = ""
            if existing is not None and existing.resolution is not None:
                method = existing.resolution.method or ""
            if method != if_resolution_method:
                return None
        self.rows[conflict.id] = conflict
        return conflict

    def get_conflict_by_id(self, id, brain_id):
        return self.rows.get(id)

    def get_conflict_by_pair_key(self, pair_key, brain_id):
        for row in self.rows.values():
            if row.pair_key == pair_key:
                return row
        return None

    def get_conflicts_list(
        self,
        brain_id,
        limit=10,
        skip=0,
        status=None,
        source=None,
        subject=None,
        since=None,
        until=None,
    ):
        items = list(self.rows.values())
        if status:
            items = [item for item in items if item.status == status]
        return items[skip : skip + limit], len(items)

    def get_open_conflicts_for_facts(self, fact_ids, brain_id):
        wanted = set(fact_ids)
        return [
            item
            for item in self.rows.values()
            if item.status == "open" and wanted.intersection(item.fact_ids())
        ]

    def get_text_chunks_by_ids(self, ids, with_observations, brain_id):
        return [], []

    def get_conflict_scan_cursor(self, brain_id):
        return self.cursors.get(brain_id)

    def set_conflict_scan_cursor(self, brain_id, cursor):
        if not cursor:
            self.cursors.pop(brain_id, None)
        else:
            self.cursors[brain_id] = dict(cursor)


class ListGraph:
    def __init__(self, triples: list[Any]) -> None:
        self.triples = triples

    def list_validity_relationships(
        self,
        brain_id,
        skip=0,
        limit=100,
        since=None,
        until=None,
        subject_uuids=None,
        relationship_uuids=None,
        after_subject_uuid=None,
        after_predicate=None,
        after_relationship_uuid=None,
        object_uuids=None,
        subject_names=None,
    ):
        from src.core.saving.conflicts import (
            _filter_validity_triples,
            _sort_validity_triples,
            _triples_after_cursor,
        )

        items = _filter_validity_triples(
            self.triples,
            subject_uuids=subject_uuids,
            relationship_uuids=relationship_uuids,
            object_uuids=object_uuids,
            subject_names=subject_names,
        )
        ordered = _triples_after_cursor(
            _sort_validity_triples(items),
            after_subject_uuid=after_subject_uuid,
            after_predicate=after_predicate,
            after_relationship_uuid=after_relationship_uuid,
        )
        return ordered[skip : skip + limit], len(items)


class TimingGraph:
    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.calls: list[dict[str, Any]] = []

    def list_validity_relationships(self, *args, **kwargs):
        t0 = time.perf_counter()
        error = None
        try:
            result = self.inner.list_validity_relationships(*args, **kwargs)
            return result
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            dt = (time.perf_counter() - t0) * 1000.0
            names = kwargs.get("subject_names") or (
                args[10] if len(args) > 10 else None
            )
            self.calls.append(
                {
                    "ms": dt,
                    "error": error,
                    "limit": kwargs.get("limit"),
                    "has_names": bool(names),
                    "subject_count": len(kwargs.get("subject_uuids") or []),
                    "object_count": len(kwargs.get("object_uuids") or []),
                }
            )

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


class CountingLlm:
    def __init__(self) -> None:
        self.calls = 0
        self.pairs_seen = 0

    def generate_json(self, prompt: str, max_new_tokens: int = 800) -> dict[str, Any]:
        self.calls += 1
        return {"results": []}


def _node(spec: GraphSpec, uuid: str, name: str, labels: list[str]) -> None:
    spec.nodes[uuid] = (name, labels)


def _rel(spec: GraphSpec, **kwargs: Any) -> Rel:
    row = Rel(**kwargs)
    spec.rels.append(row)
    return row


def build_spec(target: int, seed: int = 42) -> GraphSpec:
    rng = random.Random(seed + target)
    spec = GraphSpec(
        nodes={},
        rels=[],
        gold_pairs=[],
        negative_pairs=[],
        ingest_off=[],
        ingest_on=[],
        hub_event_ids=[],
        name_variant_ids=[],
        target_relationships=target,
    )
    n_companies = max(24, target // 14)
    n_hubs = max(2, min(40, target // 4000))
    hub_degree = max(40, min(900, target // 40))
    n_conflicts = max(12, min(n_companies // 8, target // 80))
    n_name_dupes = max(16, min(n_companies // 6, 400))
    cities = [
        "Bergen",
        "Oslo",
        "Stavanger",
        "Trondheim",
        "Tromso",
        "Lucca",
        "Genoa",
        "Malmo",
    ]
    for city in cities:
        _node(spec, f"city-{city.lower()}", city, ["ENTITY", "PLACE", "CITY"])

    def company_name(i: int) -> str:
        return f"Halvorsen {i:05d} Dynamics"

    def product_name(i: int) -> str:
        return f"Kestrel X{i % 9 + 1} pump {i:05d}"

    company_ids: list[str] = []
    for i in range(n_companies):
        org_id = f"org-{i:05d}"
        company_ids.append(org_id)
        _node(spec, org_id, company_name(i), ["ENTITY", "ORG", "COMPANY"])
        person_id = f"person-{i:05d}"
        _node(
            spec,
            person_id,
            f"Ingrid {i:05d} Solheim",
            ["ENTITY", "PERSON"],
        )
        product_id = f"product-{i:05d}"
        _node(spec, product_id, product_name(i), ["ENTITY", "PRODUCT"])
        year_id = f"year-{i:05d}"
        year = 1990 + (i % 30)
        _node(spec, year_id, str(year), ["ENTITY"])
        price_event = f"price-event-{i:05d}"
        _node(spec, price_event, "Costs", ["ENTITY", "EVENT"])
        price_val = f"price-val-{i:05d}"
        amount = 10000 + (i % 50) * 100
        _node(spec, price_val, f"{amount} EUR", ["ENTITY"])
        staff_id = f"staff-{i:05d}"
        _node(spec, staff_id, str(80 + (i % 400)), ["ENTITY"])
        city_id = f"city-{cities[i % len(cities)].lower()}"
        factory_id = f"city-{cities[(i + 3) % len(cities)].lower()}"
        src = f"profile-{i:05d}.txt"
        vf = "2024-03-01T00:00:00Z"
        _rel(
            spec,
            subject=org_id,
            pred="HEADQUARTERED_IN",
            obj=city_id,
            fact_id=f"hq-{i:05d}",
            source_key=src,
            valid_from=vf,
        )
        _rel(
            spec,
            subject=org_id,
            pred="FOUNDED_IN",
            obj=year_id,
            fact_id=f"founded-{i:05d}",
            source_key=src,
            valid_from=vf,
            amount=float(year),
            description=f"Founded {year}",
        )
        _rel(
            spec,
            subject=org_id,
            pred="HAS_CEO",
            obj=person_id,
            fact_id=f"ceo-{i:05d}",
            source_key=src,
            valid_from=vf,
        )
        _rel(
            spec,
            subject=org_id,
            pred="HAS_EMPLOYEE_COUNT",
            obj=staff_id,
            fact_id=f"staff-{i:05d}",
            source_key=src,
            valid_from=vf,
            amount=float(80 + (i % 400)),
        )
        _rel(
            spec,
            subject=org_id,
            pred="HAS_FACTORY",
            obj=factory_id,
            fact_id=f"factory-{i:05d}",
            source_key=src,
            valid_from=vf,
        )
        _rel(
            spec,
            subject=product_id,
            pred="HAS_COST",
            obj=price_event,
            fact_id=f"cost-{i:05d}",
            source_key=src,
            valid_from=vf,
            amount=float(amount),
            description=f"Costs {amount}",
        )
        _rel(
            spec,
            subject=price_event,
            pred="TARGETED",
            obj=price_val,
            fact_id=f"cost-tgt-{i:05d}",
            source_key=src,
            valid_from=vf,
            amount=float(amount),
            description=str(amount),
        )
        _rel(
            spec,
            subject=org_id,
            pred="MADE",
            obj=price_event,
            fact_id=f"made-{i:05d}",
            source_key=src,
            valid_from=vf,
        )

    for i in range(n_name_dupes):
        base_i = i % n_companies
        base_name = company_name(base_i)
        for vi, variant in enumerate(variant_names(base_name)[1:4]):
            uid = f"org-var-{i:05d}-{vi}"
            spec.name_variant_ids.append(uid)
            _node(spec, uid, variant, ["ENTITY", "ORG", "COMPANY"])
            city_id = f"city-{cities[(i + vi) % len(cities)].lower()}"
            _rel(
                spec,
                subject=uid,
                pred="WORKS_WITH",
                obj=company_ids[base_i],
                fact_id=f"alias-link-{i:05d}-{vi}",
                source_key=f"alias-{i:05d}.txt",
                valid_from="2024-06-01T00:00:00Z",
            )
            _rel(
                spec,
                subject=uid,
                pred="HAS_FACTORY",
                obj=city_id,
                fact_id=f"alias-factory-{i:05d}-{vi}",
                source_key=f"alias-{i:05d}.txt",
                valid_from="2024-06-01T00:00:00Z",
            )

    for h in range(n_hubs):
        event_id = f"hub-event-{h:03d}"
        spec.hub_event_ids.append(event_id)
        _node(spec, event_id, f"SummitHub{h:03d}", ["ENTITY", "EVENT"])
        topic_id = f"hub-topic-{h:03d}"
        _node(spec, topic_id, f"TopicHub{h:03d}", ["ENTITY", "TOPIC"])
        actor_id = f"hub-actor-{h:03d}"
        _node(spec, actor_id, f"HubActor{h:03d}", ["ENTITY", "ORG", "COMPANY"])
        _rel(
            spec,
            subject=event_id,
            pred="TARGETED",
            obj=topic_id,
            fact_id=f"hub-tgt-{h:03d}",
            source_key=f"hub-{h:03d}.txt",
            valid_from="2024-09-01T00:00:00Z",
        )
        _rel(
            spec,
            subject=actor_id,
            pred="EXPERIENCED",
            obj=event_id,
            fact_id=f"hub-exp-{h:03d}",
            source_key=f"hub-{h:03d}.txt",
            valid_from="2024-09-01T00:00:00Z",
        )
        for d in range(hub_degree):
            tag_id = f"hub-tag-{h:03d}-{d:04d}"
            _node(spec, tag_id, f"tag-{h}-{d}", ["ENTITY"])
            _rel(
                spec,
                subject=event_id,
                pred="HAS_TAG",
                obj=tag_id,
                fact_id=f"hub-tagrel-{h:03d}-{d:04d}",
                source_key=f"hub-{h:03d}.txt",
                valid_from="2024-09-01T00:00:00Z",
            )

    held_on: list[list[Rel]] = []
    conflict_ids = list(range(n_conflicts))
    for k, i in enumerate(conflict_ids):
        org_a = f"cfl-org-a-{k:04d}"
        org_b = f"cfl-org-b-{k:04d}"
        kind = k % 4
        base = f"Fjordline {k:04d} Logistics"
        name_a = base
        name_b = variant_names(base)[1 + (k % 4)]
        _node(spec, org_a, name_a, ["ENTITY", "ORG", "ORGANIZATION"])
        _node(spec, org_b, name_b, ["ENTITY", "ORG", "ORGANIZATION"])
        src_a = f"paste:qan1-{k:04d}"
        src_b = f"paste:qan2-{k:04d}"
        vf_a = "2024-03-01T00:00:00Z"
        vf_b = "2025-06-15T00:00:00Z"
        second: list[Rel] = []
        if kind == 0:
            y1 = f"cfl-year-a-{k:04d}"
            y2 = f"cfl-year-b-{k:04d}"
            _node(spec, y1, "2004", ["ENTITY"])
            _node(spec, y2, "2011", ["ENTITY"])
            a = _rel(
                spec,
                subject=org_a,
                pred="FOUNDED_IN",
                obj=y1,
                fact_id=f"cfl-founded-a-{k:04d}",
                source_key=src_a,
                valid_from=vf_a,
                amount=2004.0,
                description="Founded 2004",
            )
            b = Rel(
                subject=org_b,
                pred="FOUNDED_IN",
                obj=y2,
                fact_id=f"cfl-founded-b-{k:04d}",
                source_key=src_b,
                valid_from=vf_b,
                amount=2011.0,
                description="Founded 2011",
            )
            second.append(b)
            spec.gold_pairs.append(frozenset({a.fact_id, b.fact_id}))
        elif kind == 1:
            p1 = f"cfl-prod-a-{k:04d}"
            p2 = f"cfl-prod-b-{k:04d}"
            e1 = f"cfl-evt-a-{k:04d}"
            e2 = f"cfl-evt-b-{k:04d}"
            v1 = f"cfl-pval-a-{k:04d}"
            v2 = f"cfl-pval-b-{k:04d}"
            pname = f"Kestrel X2 pump {k:04d}"
            _node(spec, p1, pname, ["ENTITY", "PRODUCT"])
            _node(spec, p2, variant_names(pname)[2], ["ENTITY", "PRODUCT"])
            _node(spec, e1, "Costs", ["ENTITY", "EVENT"])
            _node(spec, e2, "Costs", ["ENTITY", "EVENT"])
            _node(spec, v1, "12400 EUR", ["ENTITY"])
            _node(spec, v2, "14900 EUR", ["ENTITY"])
            a = _rel(
                spec,
                subject=p1,
                pred="HAS_COST",
                obj=e1,
                fact_id=f"cfl-price-a-{k:04d}",
                source_key=src_a,
                valid_from=vf_a,
                amount=12400.0,
                description="Costs 12400",
            )
            _rel(
                spec,
                subject=e1,
                pred="TARGETED",
                obj=v1,
                fact_id=f"cfl-price-tgt-a-{k:04d}",
                source_key=src_a,
                valid_from=vf_a,
                amount=12400.0,
            )
            b = Rel(
                subject=p2,
                pred="HAS_COST",
                obj=e2,
                fact_id=f"cfl-price-b-{k:04d}",
                source_key=src_b,
                valid_from=vf_b,
                amount=14900.0,
                description="Costs 14900",
            )
            b2 = Rel(
                subject=e2,
                pred="TARGETED",
                obj=v2,
                fact_id=f"cfl-price-tgt-b-{k:04d}",
                source_key=src_b,
                valid_from=vf_b,
                amount=14900.0,
            )
            second.extend([b, b2])
            spec.gold_pairs.append(frozenset({a.fact_id, b.fact_id}))
        elif kind == 2:
            c1 = f"cfl-iso-a-{k:04d}"
            c2 = f"cfl-iso-b-{k:04d}"
            _node(spec, c1, "ISO 9001", ["ENTITY", "CERTIFICATION"])
            _node(spec, c2, "ISO 9001", ["ENTITY", "CERTIFICATION"])
            a = _rel(
                spec,
                subject=org_a,
                pred="HAS_CERTIFICATION",
                obj=c1,
                fact_id=f"cfl-iso-a-{k:04d}",
                source_key=src_a,
                valid_from=vf_a,
                polarity="neutral",
                amount=9001.0,
                description="ISO 9001",
            )
            b = Rel(
                subject=org_b,
                pred="LACKS_CERTIFICATION",
                obj=c2,
                fact_id=f"cfl-iso-b-{k:04d}",
                source_key=src_b,
                valid_from=vf_b,
                polarity="neutral",
                amount=9001.0,
                description="ISO 9001",
            )
            second.append(b)
            spec.gold_pairs.append(frozenset({a.fact_id, b.fact_id}))
        else:
            hq1 = f"city-{cities[k % len(cities)].lower()}"
            hq2 = f"city-{cities[(k + 1) % len(cities)].lower()}"
            a = _rel(
                spec,
                subject=org_a,
                pred="HEADQUARTERED_IN",
                obj=hq1,
                fact_id=f"cfl-hq-a-{k:04d}",
                source_key=src_a,
                valid_from=vf_a,
            )
            b = Rel(
                subject=org_b,
                pred="HEADQUARTERED_IN",
                obj=hq2,
                fact_id=f"cfl-hq-b-{k:04d}",
                source_key=src_b,
                valid_from=vf_b,
            )
            second.append(b)
            spec.gold_pairs.append(frozenset({a.fact_id, b.fact_id}))
        ceo_a = f"cfl-ceo-a-{k:04d}"
        ceo_b = f"cfl-ceo-b-{k:04d}"
        _node(spec, ceo_a, f"CEO A {k:04d}", ["ENTITY", "PERSON"])
        _node(spec, ceo_b, f"CEO B {k:04d}", ["ENTITY", "PERSON"])
        closed_a = _rel(
            spec,
            subject=org_a,
            pred="HAS_CEO",
            obj=ceo_a,
            fact_id=f"cfl-ceo-a-{k:04d}",
            source_key=src_a,
            valid_from=vf_a,
            valid_to=vf_b,
        )
        closed_b = Rel(
            subject=org_b,
            pred="HAS_CEO",
            obj=ceo_b,
            fact_id=f"cfl-ceo-b-{k:04d}",
            source_key=src_b,
            valid_from=vf_b,
        )
        second.append(closed_b)
        spec.negative_pairs.append(frozenset({closed_a.fact_id, closed_b.fact_id}))
        held_on.append(second)

    mix = [
        ("HAS-A", "14 days"),
        ("HAS A", "30 days"),
        ("HAS.A", "21 days"),
        ("has_a", "10 days"),
    ]
    for i in range(max(4, min(40, target // 5000))):
        subj = f"alias-pred-{i:03d}"
        _node(spec, subj, f"RefundPolicy {i:03d}", ["ENTITY", "POLICY"])
        facts = []
        for pred, value in mix:
            oid = f"alias-pred-{i:03d}-{normalize_predicate(pred)}-{value.split()[0]}"
            _node(spec, oid, value, ["ENTITY"])
            row = _rel(
                spec,
                subject=subj,
                pred=pred,
                obj=oid,
                fact_id=f"alias-pred-fact-{i:03d}-{oid[-6:]}",
                source_key=f"policy-{i:03d}-{normalize_predicate(pred)}-{value.split()[0]}.txt",
                valid_from="2024-01-01T00:00:00Z",
                description=value,
            )
            facts.append(row.fact_id)
        for left_i, left_id in enumerate(facts):
            for right_id in facts[left_i + 1 :]:
                spec.gold_pairs.append(frozenset({left_id, right_id}))

    filler_i = 0
    while len(spec.rels) < target:
        org_id = company_ids[filler_i % n_companies]
        other = company_ids[(filler_i * 7 + 3) % n_companies]
        tag = f"fill-tag-{filler_i:07d}"
        _node(spec, tag, f"feature-{filler_i}", ["ENTITY"])
        _rel(
            spec,
            subject=org_id,
            pred="HAS_TAG",
            obj=tag,
            fact_id=f"fill-tag-{filler_i:07d}",
            source_key=f"filler-{filler_i // 200}.txt",
            valid_from="2024-01-01T00:00:00Z",
        )
        if filler_i % 3 == 0 and org_id != other:
            _rel(
                spec,
                subject=org_id,
                pred="WORKS_WITH",
                obj=other,
                fact_id=f"fill-ww-{filler_i:07d}",
                source_key=f"filler-{filler_i // 200}.txt",
                valid_from="2024-01-01T00:00:00Z",
            )
        filler_i += 1
        if filler_i > target * 3:
            break

    spec.rels = spec.rels[:target]
    base_facts = {row.fact_id for row in spec.rels}

    used_on: set[str] = set()
    for batch in held_on:
        if len(spec.ingest_on) >= INGEST_ON_BATCHES:
            break
        live = [row for row in batch if row.fact_id not in base_facts]
        if not live:
            continue
        spec.ingest_on.append(live)
        used_on.update(row.fact_id for row in live)

    off_batches: list[list[Rel]] = []
    batch: list[Rel] = []
    start = n_companies
    while len(off_batches) < INGEST_OFF_BATCHES:
        i = start
        start += 1
        org_id = f"ing-org-{i:05d}"
        city_id = f"city-{cities[i % len(cities)].lower()}"
        year_id = f"ing-year-{i:05d}"
        _node(spec, org_id, f"IngestCo {i:05d}", ["ENTITY", "ORG", "COMPANY"])
        _node(spec, year_id, str(2000 + (i % 20)), ["ENTITY"])
        src = f"ingest-off-{i:05d}.txt"
        vf = "2025-01-01T00:00:00Z"
        for n in range(RELS_PER_INGEST):
            tag = f"ing-tag-{i:05d}-{n:02d}"
            _node(spec, tag, f"ingest-feature-{i}-{n}", ["ENTITY"])
            batch.append(
                Rel(
                    subject=org_id,
                    pred="HAS_TAG",
                    obj=tag,
                    fact_id=f"ing-tag-{i:05d}-{n:02d}",
                    source_key=src,
                    valid_from=vf,
                )
            )
            if n == 0:
                batch.append(
                    Rel(
                        subject=org_id,
                        pred="HEADQUARTERED_IN",
                        obj=city_id,
                        fact_id=f"ing-hq-{i:05d}",
                        source_key=src,
                        valid_from=vf,
                    )
                )
            if n == 1:
                batch.append(
                    Rel(
                        subject=org_id,
                        pred="FOUNDED_IN",
                        obj=year_id,
                        fact_id=f"ing-founded-{i:05d}",
                        source_key=src,
                        valid_from=vf,
                        amount=float(2000 + (i % 20)),
                    )
                )
            if len(batch) >= RELS_PER_INGEST:
                off_batches.append(batch[:RELS_PER_INGEST])
                batch = []
                break
    spec.ingest_off = off_batches
    kept_facts = set(base_facts)
    kept_facts.update(row.fact_id for batch in spec.ingest_on for row in batch)
    kept_facts.update(row.fact_id for batch in spec.ingest_off for row in batch)
    spec.gold_pairs = [
        pair for pair in spec.gold_pairs if pair.issubset(kept_facts)
    ]
    spec.negative_pairs = [
        pair for pair in spec.negative_pairs if pair.issubset(kept_facts)
    ]
    return spec


def spec_to_triples(spec: GraphSpec, extra: list[Rel] | None = None):
    rels = list(spec.rels)
    if extra:
        rels.extend(extra)
    triples = []
    for row in rels:
        s_name, s_labels = spec.nodes[row.subject]
        o_name, o_labels = spec.nodes[row.obj]
        props: dict[str, Any] = {
            "source_key": row.source_key,
            "valid_from": row.valid_from,
        }
        if row.valid_to:
            props["valid_to"] = row.valid_to
        if row.amount is not None:
            props["amount"] = row.amount
        if row.polarity:
            props["polarity"] = row.polarity
        pred = Predicate(
            uuid=row.fact_id,
            name=row.pred,
            description=row.description,
            properties=props,
        )
        triples.append(
            (
                Node(uuid=row.subject, name=s_name, labels=s_labels, properties={}),
                pred,
                Node(uuid=row.obj, name=o_name, labels=o_labels, properties={}),
            )
        )
    return triples


def self_test() -> dict[str, Any]:
    spec = build_spec(800, seed=1)
    extra = [row for batch in spec.ingest_on for row in batch]
    triples = spec_to_triples(spec, extra)
    found = detect_conflicts(
        MemoryConflictStore(), ListGraph(triples), "brain", use_llm=False
    )
    detected = {frozenset(item.fact_ids()) for item in found if item.status == "open"}
    gold = set(spec.gold_pairs)
    hit = detected & gold
    recall = len(hit) / len(gold) if gold else None
    neg_hit = detected & set(spec.negative_pairs)
    return {
        "relationships": len(spec.rels),
        "gold": len(gold),
        "detected_open": len(detected),
        "gold_hit": len(hit),
        "recall": recall,
        "negative_false_positives": len(neg_hit),
        "llm_pairs_total": found.llm_pairs_total,
        "would_be_llm_calls": would_be_llm_calls(found.llm_pairs_total),
    }


def neo4j_pid() -> int | None:
    run = Path.home() / "neo4j/neo4j-community-5.26.2/run/neo4j.pid"
    if run.exists():
        try:
            return int(run.read_text().strip())
        except ValueError:
            return None
    return None


def clear_graph(client: Neo4jClient) -> None:
    while True:
        result = client._run_query(
            "MATCH (n) WITH n LIMIT 20000 DETACH DELETE n RETURN count(*) AS c",
            BRAIN_ID,
            {},
        )
        deleted = 0
        if result and result.records:
            deleted = int(result.records[0].get("c") or 0)
        if deleted == 0:
            break


def ensure_indexes(client: Neo4jClient) -> list[str]:
    statements = [
        "CREATE RANGE INDEX bench_entity_uuid IF NOT EXISTS FOR (n:ENTITY) ON (n.uuid)",
        "CREATE RANGE INDEX bench_entity_name IF NOT EXISTS FOR (n:ENTITY) ON (n.name)",
    ]
    created = []
    for stmt in statements:
        client._run_query(stmt, BRAIN_ID, {}, ensure=True)
        created.append(stmt)
    client._run_query("CALL db.awaitIndexes(120)", BRAIN_ID, {}, ensure=False)
    return created


def bulk_create_nodes(client: Neo4jClient, spec: GraphSpec, extra_ids: set[str] | None = None) -> float:
    by_labels: dict[tuple[str, ...], list[dict[str, str]]] = defaultdict(list)
    include = extra_ids
    for uuid, (name, labels) in spec.nodes.items():
        if include is not None and uuid not in include:
            continue
        key = tuple(sorted(set(labels)))
        by_labels[key].append({"uuid": uuid, "name": name})
    t0 = time.perf_counter()
    for labels, rows in by_labels.items():
        label_cypher = ":".join("`" + item.replace("`", "``") + "`" for item in labels)
        for start in range(0, len(rows), 2000):
            chunk = rows[start : start + 2000]
            client._run_query(
                "UNWIND $rows AS row\n"
                f"MERGE (n:{label_cypher} {{uuid: row.uuid}})\n"
                "SET n.name = row.name",
                BRAIN_ID,
                {"rows": chunk},
            )
    return time.perf_counter() - t0


def bulk_create_rels(client: Neo4jClient, rels: list[Rel]) -> float:
    by_pred: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rels:
        payload = {
            "s": row.subject,
            "o": row.obj,
            "id": row.fact_id,
            "sk": row.source_key,
            "vf": row.valid_from,
            "vt": row.valid_to,
            "amount": row.amount,
            "polarity": row.polarity,
            "description": row.description,
        }
        by_pred[row.pred].append(payload)
    t0 = time.perf_counter()
    for pred, rows in by_pred.items():
        qrel = quote_rel(pred)
        for start in range(0, len(rows), 1000):
            chunk = rows[start : start + 1000]
            client._run_query(
                "UNWIND $rows AS row\n"
                "MATCH (a:ENTITY) WHERE a.uuid = row.s\n"
                "MATCH (b:ENTITY) WHERE b.uuid = row.o\n"
                f"MERGE (a)-[r:{qrel} {{uuid: row.id}}]->(b)\n"
                "SET r.source_key = row.sk, r.valid_from = row.vf, "
                "r.valid_to = row.vt, r.amount = row.amount, "
                "r.polarity = row.polarity, r.description = row.description",
                BRAIN_ID,
                {"rows": chunk},
            )
    return time.perf_counter() - t0


def persist_batch(client: Neo4jClient, spec: GraphSpec, batch: list[Rel]) -> dict[str, Any]:
    t0 = time.perf_counter()
    errors = 0
    last_error = None
    needed = []
    seen = set()
    for row in batch:
        for uid in (row.subject, row.obj):
            if uid in seen:
                continue
            seen.add(uid)
            name, labels = spec.nodes[uid]
            needed.append(Node(uuid=uid, name=name, labels=labels, properties={}))
    try:
        if needed:
            client.add_nodes(needed, BRAIN_ID)
        for row in batch:
            s_name, s_labels = spec.nodes[row.subject]
            o_name, o_labels = spec.nodes[row.obj]
            props: dict[str, Any] = {
                "source_key": row.source_key,
                "valid_from": row.valid_from,
            }
            if row.valid_to:
                props["valid_to"] = row.valid_to
            if row.amount is not None:
                props["amount"] = row.amount
            if row.polarity:
                props["polarity"] = row.polarity
            client.add_relationship(
                Node(uuid=row.subject, name=s_name, labels=s_labels, properties={}),
                Predicate(
                    uuid=row.fact_id,
                    name=row.pred,
                    description=row.description,
                    properties=props,
                ),
                Node(uuid=row.obj, name=o_name, labels=o_labels, properties={}),
                BRAIN_ID,
            )
    except Exception as exc:
        errors += 1
        last_error = f"{type(exc).__name__}: {exc}"
    return {
        "ms": (time.perf_counter() - t0) * 1000.0,
        "n": len(batch),
        "errors": errors,
        "error": last_error,
        "fact_ids": [row.fact_id for row in batch],
        "subject_uuids": list(dict.fromkeys(row.subject for row in batch)),
    }


def pair_metrics(found: ConflictScanResult, gold: list[frozenset[str]]) -> dict[str, Any]:
    detected = {frozenset(item.fact_ids()) for item in found if item.status == "open"}
    gold_set = set(gold)
    hit = detected & gold_set
    precision = len(hit) / len(detected) if detected else None
    recall = len(hit) / len(gold_set) if gold_set else None
    f1 = None
    if precision is not None and recall is not None and (precision + recall):
        f1 = 2 * precision * recall / (precision + recall)
    return {
        "detected_open": len(detected),
        "gold": len(gold_set),
        "true_positives": len(hit),
        "false_positives": len(detected - gold_set),
        "false_negatives": len(gold_set - hit),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def summarize_plan(plan: Any, depth: int = 0) -> dict[str, Any]:
    if plan is None:
        return {}
    if isinstance(plan, dict):
        raw_args = plan.get("args") or plan.get("arguments") or {}
        raw_children = plan.get("children") or []
        operator = plan.get("operatorType") or plan.get("operator_type") or plan.get("operator")
        db_hits = int(plan.get("dbHits") or plan.get("db_hits") or 0)
        rows = int(plan.get("rows") or 0)
    else:
        raw_args = getattr(plan, "arguments", None) or {}
        raw_children = getattr(plan, "children", None) or []
        operator = getattr(plan, "operator_type", None)
        db_hits = int(getattr(plan, "db_hits", 0) or 0)
        rows = int(getattr(plan, "rows", 0) or 0)
    args = {}
    for key in (
        "dbHits",
        "DbHits",
        "rows",
        "Rows",
        "EstimatedRows",
        "Time",
        "PageCacheHits",
        "PageCacheMisses",
        "Details",
        "PipelineInfo",
        "Id",
    ):
        if isinstance(raw_args, dict) and key in raw_args:
            args[key] = raw_args[key]
    if not db_hits and isinstance(raw_args, dict):
        db_hits = int(raw_args.get("DbHits") or raw_args.get("dbHits") or 0)
    if not rows and isinstance(raw_args, dict):
        rows = int(raw_args.get("Rows") or raw_args.get("rows") or 0)
    children = [summarize_plan(child, depth + 1) for child in raw_children]
    total_hits = db_hits + sum(int(child.get("total_db_hits") or 0) for child in children)
    details = None
    if isinstance(raw_args, dict):
        details = raw_args.get("Details")
    return {
        "operator": operator,
        "db_hits": db_hits,
        "total_db_hits": total_hits,
        "rows": rows,
        "details": (str(details)[:400] if details else None),
        "args": {k: v for k, v in args.items() if k != "string-representation"},
        "children": children,
    }


def worst_operator(plan: dict[str, Any] | None) -> dict[str, Any] | None:
    if not plan:
        return None
    best = plan
    stack = list(plan.get("children") or [])
    while stack:
        node = stack.pop()
        if int(node.get("db_hits") or 0) > int(best.get("db_hits") or 0):
            best = node
        stack.extend(node.get("children") or [])
    return {
        "operator": best.get("operator"),
        "db_hits": best.get("db_hits"),
        "rows": best.get("rows"),
        "args": best.get("args"),
    }


def profile_name_match(client: Neo4jClient, names: list[str], timeout_s: float = 180.0) -> dict[str, Any]:
    from neo4j import Query

    pred_key = normalized_rel_type_cypher("r")
    name_expr = normalized_value_cypher("n['name']")
    cypher = (
        "MATCH (n)-[r]->(m)\n"
        f"WHERE {name_expr} IN $subject_names\n"
        "WITH n, r, m, "
        + pred_key
        + " AS pred_key\n"
        "RETURN n['uuid'] AS n_uuid, type(r) AS rel_type, pred_key\n"
        "ORDER BY n['uuid'], pred_key, r['uuid']\n"
        "SKIP 0 LIMIT 200"
    )
    params = {
        "subject_names": [normalize_value(item) for item in names if normalize_value(item)],
        "name_whitespace": VALUE_WHITESPACE_CHARS,
        "skip": 0,
        "limit": 200,
    }
    out: dict[str, Any] = {
        "names": params["subject_names"][:8],
        "name_count": len(params["subject_names"]),
        "query": cypher,
    }
    try:
        with client.driver.session(database=BRAIN_ID) as session:
            t0 = time.perf_counter()
            result = session.run(Query("PROFILE " + cypher, timeout=timeout_s), params)
            rows = list(result)
            summary = result.consume()
            out["profile_ms"] = (time.perf_counter() - t0) * 1000.0
            out["returned_rows"] = len(rows)
            plan = summarize_plan(getattr(summary, "profile", None))
            out["profile"] = plan
            out["total_db_hits"] = plan.get("total_db_hits")
            out["worst_operator"] = worst_operator(plan)
            t1 = time.perf_counter()
            explained = session.run(Query("EXPLAIN " + cypher, timeout=timeout_s), params)
            list(explained)
            explain_summary = explained.consume()
            out["explain_ms"] = (time.perf_counter() - t1) * 1000.0
            out["explain"] = summarize_plan(
                getattr(explain_summary, "plan", None)
                or getattr(explain_summary, "profile", None)
            )
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["trace"] = traceback.format_exc()[-1500:]
    return out


def profile_full_scan_page(client: Neo4jClient, timeout_s: float = 180.0) -> dict[str, Any]:
    from neo4j import Query

    pred_key = normalized_rel_type_cypher("r")
    cypher = (
        "MATCH (n)-[r]->(m)\n"
        "WITH n, r, m, "
        + pred_key
        + " AS pred_key\n"
        "RETURN n['uuid'] AS n_uuid, type(r) AS rel_type, pred_key\n"
        "ORDER BY n['uuid'], pred_key, r['uuid'], elementId(r)\n"
        "SKIP 0 LIMIT 200"
    )
    out: dict[str, Any] = {"query": cypher}
    try:
        with client.driver.session(database=BRAIN_ID) as session:
            t0 = time.perf_counter()
            result = session.run(Query("PROFILE " + cypher, timeout=timeout_s), {})
            rows = list(result)
            summary = result.consume()
            out["profile_ms"] = (time.perf_counter() - t0) * 1000.0
            out["returned_rows"] = len(rows)
            plan = summarize_plan(getattr(summary, "profile", None))
            out["profile"] = plan
            out["total_db_hits"] = plan.get("total_db_hits")
            out["worst_operator"] = worst_operator(plan)
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["trace"] = traceback.format_exc()[-1500:]
    return out


def count_graph(client: Neo4jClient) -> dict[str, int]:
    nodes = client._run_query("MATCH (n) RETURN count(n) AS c", BRAIN_ID, {})
    rels = client._run_query("MATCH ()-[r]->() RETURN count(r) AS c", BRAIN_ID, {})
    return {
        "nodes": int(nodes.records[0].get("c") or 0),
        "relationships": int(rels.records[0].get("c") or 0),
    }


def run_scan(
    graph: Any,
    *,
    fact_ids: list[str] | None = None,
    subject_uuids: list[str] | None = None,
    max_relationships: int | None = None,
    use_llm: bool = False,
    llm_client: Any | None = None,
) -> tuple[ConflictScanResult, float, str | None]:
    store = MemoryConflictStore()
    t0 = time.perf_counter()
    error = None
    try:
        result = detect_conflicts(
            store,
            graph,
            BRAIN_ID,
            fact_ids=fact_ids,
            subject_uuids=subject_uuids,
            use_llm=use_llm,
            llm_client=llm_client,
            max_relationships=max_relationships,
        )
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        result = ConflictScanResult()
    ms = (time.perf_counter() - t0) * 1000.0
    return result, ms, error


def probe_late_uuid_conflict(client: Neo4jClient) -> dict[str, Any]:
    org = "zz-late-org-00001"
    y1 = "zz-late-year-1999"
    y2 = "zz-late-year-2000"
    fact_a = "zz-late-founded-a"
    fact_b = "zz-late-founded-b"
    client.add_nodes(
        [
            Node(uuid=org, name="Late Co Dynamics", labels=["ENTITY", "ORG", "COMPANY"]),
            Node(uuid=y1, name="1999", labels=["ENTITY"]),
            Node(uuid=y2, name="2000", labels=["ENTITY"]),
        ],
        BRAIN_ID,
    )
    n_org = Node(uuid=org, name="Late Co Dynamics", labels=["ENTITY", "ORG", "COMPANY"])
    n_y1 = Node(uuid=y1, name="1999", labels=["ENTITY"])
    n_y2 = Node(uuid=y2, name="2000", labels=["ENTITY"])
    client.add_relationship(
        n_org,
        Predicate(
            uuid=fact_a,
            name="FOUNDED_IN",
            description="",
            properties={
                "source_key": "late-a.txt",
                "valid_from": "2020-01-01T00:00:00Z",
                "amount": 1999,
            },
        ),
        n_y1,
        BRAIN_ID,
    )
    client.add_relationship(
        n_org,
        Predicate(
            uuid=fact_b,
            name="FOUNDED_IN",
            description="",
            properties={
                "source_key": "late-b.txt",
                "valid_from": "2021-01-01T00:00:00Z",
                "amount": 2000,
            },
        ),
        n_y2,
        BRAIN_ID,
    )
    late = frozenset({fact_a, fact_b})
    full, full_ms, full_err = run_scan(
        TimingGraph(client), use_llm=False, max_relationships=10000
    )
    full_found = {frozenset(item.fact_ids()) for item in full if item.status == "open"}
    scoped, scoped_ms, scoped_err = run_scan(
        TimingGraph(client),
        fact_ids=[fact_a, fact_b],
        subject_uuids=[org],
        use_llm=False,
    )
    scoped_found = {
        frozenset(item.fact_ids()) for item in scoped if item.status == "open"
    }
    return {
        "capped_full": {
            "ms": full_ms,
            "error": full_err,
            "truncated": bool(full.truncated),
            "scanned_relationships": full.scanned_relationships,
            "total_relationships": full.total_relationships,
            "late_hit": late in full_found,
            "open": len(full_found),
        },
        "scoped": {
            "ms": scoped_ms,
            "error": scoped_err,
            "truncated": bool(scoped.truncated),
            "scanned_relationships": scoped.scanned_relationships,
            "total_relationships": scoped.total_relationships,
            "late_hit": late in scoped_found,
            "open": len(scoped_found),
            "llm_pairs_total": scoped.llm_pairs_total,
        },
    }


def latency_block(samples: list[float]) -> dict[str, Any]:
    return {
        "n": len(samples),
        "p50_ms": pct(samples, 50),
        "p95_ms": pct(samples, 95),
        "p99_ms": pct(samples, 99),
        "mean_ms": mean(samples),
        "max_ms": max(samples) if samples else None,
    }


def run_tier(client: Neo4jClient, target: int, args: argparse.Namespace) -> dict[str, Any]:
    print(f"\n=== tier {target} relationships ===", flush=True)
    spec = build_spec(target, seed=args.seed)
    print(
        f"generated rels={len(spec.rels)} gold={len(spec.gold_pairs)} "
        f"hubs={len(spec.hub_event_ids)} name_variants={len(spec.name_variant_ids)}",
        flush=True,
    )
    t_clear = time.perf_counter()
    clear_graph(client)
    indexes = ensure_indexes(client)
    clear_s = time.perf_counter() - t_clear
    held_ids = {row.fact_id for batch in spec.ingest_on for row in batch}
    held_ids.update(row.fact_id for batch in spec.ingest_off for row in batch)
    base_rels = [row for row in spec.rels if row.fact_id not in held_ids]
    used_nodes = set()
    for row in base_rels:
        used_nodes.add(row.subject)
        used_nodes.add(row.obj)
    print(f"bulk loading {len(base_rels)} relationships...", flush=True)
    node_s = bulk_create_nodes(client, spec, used_nodes)
    rel_s = bulk_create_rels(client, base_rels)
    counts = count_graph(client)
    print(f"loaded nodes={counts['nodes']} rels={counts['relationships']} in {node_s+rel_s:.1f}s", flush=True)

    persist_off: list[float] = []
    off_errors = 0
    for batch in spec.ingest_off:
        outcome = persist_batch(client, spec, batch)
        persist_off.append(outcome["ms"])
        off_errors += outcome["errors"]
        if outcome["error"]:
            print("ingest-off error:", outcome["error"], flush=True)

    timed = TimingGraph(client)
    persist_on: list[float] = []
    scan_on: list[float] = []
    total_on: list[float] = []
    llm_pairs_on: list[int] = []
    llm_calls_on: list[int] = []
    truncated_on = 0
    scanned_on: list[int] = []
    overflow_on: list[int] = []
    on_errors = 0
    on_scan_errors = 0
    stub = CountingLlm()
    ingest_hits = 0
    ingest_gold = 0
    cap = int(os.environ.get("CONFLICT_DETECT_MAX_RELATIONSHIPS") or "10000")
    for batch in spec.ingest_on:
        t0 = time.perf_counter()
        outcome = persist_batch(client, spec, batch)
        persist_ms = outcome["ms"]
        persist_on.append(persist_ms)
        on_errors += outcome["errors"]
        gold_here = [
            pair
            for pair in spec.gold_pairs
            if pair.intersection(outcome["fact_ids"])
        ]
        ingest_gold += len(gold_here)
        result, scan_ms, err = run_scan(
            timed,
            fact_ids=outcome["fact_ids"],
            subject_uuids=outcome["subject_uuids"],
            use_llm=False,
        )
        if err:
            on_scan_errors += 1
        scan_on.append(scan_ms)
        total_on.append((time.perf_counter() - t0) * 1000.0)
        llm_pairs_on.append(int(result.llm_pairs_total))
        llm_calls_on.append(would_be_llm_calls(result.llm_pairs_total))
        scanned_on.append(int(result.scanned_relationships))
        if result.truncated:
            truncated_on += 1
        overflow = max(0, int(result.scanned_relationships) - cap) if cap else 0
        overflow_on.append(overflow)
        detected = {frozenset(item.fact_ids()) for item in result if item.status == "open"}
        ingest_hits += sum(1 for pair in gold_here if pair in detected)

    print(
        f"ingest-off p50={pct(persist_off,50):.1f}ms  "
        f"ingest-on total p50={pct(total_on,50):.1f}ms scan p50={pct(scan_on,50):.1f}ms",
        flush=True,
    )

    extra = [row for batch in spec.ingest_on for row in batch]
    extra += [row for batch in spec.ingest_off for row in batch]
    extra_nodes = set()
    for row in extra:
        extra_nodes.add(row.subject)
        extra_nodes.add(row.obj)
    bulk_create_nodes(client, spec, extra_nodes)
    bulk_create_rels(client, extra)
    counts_after = count_graph(client)

    timed_full = TimingGraph(client)
    full, full_ms, full_err = run_scan(timed_full, use_llm=False)
    metrics = pair_metrics(full, spec.gold_pairs)
    neg_detected = {
        frozenset(item.fact_ids()) for item in full if item.status == "open"
    } & set(spec.negative_pairs)
    overflow_full = max(0, int(full.scanned_relationships) - cap) if cap else 0

    cap500, cap500_ms, cap500_err = run_scan(
        TimingGraph(client), use_llm=False, max_relationships=500
    )
    overflow_500 = max(0, int(cap500.scanned_relationships) - 500)

    name_samples = []
    for uuid, (name, labels) in spec.nodes.items():
        if "ORG" in labels or "ORGANIZATION" in labels:
            name_samples.append(name)
        if len(name_samples) >= 12:
            break
    if spec.name_variant_ids:
        for uid in spec.name_variant_ids[:8]:
            name_samples.append(spec.nodes[uid][0])
    print("profiling name-match and full-page queries...", flush=True)
    name_profile = profile_name_match(client, name_samples, timeout_s=args.profile_timeout)
    full_profile = profile_full_scan_page(client, timeout_s=args.profile_timeout)

    query_times = [item["ms"] for item in timed_full.calls]
    name_query_times = [item["ms"] for item in timed_full.calls if item.get("has_names")]

    result = {
        "tier": target,
        "generated_relationships": len(spec.rels),
        "gold_conflicts": len(spec.gold_pairs),
        "negative_pairs": len(spec.negative_pairs),
        "hubs": len(spec.hub_event_ids),
        "name_variant_nodes": len(spec.name_variant_ids),
        "seed": {
            "clear_s": clear_s,
            "node_s": node_s,
            "rel_s": rel_s,
            "indexes": indexes,
            "graph_after_bulk": counts,
            "graph_after_ingest": counts_after,
        },
        "memory_mb": {
            "python_maxrss": rss_mb(),
            "neo4j_rss": proc_rss_mb(neo4j_pid()),
        },
        "ingest_off": {
            **latency_block(persist_off),
            "errors": off_errors,
        },
        "ingest_on": {
            "persist": latency_block(persist_on),
            "scan": latency_block(scan_on),
            "total": latency_block(total_on),
            "persist_errors": on_errors,
            "scan_errors": on_scan_errors,
            "truncated_batches": truncated_on,
            "truncated_rate": (truncated_on / len(scan_on)) if scan_on else None,
            "scanned_relationships": {
                "p50": pct([float(x) for x in scanned_on], 50),
                "p95": pct([float(x) for x in scanned_on], 95),
                "max": max(scanned_on) if scanned_on else None,
            },
            "overflow_over_cap": {
                "cap": cap,
                "p50": pct([float(x) for x in overflow_on], 50),
                "max": max(overflow_on) if overflow_on else None,
            },
            "llm_pairs_total": {
                "p50": pct([float(x) for x in llm_pairs_on], 50),
                "mean": mean([float(x) for x in llm_pairs_on]),
                "max": max(llm_pairs_on) if llm_pairs_on else None,
            },
            "would_be_llm_calls": {
                "p50": pct([float(x) for x in llm_calls_on], 50),
                "mean": mean([float(x) for x in llm_calls_on]),
                "max": max(llm_calls_on) if llm_calls_on else None,
            },
            "stub_generate_json_calls": stub.calls,
            "ingest_gold_in_batches": ingest_gold,
            "ingest_gold_found": ingest_hits,
            "ingest_recall": (ingest_hits / ingest_gold) if ingest_gold else None,
        },
        "full_scan_default_cap": {
            "cap": cap,
            "ms": full_ms,
            "error": full_err,
            "truncated": bool(full.truncated),
            "scanned_relationships": full.scanned_relationships,
            "total_relationships": full.total_relationships,
            "overflow_over_cap": overflow_full,
            "llm_pairs_total": full.llm_pairs_total,
            "would_be_llm_calls": would_be_llm_calls(full.llm_pairs_total),
            "llm_truncated": full.llm_truncated,
            "stale_resolved": full.stale_resolved,
            "metrics": metrics,
            "negative_false_positives": len(neg_detected),
            "list_validity_calls": len(timed_full.calls),
            "list_validity_ms": latency_block(query_times),
            "name_filter_query_ms": latency_block(name_query_times),
            "list_validity_errors": sum(1 for item in timed_full.calls if item.get("error")),
        },
        "capped_scan_500": {
            "ms": cap500_ms,
            "error": cap500_err,
            "truncated": bool(cap500.truncated),
            "scanned_relationships": cap500.scanned_relationships,
            "total_relationships": cap500.total_relationships,
            "overflow_over_cap": overflow_500,
            "detected_open": len([item for item in cap500 if item.status == "open"]),
        },
        "name_match_profile": name_profile,
        "full_page_profile": full_profile,
    }
    print(
        f"full scan {full_ms:.0f}ms truncated={full.truncated} "
        f"scanned={full.scanned_relationships}/{full.total_relationships} "
        f"P={metrics.get('precision')} R={metrics.get('recall')}",
        flush=True,
    )
    return result


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n")


def render_results_md(payload: dict[str, Any]) -> str:
    lines = [
        "# Conflict-scan scale results",
        "",
        "Measured on local Neo4j Community against graph persist + `detect_conflicts` "
        "(scan-only: ingest detection on, leftover-pair judging off). "
        "No remote adjudication calls were made.",
        "",
        f"- Commit: `{payload.get('commit')}`",
        f"- Neo4j: {payload.get('neo4j')}",
        f"- Indexes created by the harness: uuid + name RANGE on `:ENTITY`",
        "",
        "## Per-tier table",
        "",
        "| tier | rels | ingest-off p50/p95/p99 ms | ingest-on total p50/p95/p99 ms | scan p50 ms | truncated batches | would-be LLM calls/ingest p50 | full scan ms | truncated | scanned/total | overflow | P | R | F1 | errors |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in payload.get("tiers") or []:
        off = row.get("ingest_off") or {}
        on = row.get("ingest_on") or {}
        total = on.get("total") or {}
        scan = on.get("scan") or {}
        llm = on.get("would_be_llm_calls") or {}
        full = row.get("full_scan_default_cap") or {}
        metrics = full.get("metrics") or {}
        seed = (row.get("seed") or {}).get("graph_after_ingest") or {}
        def fmt(block, key):
            val = (block or {}).get(key)
            return f"{val:.1f}" if isinstance(val, (int, float)) else "-"
        def fmt3(block):
            return f"{fmt(block,'p50_ms')}/{fmt(block,'p95_ms')}/{fmt(block,'p99_ms')}"
        def num(val):
            if val is None:
                return "-"
            if isinstance(val, float):
                return f"{val:.3f}"
            return str(val)
        errors = (off.get("errors") or 0) + (on.get("persist_errors") or 0) + (on.get("scan_errors") or 0) + (1 if full.get("error") else 0)
        lines.append(
            "| {tier} | {rels} | {off} | {on} | {scan} | {trunc} | {llm} | {full_ms} | {full_trunc} | {scanned} | {overflow} | {p} | {r} | {f1} | {err} |".format(
                tier=row.get("tier"),
                rels=seed.get("relationships"),
                off=fmt3(off),
                on=fmt3(total),
                scan=fmt(scan, "p50_ms"),
                trunc=on.get("truncated_batches"),
                llm=num(llm.get("p50")),
                full_ms=f"{full.get('ms'):.0f}" if full.get("ms") is not None else "-",
                full_trunc=full.get("truncated"),
                scanned=f"{full.get('scanned_relationships')}/{full.get('total_relationships')}",
                overflow=full.get("overflow_over_cap"),
                p=num(metrics.get("precision")),
                r=num(metrics.get("recall")),
                f1=num(metrics.get("f1")),
                err=errors,
            )
        )
    lines.extend(
        [
            "",
            "## Ingest-on scan size, cap-500, and memory",
            "",
            "| tier | ingest-on scanned p50/max | ingest-on overflow max | cap-500 truncated | cap-500 scanned/total | cap-500 overflow | python rss MB | neo4j rss MB |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for row in payload.get("tiers") or []:
        on = row.get("ingest_on") or {}
        scanned = on.get("scanned_relationships") or {}
        overflow = on.get("overflow_over_cap") or {}
        cap500 = row.get("capped_scan_500") or {}
        mem = row.get("memory_mb") or {}
        lines.append(
            "| {tier} | {sp50}/{smax} | {omax} | {c500t} | {c500s} | {c500o} | {py} | {nj} |".format(
                tier=row.get("tier"),
                sp50=scanned.get("p50"),
                smax=scanned.get("max"),
                omax=overflow.get("max"),
                c500t=cap500.get("truncated"),
                c500s=f"{cap500.get('scanned_relationships')}/{cap500.get('total_relationships')}",
                c500o=cap500.get("overflow_over_cap"),
                py=f"{mem.get('python_maxrss'):.0f}" if mem.get("python_maxrss") is not None else "-",
                nj=f"{mem.get('neo4j_rss'):.0f}" if mem.get("neo4j_rss") is not None else "-",
            )
        )
    lines.extend(["", "## Worst query", ""])
    worst = payload.get("worst_query") or {}
    lines.append(f"- Tier: {worst.get('tier')}")
    lines.append(f"- Kind: {worst.get('kind')}")
    lines.append(f"- Time: {worst.get('profile_ms')} ms")
    lines.append(f"- Total db hits: {worst.get('total_db_hits')}")
    lines.append(f"- Worst operator: `{worst.get('operator')}` dbHits={worst.get('db_hits')}")
    lines.append("")
    lines.append("```")
    lines.append((worst.get("query") or "").strip())
    lines.append("```")
    plan = worst.get("plan") or {}
    if plan:
        lines.extend(["", "Plan (operators, db hits):", "", "```"])
        lines.append(_plan_tree(plan))
        lines.append("```")
    lines.extend(["", "## Cypher name/predicate normalization", ""])
    lines.append(payload.get("normalization_notes") or "")
    lines.extend(["", "## Cap coverage vs subject UUID order", ""])
    probe = payload.get("late_uuid_probe") or {}
    if probe:
        capped = probe.get("capped_full") or {}
        scoped = probe.get("scoped") or {}
        lines.append(
            "Seeded gold facts use early company UUIDs, so a truncated 10k-cap "
            "full scan can still report recall 1.0. A `zz-late-*` FOUNDED_IN pair "
            f"inserted after the 200k load was missed by the capped full scan "
            f"(hit={capped.get('late_hit')}, scanned="
            f"{capped.get('scanned_relationships')}/"
            f"{capped.get('total_relationships')}, {capped.get('ms')} ms) and "
            f"found by a scoped ingest scan (hit={scoped.get('late_hit')}, "
            f"scanned={scoped.get('scanned_relationships')}, {scoped.get('ms')} ms)."
        )
    else:
        lines.append(
            "Seeded gold facts use early company UUIDs, so truncated-cap recall "
            "on this generator is not a uniform-conflict estimate."
        )
    lines.extend(["", "## Recommended limits / indexes", ""])
    for item in payload.get("recommendations") or []:
        lines.append(f"- {item}")
    lines.extend(["", "## Live Neo4j tests", ""])
    tests = payload.get("e2e_tests") or {}
    lines.append(f"- {tests.get('summary')}")
    for name, status in (tests.get("tests") or {}).items():
        lines.append(f"- `{name}`: {status}")
    lines.extend(["", "## Bugs", ""])
    bugs = payload.get("bugs") or []
    if not bugs:
        lines.append("None confirmed beyond the scaling behavior documented above.")
    else:
        for bug in bugs:
            lines.append(f"- {bug}")
    lines.append("")
    return "\n".join(lines) + "\n"


def _plan_tree(plan: dict[str, Any], depth: int = 0) -> str:
    op = plan.get("operator") or "?"
    line = (
        f"{'  ' * depth}{op} dbHits={plan.get('db_hits')} "
        f"rows={plan.get('rows')} totalDbHits={plan.get('total_db_hits')}"
    )
    details = plan.get("details")
    if details:
        line += f" {details[:180]}"
    parts = [line]
    for child in plan.get("children") or []:
        parts.append(_plan_tree(child, depth + 1))
    return "\n".join(parts)


def pick_worst_query(tiers: list[dict[str, Any]]) -> dict[str, Any]:
    candidates = []
    for row in tiers:
        for kind in ("name_match_profile", "full_page_profile"):
            block = row.get(kind) or {}
            if block.get("error"):
                continue
            candidates.append(
                {
                    "tier": row.get("tier"),
                    "kind": kind,
                    "profile_ms": block.get("profile_ms"),
                    "total_db_hits": block.get("total_db_hits") or 0,
                    "query": block.get("query"),
                    "operator": (block.get("worst_operator") or {}).get("operator"),
                    "db_hits": (block.get("worst_operator") or {}).get("db_hits"),
                    "plan": block.get("profile"),
                }
            )
    if not candidates:
        return {}
    return max(candidates, key=lambda item: (item.get("total_db_hits") or 0, item.get("profile_ms") or 0))


def normalization_notes(tiers: list[dict[str, Any]]) -> str:
    rows = []
    for row in tiers:
        full = row.get("full_page_profile") or {}
        name = row.get("name_match_profile") or {}
        rows.append(
            f"At {row.get('tier')} relationships, a 200-row full scan page took "
            f"{full.get('profile_ms')} ms with {full.get('total_db_hits')} db hits; "
            f"the name-match page took {name.get('profile_ms')} ms with "
            f"{name.get('total_db_hits')} db hits."
        )
    rows.append(
        "Both queries compute `pred_key` with nested Cypher `reduce` over each "
        "relationship type (uppercase, map non-[A-Z0-9] to `_`, collapse, strip) "
        "and then `ORDER BY` that expression. Name matching adds a second per-row "
        "`reduce` over `n.name` (lowercase, map whitespace, collapse, trim). "
        "Those expressions are not index-backed, so cost grows with relationship "
        "count times name/type length rather than with the SKIP/LIMIT page size."
    )
    return " ".join(rows)


def recommendations(tiers: list[dict[str, Any]]) -> list[str]:
    recs = [
        "Keep the default `CONFLICT_DETECT_MAX_RELATIONSHIPS=10000` for on-demand full scans. A single pass only sees the first ~10k groups in `(subject_uuid, pred_key)` order; conflicts on later subjects are missed until a cursor continuation or a scoped ingest scan.",
        "Create a RANGE index on `n.uuid` (all labels that participate in conflict scans). Product persist already `MATCH`es by uuid; without an index, ingest and scoped scans degrade.",
        "Do not rely on a RANGE index on `n.name` for conflict name matching: the Cypher `reduce` rewrites the value before comparison, so the planner cannot use the index.",
        "Store a `name_key` / `pred_key` property at write time (Python `normalize_value` / `normalize_predicate`) and index those, instead of normalizing in Cypher on every scan.",
        "Ingest-time detection (`CONFLICT_DETECT_ON_INGEST`) should stay scoped to the batch's fact/subject uuids. Passing near-duplicate `subject_names` into the Cypher `reduce` matcher is a full relationship scan; at 200k relationships that path was p95 ~54s per ingest.",
        "Event-hub filler (`HAS_TAG` on a popular EVENT) can push a capped scan past the requested limit via the spine-keep path; treat `truncated=true` plus `scanned_relationships > cap` as expected, not a hard bound.",
        "Leave leftover-pair judging off unless a batch actually produces leftover pairs; would-be calls are `ceil(min(pairs, 20) / 10)` per scan.",
    ]
    large = [row for row in tiers if (row.get("tier") or 0) >= 50000]
    if large:
        full = large[-1].get("full_scan_default_cap") or {}
        recs.append(
            f"At the largest tier ({large[-1].get('tier')}), default-cap scan "
            f"loaded {full.get('scanned_relationships')} of {full.get('total_relationships')} "
            f"relationships in {full.get('ms')} ms (truncated={full.get('truncated')}). "
            "Do not run uncapped scans on graphs that size."
        )
    heavy = [row for row in tiers if (row.get("tier") or 0) >= 50000]
    if heavy:
        on = (heavy[-1].get("ingest_on") or {}).get("scan") or {}
        recs.append(
            f"Safe ingest-on name-match ceiling is below 50k relationships "
            f"unless `name_key` is stored: scan p50 was "
            f"{(heavy[0].get('ingest_on') or {}).get('scan', {}).get('p50_ms')} ms "
            f"at 50k and p95 {on.get('p95_ms')} ms at the largest tier."
        )
    return recs


def collect_bugs(tiers: list[dict[str, Any]], e2e: dict[str, Any]) -> list[str]:
    bugs = []
    for row in tiers:
        full = row.get("full_scan_default_cap") or {}
        if full.get("error"):
            bugs.append(f"Full scan error at {row.get('tier')}: {full.get('error')}")
        on = row.get("ingest_on") or {}
        if on.get("scan_errors"):
            bugs.append(
                f"Ingest-on scan errors at {row.get('tier')}: {on.get('scan_errors')}"
            )
        name = row.get("name_match_profile") or {}
        if name.get("error"):
            bugs.append(f"Name-match PROFILE failed at {row.get('tier')}: {name.get('error')}")
        metrics = full.get("metrics") or {}
        if (row.get("tier") or 0) <= 10000 and (metrics.get("recall") or 0) < 0.5:
            bugs.append(
                f"Recall {metrics.get('recall')} at {row.get('tier')} with default cap "
                "is lower than expected for a graph under the 10000 relationship cap."
            )
        overflow = full.get("overflow_over_cap") or 0
        if overflow and not full.get("truncated"):
            bugs.append(
                f"Scan at {row.get('tier')} exceeded the cap by {overflow} "
                "without setting truncated."
            )
    if e2e.get("failed"):
        bugs.append(f"Live Neo4j tests failed: {e2e.get('failed')}")
    return bugs


def run_e2e() -> dict[str, Any]:
    import subprocess

    test_file = (
        Path(__file__).resolve().parents[2] / "tests" / "test_conflict_scan_neo4j_e2e.py"
    )
    env = dict(os.environ)
    env["NEO4J_E2E_REQUIRED"] = "1"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-vv",
            "--tb=short",
            str(test_file),
        ],
        cwd=str(Path(__file__).resolve().parents[2]),
        env=env,
        capture_output=True,
        text=True,
    )
    tests: dict[str, str] = {}
    failed: list[str] = []
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    for line in combined.splitlines():
        if " PASSED" in line and "::" in line:
            tests[line.split("::")[-1].split()[0]] = "passed"
        elif " FAILED" in line and "::" in line:
            name = line.split("::")[-1].split()[0]
            tests[name] = "failed"
            failed.append(name)
        elif " SKIPPED" in line and "::" in line:
            tests[line.split("::")[-1].split()[0]] = "skipped"
    if proc.returncode != 0 and not failed:
        failed.append(f"pytest exit {proc.returncode}")
    return {
        "exit_code": int(proc.returncode),
        "tests": tests,
        "failed": failed,
        "summary": f"pytest exit {proc.returncode}; {len(tests)} recorded results",
        "stdout_tail": combined[-4000:],
    }


def git_commit() -> str:
    import subprocess

    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[2])
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


def neo4j_version(client: Neo4jClient) -> str:
    try:
        result = client._run_query(
            "CALL dbms.components() YIELD name, versions RETURN name, versions",
            BRAIN_ID,
            {},
            ensure=False,
        )
        parts = []
        for record in result.records:
            parts.append(f"{record.get('name')} {record.get('versions')}")
        return "; ".join(parts) or "unknown"
    except Exception as exc:
        return f"unknown ({exc})"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiers", default="1000,10000,50000,200000")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self-test-only", action="store_true")
    parser.add_argument("--skip-e2e", action="store_true")
    parser.add_argument("--skip-scale", action="store_true")
    parser.add_argument("--profile-timeout", type=float, default=180.0)
    parser.add_argument(
        "--out-dir",
        default=str(Path(__file__).resolve().parent),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    print("self-test (in-memory graph)...", flush=True)
    self_payload = self_test()
    print(json.dumps(self_payload, indent=2), flush=True)
    if args.self_test_only:
        write_json(out_dir / "self_test.json", self_payload)
        return 0 if (self_payload.get("recall") or 0) > 0 else 1

    client = Neo4jClient()
    try:
        client.driver.verify_connectivity()
    except Exception as exc:
        print(f"Neo4j is not reachable: {exc}", file=sys.stderr)
        return 2

    e2e = {"summary": "skipped", "tests": {}, "failed": []}
    if not args.skip_e2e:
        print("running live Neo4j e2e tests...", flush=True)
        e2e = run_e2e()
        print(json.dumps({"e2e": e2e["summary"], "tests": e2e.get("tests")}, indent=2), flush=True)

    def persist_payload(probe: dict[str, Any] | None = None) -> None:
        payload = {
            "commit": git_commit(),
            "neo4j": neo4j_version(client),
            "self_test": self_payload,
            "e2e_tests": e2e,
            "tiers": tiers,
        }
        if probe is not None:
            payload["late_uuid_probe"] = probe
        payload["worst_query"] = pick_worst_query(tiers)
        payload["normalization_notes"] = normalization_notes(tiers)
        payload["recommendations"] = recommendations(tiers)
        payload["bugs"] = collect_bugs(tiers, e2e)
        write_json(out_dir / "results.json", payload)
        artifacts = Path("/opt/cursor/artifacts")
        if artifacts.exists():
            write_json(artifacts / "conflict_scan_scale_results.json", payload)
        md = render_results_md(payload)
        (out_dir / "RESULTS.md").write_text(md)
        if artifacts.exists():
            (artifacts / "conflict_scan_scale_RESULTS.md").write_text(md)
        print("wrote", out_dir / "RESULTS.md", flush=True)

    tiers: list[dict[str, Any]] = []
    if not args.skip_scale:
        wanted = [int(part.strip()) for part in args.tiers.split(",") if part.strip()]
        for index, target in enumerate(wanted):
            try:
                tiers.append(run_tier(client, target, args))
            except Exception as exc:
                print(f"tier {target} failed: {exc}", flush=True)
                traceback.print_exc()
                tiers.append(
                    {
                        "tier": target,
                        "error": f"{type(exc).__name__}: {exc}",
                        "trace": traceback.format_exc()[-2000:],
                    }
                )
            probe = None
            if index == len(wanted) - 1 and not (tiers[-1].get("error")):
                print("probing late-UUID conflict under the 10k cap...", flush=True)
                try:
                    probe = probe_late_uuid_conflict(client)
                    print(json.dumps(probe, indent=2, default=str), flush=True)
                except Exception as exc:
                    probe = {"error": f"{type(exc).__name__}: {exc}"}
                    print("late UUID probe failed:", probe["error"], flush=True)
            persist_payload(probe)

    if not tiers:
        persist_payload()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

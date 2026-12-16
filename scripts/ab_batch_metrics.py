"""Offline measurements for the local batch-ingestion experiment."""

from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from itertools import combinations

import networkx as nx
import numpy as np


def matched(response, patterns):
    """Require the subject and answer in the same retrieved evidence, not metadata."""
    if response.get("degraded") or response.get("no_match"):
        return False
    evidence = list(response.get("source_passages") or [])
    evidence.extend((response.get("text_context") or "").splitlines())
    return any(
        all(re.search(r"\b(?:" + pat + r")\b", line, re.IGNORECASE) for pat in patterns)
        for line in evidence
    )


def candidate_pairs(nodes):
    # Compare physical rows: two Neo4j nodes may share a uuid but differ in labels.
    families = defaultdict(list)
    for node in nodes:
        families[node["family"]].append(node)
    for family in families.values():
        vectors = np.array([n["vector"] for n in family], dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if not np.all(np.isfinite(norms) & (norms > 0)):
            raise ValueError(
                "Missing or unusable name vector; cannot score duplicate pairs"
            )
        vectors /= norms
        names = [re.findall(r"[a-z0-9]+", n["name"].lower()) for n in family]
        initials = [
            "".join(w[0] for w in words if w not in {"of", "the", "and", "for"})
            for words in names
        ]
        for i, j in combinations(range(len(family)), 2):
            a, b = family[i], family[j]
            acronym = any(
                len(initials[k]) >= 2 and initials[k] == "".join(names[l])
                for k, l in ((i, j), (j, i))
            )
            similarity = float(vectors[i] @ vectors[j])
            if acronym or a["ckey"] == b["ckey"] or similarity >= 0.92:
                yield a, b, round(similarity, 5)


def graph_metrics(nodes, edges, judge):
    """Directed triples, undirected connectivity, and edge-sourced provenance."""
    if not nodes or not edges:
        raise ValueError("No nodes or facts; refusing an empty graph comparison")
    by_id = {n["id"]: n for n in nodes}
    adjacency = nx.Graph()
    adjacency.add_nodes_from(by_id)
    chunks = defaultdict(set)
    triples = set()
    corroborated = 0
    for edge in edges:
        u, v = edge["tail"], edge["tip"]
        triples.add((by_id[u]["ckey"], edge["predicate"].upper(), by_id[v]["ckey"]))
        adjacency.add_edge(u, v)
        ids = set(edge.get("sources") or [])
        corroborated += len(ids) >= 2
        chunks[u].update(ids)
        chunks[v].update(ids)
    sizes = {u: len(part) for part in nx.connected_components(adjacency) for u in part}
    candidates = []
    for a, b, score in candidate_pairs(nodes):
        u, v = a["id"], b["id"]
        close = adjacency.has_edge(u, v) or bool(
            adjacency[u].keys() & adjacency[v].keys()
        )
        pair = [
            {k: n.get(k) for k in ("name", "family", "description")} for n in (a, b)
        ]
        candidates.append(
            {
                "pair": pair,
                "cosine": score,
                "duplicate": judge(pair),
                "within_two": close,
            }
        )
    duplicates = [c for c in candidates if c["duplicate"]]
    return {
        "nodes": len(nodes),
        "edges": len(edges),
        "duplicate_pairs_per_100": 100 * len(duplicates) / len(nodes),
        "unconnected_duplicates": sum(not c["within_two"] for c in duplicates),
        "isolated": nx.number_of_isolates(adjacency),
        "tiny_component_facts": sum(sizes[e["tail"]] <= 2 for e in edges),
        "largest_component_share": max(sizes.values()) / len(nodes),
        "edges_per_node": len(edges) / len(nodes),
        "edges_per_unit": len(edges) / 40,
        "corroborated_share": corroborated / len(edges),
        "cross_chunk_link_rate": sum(len(c) > 1 for c in chunks.values()) / len(nodes),
        "triples": sorted(triples),
        "spot_check": candidates,
    }


def merge_metrics(ledger, judge):
    if not ledger:
        raise ValueError("Missing batch merge ledger")
    clusters = defaultdict(list)
    tiers = Counter()
    for entry in ledger:
        clusters[entry["canonical"]].append(
            {"name": entry["surface"], "type": entry["type"]}
        )
        tiers[entry["method"]] += 1
    # Sample merged clusters, never inflate precision by counting singleton nodes.
    pool = sorted(
        (
            sorted(c, key=lambda x: (x["type"], x["name"]))
            for c in clusters.values()
            if len(c) > 1
        ),
        key=str,
    )
    sample = random.Random(23).sample(pool, min(50, len(pool)))
    checks = [{"cluster": c, "same_entity": judge(c)} for c in sample]
    return {
        "merged_clusters": len(pool),
        "false_merge_sample": checks,
        "merge_precision": sum(item["same_entity"] for item in checks) / len(checks)
        if checks
        else None,
        "tier_counts": dict(tiers),
        "tier_mix": {k: v / len(ledger) for k, v in tiers.items()},
    }


def cost_metrics(costs):
    stages = defaultdict(Counter)
    for cost in costs:
        for name, values in cost.get("stages", {}).items():
            for field in ("latency_ms", "input_tokens", "output_tokens", "calls"):
                stages[name][field] += values.get(field) or 0
    llm = sum(
        (v for k, v in stages.items() if k not in {"embed", "index_rebuild"}), Counter()
    )
    return {
        "stages": dict(stages),
        "metered_llm_calls": llm["calls"],
        "metered_llm_tokens": llm["input_tokens"] + llm["output_tokens"],
        "missing_costs": sum(not c.get("stages") for c in costs),
    }


def compare(results):
    """Apply pre-declared gates; missing evidence never counts as a pass."""
    reference = {tuple(t) for t in results["S"]["triples"]}
    for row in results.values():
        actual = {tuple(t) for t in row["triples"]}
        row["jaccard_vs_s"] = len(actual & reference) / len(actual | reference)
    controls = [results[a] for a in ("A1", "A2")]
    baselines = [*controls, results["S"]]
    for name in ("B1", "B2", "B4"):
        row = results[name]
        row["throughput_gain_pct"] = 100 * (
            row["units_per_hour"] / max(c["units_per_hour"] for c in controls) - 1
        )
        row["gates"] = {
            "gold": row["gold_rate"] >= max(c["gold_rate"] for c in controls),
            "duplicates": all(
                row[k] <= min(c[k] for c in baselines)
                for k in ("duplicate_pairs_per_100", "unconnected_duplicates")
            ),
            "connectivity": all(
                row[k] >= min(c[k] for c in controls)
                for k in ("largest_component_share", "cross_chunk_link_rate")
            )
            and all(
                row[k] <= max(c[k] for c in controls)
                for k in ("isolated", "tiny_component_facts")
            ),
            "precision": len(row["false_merge_sample"]) == 50
            and row["merge_precision"] >= 0.98,
            "throughput": row["throughput_gain_pct"] > 0,
        }
    return all(
        all(row.get("gates", {}).values())
        and not row["missing_costs"]
        and not any(g["degraded"] for g in row["gold"])
        and set(row["statuses"]) == {"completed"}
        for row in results.values()
    )

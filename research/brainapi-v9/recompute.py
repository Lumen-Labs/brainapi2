"""Recompute v9 results from the public paired CSV, with no external packages.

Run python3 recompute.py [data/scores.csv]. The JSON output includes all
standalone arm totals. Shared drafts are charged to each arm independently.
The table cannot establish artifact identity, model call counts, or usage
omitted from a row. Include all metered retries in each affected row.
"""

import argparse
import csv
import json
import random
from dataclasses import dataclass, replace
from itertools import combinations
from pathlib import Path
from statistics import mean

ARMS = "ABCDEFGHIJKL"
CHECKS = {"frontend": 13, "presentation": 5, "research": 5}
CASES = {domain[0].upper() + str(number): domain for domain in CHECKS for number in range(11, 17)}
LIMIT = 120_000
TOKENS = ("input", "cached", "output", "total", "fresh")
FIELDS = (
    "id",
    "domain",
    "arm",
    "workflow",
    "score",
    "judge1",
    "judge2",
    "passed",
    "checks",
    *TOKENS,
)


@dataclass(frozen=True)
class Observation:
    workflow: str
    score: float
    judge1: float
    judge2: float
    passed: bool
    checks: int
    input: int
    cached: int
    output: int
    total: int
    fresh: int

    @classmethod
    def parse(cls, row):
        """Check arithmetic before pooling any observations."""
        if row["passed"] not in ("True", "False", "1", "0"):
            raise ValueError("invalid pass flag")
        item = cls(
            row["workflow"].strip(),
            float(row["score"]),
            float(row["judge1"]),
            float(row["judge2"]),
            row["passed"] in ("True", "1"),
            int(row["checks"]),
            **{name: int(row[name]) for name in TOKENS},
        )
        for rating in (item.judge1, item.judge2):
            if not (1 <= rating <= 10 and (2 * rating).is_integer()):
                raise ValueError("invalid half-point rating")
        if item.score != (item.judge1 + item.judge2) / 2:
            raise ValueError("score differs from mean judge rating")
        n = CHECKS[row["domain"]]
        if not 0 <= item.checks <= n or item.passed != (item.checks == n):
            raise ValueError("inconsistent mechanical checks")
        if not (0 <= item.cached <= item.input and item.output >= 0 and item.total > 0):
            raise ValueError("invalid token counts")
        if item.total != item.input + item.output or item.fresh != item.total - item.cached:
            raise ValueError("inconsistent gross or uncached tokens")
        return item


def load(path):
    """Require one complete block per brief, irrespective of CSV order."""
    table = {case: {} for case in CASES}
    names = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames or []
        if set(FIELDS) - set(columns) or len(columns) != len(set(columns)):
            raise ValueError("missing or duplicate columns")
        for row in reader:
            case, arm = row["id"], row["arm"]
            if None in row or any(row[key] is None for key in FIELDS):
                raise ValueError(f"line {reader.line_num}: incomplete or shifted row")
            if case not in CASES or row["domain"] != CASES[case]:
                raise ValueError(f"unexpected brief or domain for {case}")
            if len(arm) != 1 or arm not in ARMS or arm in table[case]:
                raise ValueError(f"unexpected or duplicate arm {case} {arm}")
            try:
                entry = Observation.parse(row)
            except ValueError as exc:
                raise ValueError(f"{case} {arm}: {exc}") from exc
            if not entry.workflow or names.setdefault(arm, entry.workflow) != entry.workflow:
                raise ValueError(f"inconsistent workflow label for {arm}")
            table[case][arm] = entry
    for case, block in table.items():
        if set(block) != set(ARMS):
            raise ValueError(f"incomplete block {case}")
        for arm in "JKL":
            for key in TOKENS:
                if getattr(block[arm], key) < getattr(block["I"], key):
                    raise ValueError(f"{case} {arm}: missing shared draft {key}")
            if block[arm].total == block["I"].total and block[arm] != replace(
                block["I"], workflow=block[arm].workflow
            ):
                raise ValueError(f"{case} {arm}: changed outcome with zero model cost")
    return table


def summarize(blocks, arm):
    rows = [block[arm] for block in blocks]
    return {
        "workflow": rows[0].workflow,
        "n": len(rows),
        "average": mean(row.score for row in rows),
        "judge1": mean(row.judge1 for row in rows),
        "judge2": mean(row.judge2 for row in rows),
        "passes": sum(row.passed for row in rows),
        "checks": sum(row.checks for row in rows),
        **{key: sum(getattr(row, key) for row in rows) for key in TOKENS},
    }


def paired(table):
    """Resample complete K−L pairs within domains in frozen brief order."""
    groups = {domain: [] for domain in CHECKS}
    for case, domain in CASES.items():
        block = table[case]
        groups[domain].append(block["K"].score - block["L"].score)
    differences = [value for group in groups.values() for value in group]
    rng = random.Random(921867)
    draws = sorted(
        sum(sum(rng.choices(group, k=len(group))) for group in groups.values()) / len(differences)
        for _ in range(20_000)
    )
    return {
        "mean": mean(differences),
        "lo": draws[500],
        "hi": draws[19_499],
        "wins": sum(x > 0 for x in differences),
        "ties": differences.count(0),
        "losses": sum(x < 0 for x in differences),
        **{
            key: mean(getattr(b["K"], key) - getattr(b["L"], key) for b in table.values())
            for key in ("judge1", "judge2", "total", "fresh")
        },
    }


def affordable(blocks):
    """Enumerate all largest L subsets affordable with K's post-draft tokens.

    Every other brief keeps I. Costs are nonnegative, so sorting by cost finds
    the maximum attainable count even when some reviews have zero cost. Each
    distinct subset of that size fitting the budget gets equal weight.
    """
    base = sum(b["I"].score for b in blocks)
    budget = sum(b["K"].total - b["I"].total for b in blocks)
    options = [(b["L"].total - b["I"].total, b["L"].score - b["I"].score) for b in blocks]
    count = spent = 0
    for cost, _ in sorted(options):
        if spent + cost > budget:
            break
        count += 1
        spent += cost
    scores = []
    for subset in combinations(options, count):
        if sum(cost for cost, _ in subset) <= budget:
            scores.append((base + sum(delta for _, delta in subset)) / len(blocks))
    return {
        "incremental_budget": budget,
        "max_editor_runs": count,
        "subsets": len(scores),
        "best": max(scores),
        "worst": min(scores),
        "uniform_mean": mean(scores),
    }


def analyze(table):
    summaries = {}
    for group in ("all", *CHECKS):
        blocks = [b for case, b in table.items() if group in ("all", CASES[case])]
        summaries[group] = {arm: summarize(blocks, arm) for arm in ARMS}
    overages = [
        {"id": case, "arm": arm, "total": block[arm].total}
        for case, block in table.items()
        for arm in "KL"
        if block[arm].total > LIMIT
    ]
    effect = paired(table)
    totals = summaries["all"]
    superior = (
        not overages
        and effect["lo"] > 0
        and effect["judge1"] > 0
        and effect["judge2"] > 0
        and totals["K"]["passes"] >= totals["L"]["passes"]
    )
    return {
        "budget": {"limit_per_brief": LIMIT, "overages": overages},
        "K_minus_L": effect,
        "superiority_criteria_met": superior,
        "editor_allocation_sensitivity": affordable(list(table.values())),
        "methods": summaries,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "scores", type=Path, nargs="?", default=Path(__file__).parent / "data" / "scores.csv"
    )
    args = parser.parse_args()
    try:
        report = analyze(load(args.scores))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))
    if report["budget"]["overages"]:
        raise SystemExit("Budget parity failed. See the listed overages.")


if __name__ == "__main__":
    main()

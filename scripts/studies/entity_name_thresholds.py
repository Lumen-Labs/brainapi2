"""Measure the name and label matching settings used by src/utils/nlp/names.py.

Run from the repository root:

    python scripts/studies/entity_name_thresholds.py

The sweep reads labelled name pairs, chooses a name weight and a threshold on the
dev half, and reports the held-out half. It runs offline and changes no defaults.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# pylint: disable=wrong-import-position
from src.utils.nlp.names import labels_similarity, levenshtein_similarity

STUDY_DIR = Path(__file__).resolve().parent
DEFAULT_PAIRS = STUDY_DIR / "data" / "entity_name_pairs.jsonl"
DEFAULT_OUTPUT = STUDY_DIR / "entity_name_thresholds_results.md"
DEFAULT_SEED = 240

CURRENT_SETTINGS = (0.6, 0.75)
NAME_WEIGHTS = [step / 10 for step in range(11)]
THRESHOLDS = [step / 100 for step in range(50, 100, 5)]

FIELD_TYPES = {
    "name_a": str,
    "name_b": str,
    "labels_a": list,
    "labels_b": list,
    "same_entity": bool,
    "category": str,
}


@dataclass(frozen=True)
class Metrics:
    """Counts of right and wrong answers, and the scores built from them."""

    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    @property
    def total(self) -> int:
        """Number of pairs counted."""
        return self.tp + self.fp + self.fn + self.tn

    @property
    def precision(self) -> float | None:
        """Of the pairs accepted as the same entity, the share that really are."""
        accepted = self.tp + self.fp
        return self.tp / accepted if accepted else None

    @property
    def recall(self) -> float | None:
        """Of the pairs that really are the same entity, the share accepted."""
        same = self.tp + self.fn
        return self.tp / same if same else None

    @property
    def f1(self) -> float | None:
        """Harmonic mean of precision and recall."""
        if not self.tp + self.fn:
            return None
        return 2 * self.tp / (2 * self.tp + self.fp + self.fn)


def load_pairs(path: Path) -> list[dict]:
    """Read the JSONL file and reject malformed or repeated pairs."""
    pairs = []
    seen = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        pair = json.loads(line)
        for field, expected in FIELD_TYPES.items():
            if not isinstance(pair.get(field), expected):
                raise ValueError(f"line {number}: {field} must be {expected.__name__}")
        key = frozenset(
            (pair[f"name_{side}"], tuple(sorted(pair[f"labels_{side}"])))
            for side in "ab"
        )
        if key in seen:
            raise ValueError(f"line {number}: repeated pair")
        seen.add(key)
        pairs.append(pair)
    return pairs


def split_pairs(pairs: list[dict], seed: int) -> tuple[list[dict], list[dict]]:
    """Split every category in half, so dev and held-out have the same mix."""
    by_category = defaultdict(list)
    for pair in pairs:
        by_category[pair["category"]].append(pair)
    rng = random.Random(seed)
    dev, held_out = [], []
    for category in sorted(by_category):
        group = by_category[category]
        rng.shuffle(group)
        middle = len(group) // 2
        dev.extend(group[:middle])
        held_out.extend(group[middle:])
    return dev, held_out


def combined_score(pair: dict, name_weight: float) -> float:
    """Score one pair the way find_most_similar_names does, for any name weight."""
    name_score = levenshtein_similarity(pair["name_a"], pair["name_b"])
    label_score = labels_similarity(pair["labels_a"], pair["labels_b"])
    label_weight = round(1 - name_weight, 1)
    return (name_score * name_weight) + (label_score * label_weight)


def evaluate(pairs: list[dict], name_weight: float, threshold: float) -> Metrics:
    """Count right and wrong answers for one name weight and threshold."""
    counts = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for pair in pairs:
        # names.py accepts only scores strictly above the threshold.
        accepted = combined_score(pair, name_weight) > threshold
        if pair["same_entity"]:
            counts["tp" if accepted else "fn"] += 1
        else:
            counts["fp" if accepted else "tn"] += 1
    return Metrics(**counts)


def accept_everything(pairs: list[dict]) -> Metrics:
    """Baseline that calls every pair the same entity, to put F1 in context."""
    same = sum(pair["same_entity"] for pair in pairs)
    return Metrics(tp=same, fp=len(pairs) - same)


def evaluate_by_category(
    pairs: list[dict], name_weight: float, threshold: float
) -> dict[str, Metrics]:
    """Evaluate each category separately."""
    by_category = defaultdict(list)
    for pair in pairs:
        by_category[pair["category"]].append(pair)
    return {
        category: evaluate(group, name_weight, threshold)
        for category, group in sorted(by_category.items())
    }


def sweep(pairs: list[dict]) -> dict[tuple[float, float], Metrics]:
    """Evaluate every combination of name weight and threshold."""
    return {
        (weight, threshold): evaluate(pairs, weight, threshold)
        for weight in NAME_WEIGHTS
        for threshold in THRESHOLDS
    }


def choose_best(results: dict[tuple[float, float], Metrics]) -> tuple[float, float]:
    """Pick the highest F1. Break ties by precision, then closeness to current."""

    def rank(settings):
        metrics = results[settings]
        distance = sum(abs(a - b) for a, b in zip(settings, CURRENT_SETTINGS))
        return (metrics.f1 or 0, metrics.precision or 0, -round(distance, 2))

    return max(results, key=rank)


def find_errors(pairs: list[dict], name_weight: float, threshold: float) -> list[dict]:
    """Return the pairs that the given settings answer wrongly."""
    return [
        pair
        for pair in pairs
        if (combined_score(pair, name_weight) > threshold) != pair["same_entity"]
    ]


def _number(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _cells(metrics: Metrics) -> str:
    scores = (metrics.precision, metrics.recall, metrics.f1)
    counts = (metrics.total, metrics.tp, metrics.fp, metrics.fn, metrics.tn)
    return " | ".join([*map(_number, scores), *map(str, counts)])


def _table(first_column: str, rows: list[tuple[str, Metrics]]) -> list[str]:
    return [
        f"| {first_column} | Precision | Recall | F1 | Pairs | TP | FP | FN | TN |",
        "|---|---|---|---|---|---|---|---|---|",
        *(f"| {name} | {_cells(metrics)} |" for name, metrics in rows),
        "",
    ]


def _describe(settings: tuple[float, float]) -> str:
    weight, threshold = settings
    return f"name {weight:.1f}, labels {1 - weight:.1f}, threshold {threshold:.2f}"


def _category_section(title: str, pairs: list[dict], settings) -> list[str]:
    rows = list(evaluate_by_category(pairs, *settings).items())
    rows.append(("**overall**", evaluate(pairs, *settings)))
    return [f"### {title}: {_describe(settings)}", "", *_table("Category", rows)]


def _error_section(title: str, pairs: list[dict], settings) -> list[str]:
    lines = [
        f"### {title}: {_describe(settings)}",
        "",
        "| Category | Name A | Name B | Score | Same entity? |",
        "|---|---|---|---|---|",
    ]
    for pair in sorted(
        find_errors(pairs, *settings), key=lambda p: (p["category"], p["name_a"])
    ):
        lines.append(
            f"| {pair['category']} | {pair['name_a']} | {pair['name_b']} "
            f"| {combined_score(pair, settings[0]):.3f} "
            f"| {'yes' if pair['same_entity'] else 'no'} |"
        )
    return [*lines, ""]


def build_report(pairs: list[dict], seed: int) -> str:
    """Choose settings on dev, then report the held-out half as Markdown."""
    dev, held_out = split_pairs(pairs, seed)
    grid = sweep(dev)
    best = choose_best(grid)
    lines = [
        "# Entity name threshold results",
        "",
        "Generated by `python scripts/studies/entity_name_thresholds.py`. "
        "Do not edit by hand.",
        "",
        f"- Seed: {seed}",
        f"- Pairs: {len(pairs)} ({len(dev)} dev, {len(held_out)} held-out)",
        f"- Current settings: {_describe(CURRENT_SETTINGS)}",
        f"- Best settings on dev: {_describe(best)}",
        "",
        "## Overall",
        "",
        *_table(
            "Split and settings",
            [
                ("dev, current", grid[CURRENT_SETTINGS]),
                ("dev, best", grid[best]),
                ("dev, accept every pair", accept_everything(dev)),
                ("held-out, current", evaluate(held_out, *CURRENT_SETTINGS)),
                ("held-out, best on dev", evaluate(held_out, *best)),
                ("held-out, accept every pair", accept_everything(held_out)),
            ],
        ),
        "## Held-out by category",
        "",
        "`n/a` means the score is undefined: the category has no same-entity pairs, "
        "or no pair was accepted.",
        "",
        *_category_section("Current", held_out, CURRENT_SETTINGS),
        *_category_section("Best on dev", held_out, best),
        "## Held-out errors",
        "",
        *_error_section("Current", held_out, CURRENT_SETTINGS),
        *_error_section("Best on dev", held_out, best),
        "## Full sweep on dev",
        "",
        *_table(
            "Name weight, threshold",
            [
                (
                    f"{weight:.1f}, {threshold:.2f}"
                    + (" (current)" if (weight, threshold) == CURRENT_SETTINGS else "")
                    + (" (best)" if (weight, threshold) == best else ""),
                    metrics,
                )
                for (weight, threshold), metrics in grid.items()
            ],
        ),
        "## Dev sweep by category",
        "",
    ]
    for category in sorted({pair["category"] for pair in dev}):
        group = [pair for pair in dev if pair["category"] == category]
        rows = [(f"{w:.1f}, {t:.2f}", metrics) for (w, t), metrics in sweep(group).items()]
        lines += [
            f"<details><summary>{category}</summary>",
            "",
            *_table("Name weight, threshold", rows),
            "</details>",
            "",
        ]
    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    """Run the study and write the Markdown results."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pairs", type=Path, default=DEFAULT_PAIRS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    report = build_report(load_pairs(args.pairs), args.seed)
    args.output.write_text(report, encoding="utf-8", newline="\n")
    print(report.split("## Held-out by category", maxsplit=1)[0].rstrip())
    print(f"\nFull results: {args.output}")


if __name__ == "__main__":
    main()

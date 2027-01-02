"""Offline v9 public analysis tests on a synthetic paired panel."""

import csv
import io
import unittest
from unittest.mock import patch

import recompute as analysis


def synthetic():
    for case, domain in analysis.CASES.items():
        for arm in analysis.ARMS:
            yield {
                "id": case,
                "domain": domain,
                "arm": arm,
                "workflow": f"Method {arm}",
                "score": 8,
                "judge1": 8,
                "judge2": 8,
                "checks": analysis.CHECKS[domain],
                "passed": True,
                "input": 100,
                "output": 20,
                "cached": 75,
                "total": 120,
                "fresh": 45,
            }


def panel(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=analysis.FIELDS)
    writer.writeheader()
    writer.writerows(reversed(rows))
    stream.seek(0)
    with patch.object(analysis.Path, "open", return_value=stream):
        return analysis.load("synthetic.csv")


def edit(row, extra_tokens, score):
    for key in ("input", "total", "fresh"):
        row[key] += extra_tokens
    row.update(score=score, judge1=score, judge2=score)


class RecomputeTests(unittest.TestCase):
    def test_stratified_interval_and_budgets(self):
        rows = list(synthetic())
        for row in rows:
            if row["arm"] == "K":
                edit(row, 100, 8.5 if row["domain"] == "research" else 9)
        report = analysis.analyze(panel(rows))
        effect = report["K_minus_L"]
        self.assertEqual((effect["mean"], effect["lo"], effect["hi"]), (5 / 6,) * 3)
        self.assertEqual(report["methods"]["all"]["K"]["total"], 18 * 220)
        self.assertTrue(report["superiority_criteria_met"])
        target = next(row for row in rows if row["arm"] == "K")
        edit(target, analysis.LIMIT - 220, 9)
        self.assertFalse(analysis.analyze(panel(rows))["budget"]["overages"])
        edit(target, 1, 9)
        over = analysis.analyze(panel(rows))
        self.assertFalse(over["superiority_criteria_met"])
        self.assertEqual(len(over["budget"]["overages"]), 1)

    def test_exact_affordable_subsets(self):
        rows = list(synthetic())
        blocks = panel(rows)
        ids = list(blocks)[:3]
        for case, cost, score in zip(ids, (2, 3, 4), (7, 9, 10)):
            row = next(r for r in rows if r["id"] == case and r["arm"] == "L")
            edit(row, cost, score)
        edit(next(r for r in rows if r["arm"] == "K"), 6, 8)
        updated = panel(rows)
        result = analysis.affordable([updated[case] for case in ids])
        self.assertEqual((result["max_editor_runs"], result["subsets"]), (2, 2))
        self.assertEqual(result["worst"], 8)
        self.assertEqual(result["best"], 25 / 3)
        self.assertAlmostEqual(result["uniform_mean"], 49 / 6)

    def test_no_affordable_editor(self):
        rows = list(synthetic())
        for row in rows:
            if row["arm"] == "L":
                edit(row, 10, 9)
        result = analysis.affordable(list(panel(rows).values()))
        self.assertEqual((result["max_editor_runs"], result["subsets"]), (0, 1))
        self.assertEqual(result["uniform_mean"], 8)

    def test_invalid_panel(self):
        rows = list(synthetic())
        for invalid in (rows[:-1], rows + [rows[0]]):
            with self.assertRaises(ValueError):
                panel(invalid)
        for key, value in (
            ("domain", "bad"),
            ("score", 10),
            ("judge2", 7.25),
            ("passed", False),
            ("fresh", 0),
            ("total", 101),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                panel([dict(rows[0], **{key: value}), *rows[1:]])


if __name__ == "__main__":
    unittest.main()

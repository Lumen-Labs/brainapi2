import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS = ROOT / "benchmarks"
REPORTS_PATH = BENCHMARKS / "REPORTS.json"
if str(BENCHMARKS) not in sys.path:
    sys.path.insert(0, str(BENCHMARKS))

LOCOMO_HEADLINE_RUN = "locomo-compose-sota-conv26-v4d"
BEAM_HEADLINE_RUN = "beam-1m-1-product-v3c-compose"
LOCOMO_CAVEAT = (
    "Narrow internal run, not a full-benchmark result: "
    "one conversation (conv-26), 152 questions."
)
BEAM_CAVEAT = (
    "Narrow internal run, not a full-benchmark result: "
    "one chat (1M/1), 20 questions."
)


def _locomo_report(run_id: str, accuracy: float = 0.9, n: int = 152) -> dict:
    return {
        "status": "ok",
        "manifest": {
            "run_id": run_id,
            "samples": ["conv-26"],
            "bench_profile": "sota",
        },
        "metrics": {
            "headline_judge_accuracy": accuracy,
            "n_non_adversarial": n,
            "answerable_rate": 0.94,
        },
    }


def _beam_report(run_id: str, score: float = 0.7, n: int = 20) -> dict:
    return {
        "status": "ok",
        "manifest": {
            "run_id": run_id,
            "samples": ["1M/1"],
            "size": "1M",
            "bench_profile": "product",
        },
        "metrics": {
            "headline_score": score,
            "n_questions": n,
            "per_ability": {},
        },
    }


class ReportsLedgerTests(unittest.TestCase):
    def test_headline_runs_keep_scores_and_carry_caveat(self):
        data = json.loads(REPORTS_PATH.read_text(encoding="utf-8"))
        locomo = next(
            row
            for row in data["benchmarks"]["locomo"]["leaderboard"]
            if row["run_id"] == LOCOMO_HEADLINE_RUN
        )
        beam = next(
            row
            for row in data["benchmarks"]["beam"]["leaderboard"]
            if row["run_id"] == BEAM_HEADLINE_RUN
        )
        self.assertEqual(locomo["headline_judge_accuracy_pct"], 95.39)
        self.assertEqual(locomo["n_non_adversarial"], 152)
        self.assertEqual(locomo["scope"], "conv-26")
        self.assertEqual(locomo["samples"], ["conv-26"])
        self.assertEqual(locomo["caveat"], LOCOMO_CAVEAT)
        self.assertEqual(beam["headline_score_pct"], 78.97)
        self.assertEqual(beam["n_questions"], 20)
        self.assertEqual(beam["scope"], "1M/1")
        self.assertEqual(beam["samples"], ["1M/1"])
        self.assertEqual(beam["caveat"], BEAM_CAVEAT)

    def test_locomo_public_entry_keeps_caveat(self):
        from locomo.report import _public_leaderboard_entry

        row = {
            "run_id": LOCOMO_HEADLINE_RUN,
            "headline_judge_accuracy": 0.9539473684210527,
            "caveat": LOCOMO_CAVEAT,
            "internal_only": "drop-me",
        }
        public = _public_leaderboard_entry(row)
        self.assertEqual(public["caveat"], LOCOMO_CAVEAT)
        self.assertNotIn("internal_only", public)

    def test_beam_public_entry_keeps_caveat(self):
        from beam.report import _public_leaderboard_entry

        row = {
            "run_id": BEAM_HEADLINE_RUN,
            "headline_score": 0.7897396010333467,
            "caveat": BEAM_CAVEAT,
            "internal_only": "drop-me",
        }
        public = _public_leaderboard_entry(row)
        self.assertEqual(public["caveat"], BEAM_CAVEAT)
        self.assertNotIn("internal_only", public)

    def test_locomo_normalize_leaves_other_suite_rows_intact(self):
        from locomo.report import _normalize_reports_ledger

        beam_row = {
            "run_id": BEAM_HEADLINE_RUN,
            "headline_score": 0.7897396010333467,
            "headline_score_pct": 78.97,
            "n_questions": 20,
            "caveat": BEAM_CAVEAT,
        }
        locomo_row = {
            "run_id": LOCOMO_HEADLINE_RUN,
            "headline_judge_accuracy": 0.9539473684210527,
            "caveat": LOCOMO_CAVEAT,
        }
        normalized = _normalize_reports_ledger(
            {
                "schema_version": 2,
                "benchmarks": {
                    "locomo": {"name": "LoCoMo", "leaderboard": [locomo_row]},
                    "beam": {"name": "BEAM", "leaderboard": [beam_row]},
                },
            }
        )
        self.assertEqual(
            normalized["benchmarks"]["locomo"]["leaderboard"][0]["caveat"],
            LOCOMO_CAVEAT,
        )
        kept_beam = normalized["benchmarks"]["beam"]["leaderboard"][0]
        self.assertEqual(kept_beam["headline_score_pct"], 78.97)
        self.assertEqual(kept_beam["n_questions"], 20)
        self.assertEqual(kept_beam["caveat"], BEAM_CAVEAT)

    def test_longmemeval_normalize_leaves_other_suite_rows_intact(self):
        from longmemeval.report import _normalize_reports_ledger

        locomo_row = {
            "run_id": LOCOMO_HEADLINE_RUN,
            "headline_judge_accuracy_pct": 95.39,
            "caveat": LOCOMO_CAVEAT,
        }
        beam_row = {
            "run_id": BEAM_HEADLINE_RUN,
            "headline_score_pct": 78.97,
            "n_questions": 20,
            "caveat": BEAM_CAVEAT,
        }
        normalized = _normalize_reports_ledger(
            {
                "schema_version": 2,
                "benchmarks": {
                    "longmemeval": {"name": "LongMemEval", "leaderboard": []},
                    "locomo": {"name": "LoCoMo", "leaderboard": [locomo_row]},
                    "beam": {"name": "BEAM", "leaderboard": [beam_row]},
                },
            }
        )
        self.assertEqual(
            normalized["benchmarks"]["locomo"]["leaderboard"][0]["caveat"],
            LOCOMO_CAVEAT,
        )
        self.assertEqual(
            normalized["benchmarks"]["beam"]["leaderboard"][0]["n_questions"],
            20,
        )
        self.assertEqual(
            normalized["benchmarks"]["beam"]["leaderboard"][0]["caveat"],
            BEAM_CAVEAT,
        )

    def test_locomo_upsert_retains_existing_caveat(self):
        from locomo.report import update_reports_json

        ledger = {
            "schema_version": 2,
            "benchmarks": {
                "locomo": {
                    "name": "LoCoMo",
                    "leaderboard": [
                        {
                            "run_id": LOCOMO_HEADLINE_RUN,
                            "headline_judge_accuracy": 0.5,
                            "caveat": LOCOMO_CAVEAT,
                        }
                    ],
                },
                "beam": {
                    "name": "BEAM",
                    "leaderboard": [
                        {
                            "run_id": BEAM_HEADLINE_RUN,
                            "headline_score": 0.7897396010333467,
                            "n_questions": 20,
                            "caveat": BEAM_CAVEAT,
                        }
                    ],
                },
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "REPORTS.json"
            path.write_text(json.dumps(ledger), encoding="utf-8")
            with patch("locomo.report.REPORTS_PATH", path):
                update_reports_json(_locomo_report(LOCOMO_HEADLINE_RUN, 0.9539473684210527))
            after = json.loads(path.read_text(encoding="utf-8"))
            row = after["benchmarks"]["locomo"]["leaderboard"][0]
            self.assertEqual(row["run_id"], LOCOMO_HEADLINE_RUN)
            self.assertAlmostEqual(row["headline_judge_accuracy"], 0.9539473684210527)
            self.assertEqual(row["caveat"], LOCOMO_CAVEAT)
            beam = after["benchmarks"]["beam"]["leaderboard"][0]
            self.assertEqual(beam["headline_score"], 0.7897396010333467)
            self.assertEqual(beam["caveat"], BEAM_CAVEAT)

    def test_beam_upsert_retains_existing_caveat(self):
        from beam.report import update_reports_json

        ledger = {
            "schema_version": 2,
            "benchmarks": {
                "beam": {
                    "name": "BEAM",
                    "leaderboard": [
                        {
                            "run_id": BEAM_HEADLINE_RUN,
                            "headline_score": 0.1,
                            "n_questions": 20,
                            "caveat": BEAM_CAVEAT,
                        }
                    ],
                },
                "locomo": {
                    "name": "LoCoMo",
                    "leaderboard": [
                        {
                            "run_id": LOCOMO_HEADLINE_RUN,
                            "headline_judge_accuracy_pct": 95.39,
                            "caveat": LOCOMO_CAVEAT,
                        }
                    ],
                },
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "REPORTS.json"
            path.write_text(json.dumps(ledger), encoding="utf-8")
            with patch("beam.report.REPORTS_PATH", path):
                update_reports_json(_beam_report(BEAM_HEADLINE_RUN, 0.7897396010333467))
            after = json.loads(path.read_text(encoding="utf-8"))
            row = after["benchmarks"]["beam"]["leaderboard"][0]
            self.assertEqual(row["run_id"], BEAM_HEADLINE_RUN)
            self.assertAlmostEqual(row["headline_score"], 0.7897396010333467)
            self.assertEqual(row["caveat"], BEAM_CAVEAT)
            locomo = after["benchmarks"]["locomo"]["leaderboard"][0]
            self.assertEqual(locomo["headline_judge_accuracy_pct"], 95.39)
            self.assertEqual(locomo["caveat"], LOCOMO_CAVEAT)


if __name__ == "__main__":
    unittest.main()

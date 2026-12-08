from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from evals.config import Settings
from evals.evaluate import evaluate
from evals.report import write_report


class SmokeRunTests(unittest.TestCase):
    def test_hybrid_smoke_all_use_cases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = Settings.load()
            settings.runs_dir = Path(tmp)
            settings.scale = "local/small-scale"
            report = evaluate(
                settings,
                use_cases=[
                    "versioned_rules",
                    "policy_conflicts",
                    "expert_knowhow",
                    "decision_precedent",
                ],
                split="smoke",
                systems=["hybrid"],
                run_id="ci-smoke",
                answerer="extractive",
                tune=True,
                smoke=True,
                use_judge=False,
                skip_enrichment=True,
            )
            self.assertEqual(report["scale"], "local/small-scale")
            self.assertFalse(report["brainapi_attempted"])
            self.assertEqual(len(report["use_cases"]), 4)
            self.assertEqual(report.get("baseline_tier"), "smoke_hash")
            self.assertEqual(report.get("llm_model"), settings.llm_model)
            self.assertTrue(report.get("brainapi_skip_enrichment"))
            self.assertEqual(
                (report.get("brainapi_llm_preflight") or {}).get("mode"),
                "brainapi_not_attempted",
            )
            for use in report["use_cases"]:
                hybrid = use["systems"]["hybrid+metadata"]
                self.assertIn("metrics", hybrid)
                self.assertGreater(hybrid["metrics"]["n"], 0)
                self.assertLessEqual(use["n_docs"], 20)
                self.assertIsNone(use["systems"].get("brainapi"))
                ingest_cfg = (hybrid.get("ingest") or {}).get("config") or {}
                self.assertEqual(ingest_cfg.get("dense"), "hash")
                self.assertEqual(ingest_cfg.get("reranker"), "lexical")
                if use["use_case"] == "versioned_rules":
                    self.assertGreater(hybrid["metrics"]["accuracy"] or 0, 0.0)
            md = write_report(report, Path(tmp) / "ci-smoke")
            self.assertTrue(md.exists())
            json_path = Path(tmp) / "ci-smoke" / "report.json"
            self.assertTrue(json_path.exists())
            saved = json_path.read_text(encoding="utf-8")
            self.assertIn('"llm_model"', saved)

    def test_split_smoke_is_hash_tier_without_smoke_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = Settings.load()
            settings.runs_dir = Path(tmp)
            settings.scale = "local/small-scale"
            report = evaluate(
                settings,
                use_cases=["decision_precedent"],
                split="smoke",
                systems=["hybrid"],
                run_id="ci-smoke-tier",
                answerer="extractive",
                tune=False,
                smoke=False,
                use_judge=False,
                skip_enrichment=True,
            )
            self.assertEqual(report.get("baseline_tier"), "smoke_hash")

    def test_missing_token_skips_brainapi(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = Settings.load()
            settings.runs_dir = Path(tmp)
            settings.brainpat_token = ""
            os.environ.pop("BRAINPAT_TOKEN", None)
            report = evaluate(
                settings,
                use_cases=["expert_knowhow"],
                split="smoke",
                systems=["hybrid", "brainapi"],
                run_id="ci-skip",
                answerer="extractive",
                tune=False,
                smoke=True,
                use_judge=False,
                skip_enrichment=True,
            )
            self.assertFalse(report["brainapi_attempted"])
            self.assertIn("hybrid+metadata", report["use_cases"][0]["systems"])

    def test_all_offline_arms_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = Settings.load()
            settings.runs_dir = Path(tmp)
            settings.scale = "local/small-scale"
            settings.brainpat_token = ""
            report = evaluate(
                settings,
                use_cases=[
                    "versioned_rules",
                    "policy_conflicts",
                    "expert_knowhow",
                    "decision_precedent",
                ],
                split="smoke",
                systems=[
                    "hybrid",
                    "hybrid_undated",
                    "rawlog",
                    "brainapi",
                    "brainapi_undated",
                ],
                run_id="ci-all-arms",
                answerer="extractive",
                tune=False,
                smoke=True,
                use_judge=False,
                skip_enrichment=True,
            )
            self.assertFalse(report["brainapi_attempted"])
            self.assertEqual(
                report.get("public_reporting", {}).get("decision_precedent"), False
            )
            for use in report["use_cases"]:
                systems = use["systems"]
                self.assertIn("hybrid+metadata", systems)
                self.assertIn("hybrid_undated", systems)
                self.assertIn("rawlog", systems)
                self.assertNotIn("brainapi", systems)
                self.assertNotIn("brainapi_undated", systems)
                for name in ("hybrid+metadata", "hybrid_undated", "rawlog"):
                    self.assertGreater(systems[name]["metrics"]["n"], 0)
                    self.assertTrue(
                        systems[name].get("as_of_mode")
                        or (systems[name].get("capabilities") or {}).get("as_of_mode")
                    )
                if use["use_case"] == "policy_conflicts":
                    slices = systems["hybrid+metadata"]["metrics"]["conflict_slices"]
                    self.assertIn("seeded", slices)
                    self.assertIn("natural", slices)
                    self.assertIn("combined", slices)

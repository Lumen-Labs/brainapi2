from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS = ROOT / "benchmarks"
if str(BENCHMARKS) not in sys.path:
    sys.path.insert(0, str(BENCHMARKS))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class MemDeriveHarnessTests(unittest.TestCase):
    def setUp(self) -> None:
        for key in list(os.environ):
            if key.startswith("MEMDERIVE_") or key in {"AWS_REGION", "AWS_DEFAULT_REGION"}:
                os.environ.pop(key, None)

    def test_license_findings_quote_apache_and_cc_by(self) -> None:
        from memderive.cli import license_findings

        findings = license_findings()
        self.assertEqual(findings["code_license"]["id"], "Apache-2.0")
        self.assertIn("Apache-2.0", findings["code_license"]["quote"])
        self.assertEqual(findings["data_license"]["id"], "CC BY 4.0")
        self.assertIn("CC BY 4.0", findings["data_license"]["quote"])
        self.assertEqual(findings["paper_statement"]["license_in_paper"], "none found")
        self.assertIn("does not vendor", findings["harness_policy"])

    def test_config_has_no_shipped_model_id(self) -> None:
        from memderive.config import Settings

        settings = Settings.load()
        self.assertEqual(settings.answer_model, "")
        self.assertEqual(settings.judge_model, "")
        self.assertEqual(settings.embedding_model, "")
        self.assertEqual(settings.llm_provider, "")
        source = (BENCHMARKS / "memderive" / "config.py").read_text(encoding="utf-8")
        for needle in (
            "deepseek",
            "gpt-",
            "claude",
            "qwen",
            "titan-embed",
            "anthropic.",
            "amazon.",
        ):
            self.assertNotIn(needle, source.lower())

    def test_live_llm_requires_bedrock_and_model_env(self) -> None:
        from memderive.config import Settings

        settings = Settings.load()
        with self.assertRaises(SystemExit):
            settings.require_live_llm()
        os.environ["MEMDERIVE_LLM_PROVIDER"] = "bedrock"
        settings = Settings.load()
        with self.assertRaises(SystemExit):
            settings.require_live_llm()
        os.environ["MEMDERIVE_ANSWER_MODEL"] = "placeholder-from-env"
        settings = Settings.load()
        settings.require_live_llm()

    def test_paper_scoring_exact_and_citations(self) -> None:
        from memderive.scoring import score_answer

        scored = score_answer(
            prediction="2 [e1] [e8]",
            predicted_label=None,
            gold_label="answerable",
            gold_answer=2,
            gold_type="number",
            aliases=None,
            cited=["e1", "e8"],
            support=["e1", "e8", "e4"],
            witnesses=[["e1", "e8"]],
        )
        self.assertTrue(scored["ans_acc"])
        self.assertTrue(scored["wit_acc"])
        self.assertAlmostEqual(scored["citation_precision"], 1.0)
        self.assertAlmostEqual(scored["citation_recall"], 1.0)

        unknown = score_answer(
            prediction="unknown",
            predicted_label="unknown",
            gold_label="unknown",
            gold_answer=None,
            gold_type="unknown",
            aliases=None,
            cited=[],
            support=[],
            witnesses=[],
        )
        self.assertTrue(unknown["ans_acc"])
        self.assertTrue(unknown["ansbl_acc"])

    def test_refresh_explicit_vs_implicit(self) -> None:
        from memderive.metrics import refresh_rates
        from memderive.mock_world import mock_world

        world = mock_world()
        rows = [
            {
                "query_id": "q_foreign_count",
                "checkpoint_id": "p40",
                "ans_acc": True,
            },
            {
                "query_id": "q_foreign_count",
                "checkpoint_id": "p80",
                "ans_acc": False,
            },
            {
                "query_id": "q_maple_dest",
                "checkpoint_id": "p40",
                "ans_acc": True,
            },
            {
                "query_id": "q_maple_dest",
                "checkpoint_id": "p80",
                "ans_acc": True,
            },
            {
                "query_id": "q_foreign_count",
                "checkpoint_id": "p100",
                "ans_acc": True,
            },
            {
                "query_id": "q_maple_dest",
                "checkpoint_id": "p100",
                "ans_acc": True,
            },
        ]
        rates = refresh_rates(world["transitions"], rows)
        self.assertEqual(rates["refresh_implicit"]["successes"], 0)
        self.assertEqual(rates["refresh_implicit"]["n"], 1)
        self.assertEqual(rates["refresh_explicit"]["successes"], 1)
        self.assertEqual(rates["refresh_explicit"]["n"], 1)
        self.assertEqual(rates["preservation"]["successes"], 1)

    def test_rawlog_fts5_and_as_of(self) -> None:
        from memderive.mock_world import mock_world
        from memderive.rawlog import scripted_agentic_search, world_event_log

        world = mock_world()
        log = world_event_log(world)
        hits = scripted_agentic_search(
            log,
            {
                "question": "Which city is booked for Trip-Maple?",
                "as_of": "2026-03-15T00:00:00Z",
            },
            k=5,
        )
        ids = {row["id"] for row in hits}
        self.assertIn("e6", ids)
        self.assertNotIn("e8", ids)

    def test_strict_accuracy_treats_degraded_as_wrong(self) -> None:
        from memderive.metrics import summarize_end_state

        rows = [
            {"ans_acc": True, "ansbl_acc": True, "wit_acc": True, "degraded": []},
            {
                "ans_acc": True,
                "ansbl_acc": True,
                "wit_acc": True,
                "degraded": ["vector.search"],
            },
        ]
        summary = summarize_end_state(rows)
        self.assertEqual(summary["strict_accuracy"], 0.5)
        self.assertEqual(summary["ans_acc"]["successes"], 2)
        self.assertIsNotNone(summary["ans_acc"]["wilson_lo"])

    def test_dry_run_all_arms_writes_disclaimer(self) -> None:
        from memderive.cli import main

        with tempfile.TemporaryDirectory() as tmp:
            os.environ["MEMDERIVE_RUNS_DIR"] = tmp
            code = main(["dry-run", "--run", "unit-dry"])
            self.assertEqual(code, 0)
            report_path = Path(tmp) / "unit-dry" / "report.json"
            payload = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertTrue(payload["dry_run"])
            self.assertIn("DRY", payload["disclaimer"].upper())
            self.assertEqual(
                set(payload["arms"]),
                {
                    "bm25_event",
                    "rawlog_agentic",
                    "hybrid",
                    "brainapi",
                    "brainapi_rawlog",
                },
            )
            for name, block in payload["arms"].items():
                self.assertGreater(block["summary"]["n"], 0, name)
                self.assertIn("ans_acc", block["summary"])
                self.assertIn("refresh_explicit", block["summary"]["maintenance"])
                self.assertIn("refresh_implicit", block["summary"]["maintenance"])

    def test_download_does_not_vendor_release(self) -> None:
        data_dir = BENCHMARKS / "data" / "memderive"
        if data_dir.exists():
            for dirpath, _dirnames, filenames in os.walk(data_dir):
                self.assertNotIn("chronicle.jsonl", filenames)
        readme = (BENCHMARKS / "memderive" / "README.md").read_text(encoding="utf-8")
        self.assertIn("does **not** vendor", readme)

    def test_live_evaluate_refuses_non_bedrock(self) -> None:
        from memderive.cli import main

        os.environ["MEMDERIVE_LLM_PROVIDER"] = "openai-compatible"
        os.environ["MEMDERIVE_ANSWER_MODEL"] = "placeholder-from-env"
        with self.assertRaises(SystemExit):
            main(["evaluate", "--world", "tripops_w1"])

    def test_docs_describe_all_bedrock_run_without_model_defaults(self) -> None:
        readme = (BENCHMARKS / "memderive" / "README.md").read_text(encoding="utf-8")
        self.assertIn("MEMDERIVE_LLM_PROVIDER=bedrock", readme)
        self.assertIn("MEMDERIVE_ANSWER_MODEL=<bedrock-chat-model-id>", readme)
        self.assertIn("MEMDERIVE_JUDGE_MODEL=<bedrock-chat-model-id>", readme)
        self.assertIn("not Bedrock", readme)
        for needle in ("deepseek", "gpt-5", "claude-3", "qwen3", "amazon.titan"):
            self.assertNotIn(needle, readme.lower())

    def test_conflict_scan_writeup_uses_repo_numbers(self) -> None:
        writeup = (BENCHMARKS / "conflict_scan" / "WRITEUP.md").read_text(
            encoding="utf-8"
        )
        self.assertIn("36/36 gold", writeup)
        self.assertIn("negative_false_positives", writeup)
        self.assertIn("54356.1", writeup)
        self.assertIn("Detection is off by default", writeup)
        self.assertIn("LLM judging", writeup)
        self.assertIn("Postgres", writeup)


if __name__ == "__main__":
    unittest.main()

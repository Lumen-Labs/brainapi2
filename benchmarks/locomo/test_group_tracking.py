from __future__ import annotations

import unittest

from locomo.config import model_family
from locomo.ingest import (
    completed_unit_ids,
    group_tracking_from_run_id,
    sanitize_group_tracking,
    submitted_unit_tasks,
)


class GroupTrackingHelperTests(unittest.TestCase):
    def test_sanitize_accepts_valid_and_blank(self) -> None:
        self.assertEqual(sanitize_group_tracking("locomo-slice-s1"), "locomo-slice-s1")
        self.assertIsNone(sanitize_group_tracking(None))
        self.assertIsNone(sanitize_group_tracking("  "))

    def test_sanitize_rejects_spaces(self) -> None:
        with self.assertRaises(SystemExit):
            sanitize_group_tracking("locomo slice")

    def test_run_id_becomes_valid_key(self) -> None:
        self.assertEqual(
            group_tracking_from_run_id("locomo-slice-s1"),
            "locomo-slice-s1",
        )
        self.assertEqual(
            group_tracking_from_run_id("locomo slice/s1"),
            "locomo-slice-s1",
        )

    def test_model_family_bedrock_ids(self) -> None:
        self.assertEqual(model_family("us.moonshotai.kimi-k3"), "moonshot")
        self.assertEqual(model_family("us.amazon.nova-micro-v1:0"), "amazon")

    def test_submitted_unit_not_skipped_on_resume(self) -> None:
        import json
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ingest.jsonl"
            rows = [
                {
                    "sample_id": "conv-26",
                    "unit_id": "session_1",
                    "status": "submitted",
                    "task_id": "task-pending",
                },
                {
                    "sample_id": "conv-26",
                    "unit_id": "session_2",
                    "status": "completed",
                    "task_id": "task-done",
                },
            ]
            path.write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n",
                encoding="utf-8",
            )
            done = completed_unit_ids(path)
            pending = submitted_unit_tasks(path)
            self.assertNotIn("conv-26::session_1", done)
            self.assertIn("conv-26::session_2", done)
            self.assertEqual(pending, {"conv-26::session_1": "task-pending"})


if __name__ == "__main__":
    unittest.main()

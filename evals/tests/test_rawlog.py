from __future__ import annotations

import unittest

from evals.adapters.rawlog import RawLogAdapter
from evals.baseline.rawlog import DocumentLog
from evals.config import Settings


class RawLogTests(unittest.TestCase):
    def test_fts_and_readonly_sql(self) -> None:
        log = DocumentLog()
        log.ingest(
            [
                {
                    "id": "d1",
                    "statement_id": "stmt-1",
                    "title": "refunds",
                    "text": "Refunds are issued within 14 days of purchase.",
                },
                {
                    "id": "d2",
                    "statement_id": "stmt-2",
                    "title": "coffee",
                    "text": "Office espresso machine descaling guide.",
                },
            ]
        )
        hits = log.search("refund 14 days", limit=5)
        self.assertTrue(hits)
        self.assertEqual(hits[0]["id"], "d1")
        blocked = log.query("DELETE FROM documents")
        self.assertIn("error", blocked)
        selected = log.query("SELECT id, statement_id FROM documents ORDER BY id")
        self.assertEqual(selected["n"], 2)

    def test_extractive_adapter_smoke(self) -> None:
        settings = Settings.load()
        adapter = RawLogAdapter(settings, answerer="extractive")
        adapter.ingest(
            [
                {
                    "id": "d1",
                    "statement_id": "stmt-pay",
                    "title": "pay",
                    "text": "Net 30 days after invoice.",
                }
            ]
        )
        result = adapter.query({"question": "What is the payment term?", "gold": "Net 30 days"})
        self.assertEqual(adapter.name, "rawlog")
        self.assertIn("30", result.answer)
        self.assertEqual(result.raw["as_of_mode"], "agentic_sql_over_raw_log")
        self.assertIn("extractive_fts5_shortcut", result.notes)
        describe = adapter.log.describe()
        self.assertIn("documents_fts", describe["tables"])

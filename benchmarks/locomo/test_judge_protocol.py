from __future__ import annotations

import unittest

from locomo.judge import _parse_judge_payload
from locomo.prompts import (
    JUDGE_SYSTEM,
    JUDGE_SYSTEM_MEM0,
    build_judge_messages,
    protocol_gold,
)


class JudgeProtocolTests(unittest.TestCase):
    def test_mem0_rules(self) -> None:
        self.assertIn("PARTIAL CREDIT", JUDGE_SYSTEM_MEM0)
        self.assertIn("EXTRA DETAIL IS FINE", JUDGE_SYSTEM_MEM0)
        self.assertIn("Dates within 14 days", JUDGE_SYSTEM_MEM0)

    def test_strict_prompt_unchanged(self) -> None:
        self.assertIn("incomplete on a required fact", JUDGE_SYSTEM)

    def test_protocol_gold_truncates_open_domain(self) -> None:
        gold = "likely no; long rationale about a scare"
        self.assertEqual(protocol_gold(gold, 3), "likely no")
        self.assertEqual(protocol_gold(gold, 2), gold)

    def test_build_messages_switches_system(self) -> None:
        mem0 = build_judge_messages(
            "When?",
            "June 2023",
            "Next month (from 25 May, 2023).",
            protocol="mem0",
            category=2,
        )
        self.assertEqual(mem0[0]["content"], JUDGE_SYSTEM_MEM0)
        strict = build_judge_messages("When?", "June 2023", "June 2023")
        self.assertEqual(strict[0]["content"], JUDGE_SYSTEM)

    def test_parse_label_or_correct(self) -> None:
        self.assertTrue(_parse_judge_payload('{"correct": true, "reason": "ok"}')[0])
        self.assertTrue(
            _parse_judge_payload('{"label": "CORRECT", "reasoning": "ok"}')[0]
        )
        self.assertFalse(_parse_judge_payload('{"label": "WRONG", "reason": "no"}')[0])

    def test_eval5_list_misses_are_one_of_n(self) -> None:
        cases = [
            ("pottery, camping, painting, swimming", "pottery, painting, running"),
            (
                '"Nothing is Impossible", "Charlotte\'s Web"',
                "Charlotte's Web, Becoming Nicole",
            ),
        ]
        for gold, pred in cases:
            gold_items = [
                part.strip(" \"'").lower() for part in gold.split(",") if part.strip()
            ]
            pred_l = pred.lower()
            self.assertTrue(any(item and item in pred_l for item in gold_items))


if __name__ == "__main__":
    unittest.main()

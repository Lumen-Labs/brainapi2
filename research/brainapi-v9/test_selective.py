"""Model-free tests of release, rollback, information isolation and accounting."""

import tempfile
import unittest
from pathlib import Path

from verification.policy import CRITERIA
from verification.selective import RESERVE, Budget, assess, needs_review

SOURCES = "[1] First source. [2] Second source."
BAD = "First [1]."
GOOD = "First [1]. Second [2]."
KEEP = {"repair": False, "fixes": [], "reason": "adequate"}
FIX = {"repair": True, "fixes": ["add second source"], "reason": "missing"}
PATCH = {"text": GOOD}
YES = {"accept": True, "reason": "resolved"}


class SelectiveTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.calls = []

    def run_case(self, draft, replies=(), **kwargs):
        responses = iter(replies)

        def invoke(stage, prompt, images):
            self.assertEqual(images, [])
            self.calls.append((stage, prompt))
            return next(responses)

        return assess("research", "Write a memo", SOURCES, draft, self.folder, invoke, **kwargs)

    def test_skip(self):
        chosen, trace = self.run_case(GOOD, draft_tokens=18)
        self.assertEqual(chosen, GOOD)
        self.assertEqual(trace["status"], "skipped")
        self.assertEqual(trace["budget"]["spent"], 18)
        self.assertFalse(trace["stages"])

    def test_warning_alone_preserves_known_limit(self):
        _, trace = self.run_case("8 / 20 = 25% [1,2]")
        self.assertEqual(trace["status"], "skipped")
        self.assertEqual(trace["local"]["before"]["issues"][0]["severity"], "warning")

    def test_error_forces_one_attempt_and_rechecks(self):
        answers = [(KEEP, 7), (PATCH, 3), (YES, 2)]
        result = self.run_case(BAD, answers, draft_tokens=11)
        chosen, trace = result
        self.assertIn(CRITERIA["research"], self.calls[0][1])
        self.assertEqual(trace["status"], "accepted")
        self.assertEqual(chosen, GOOD)
        self.assertEqual(trace["budget"]["spent"], 23)
        self.assertEqual(result, self.run_case(BAD, answers, draft_tokens=11, replay=True))

    def test_editor_uses_only_visible_evidence(self):
        chosen, trace = self.run_case(BAD, [(KEEP, 4)], general=True)
        self.assertEqual(chosen, BAD)
        self.assertEqual(trace["status"], "unchanged")
        self.assertNotIn(CRITERIA["research"], self.calls[0][1])
        self.assertNotIn("Missing source label", self.calls[0][1])

    def test_editor_can_edit_without_error(self):
        revised = GOOD + " Both sources are preliminary."
        chosen, trace = self.run_case(
            GOOD, [(FIX, 3), ({"text": revised}, 2), (YES, 4)], general=True
        )
        self.assertEqual(chosen, revised)
        self.assertEqual(trace["status"], "accepted")
        for _, prompt in self.calls:
            self.assertNotIn(CRITERIA["research"], prompt)

    def test_unresolved_error_rolls_back(self):
        result, trace = self.run_case(BAD, [(FIX, 4), ({"text": "No labels."}, 3), (YES, 8)])
        self.assertEqual(result, BAD)
        self.assertEqual(trace["status"], "rejected")
        self.assertEqual(trace["budget"]["spent"], 15)

    def test_reserve_before_every_call(self):
        for n in range(3):
            with self.subTest(n=n):
                args = [(FIX, 5), (PATCH, 5), (YES, 5)]
                chosen, trace = self.run_case(BAD, args, limit=RESERVE + 5 * n - 1)
                self.assertEqual(chosen, BAD)
                self.assertEqual(trace["status"], "budget")
                self.assertEqual(len(trace["stages"]), n)
                self.assertEqual(trace["budget"]["spent"], n * 5)
                self.assertFalse(trace["budget"]["overrun"])

    def test_charge_overrun_even_on_last_call(self):
        chosen, trace = self.run_case(
            BAD, [(FIX, 3), (PATCH, 4), (YES, RESERVE + 1)], draft_tokens=5, limit=RESERVE + 12
        )
        self.assertEqual(chosen, BAD)
        self.assertTrue(trace["budget"]["overrun"])
        self.assertEqual(trace["budget"]["spent"], RESERVE + 13)

    def test_reject_invalid_meter_and_unknown_severity(self):
        for value in (None, -1, 0, False, 3.2):
            with self.assertRaises(ValueError):
                self.run_case(BAD, [(FIX, value)])
        with self.assertRaises(ValueError):
            needs_review({"issues": [{"severity": "unknown"}]})
        budget = Budget(12)
        budget.charge("verify", 4)
        with self.assertRaises(ValueError):
            budget.charge("verify", 4)

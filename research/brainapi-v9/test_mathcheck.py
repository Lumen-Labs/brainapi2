import json
import unittest

from verification.mathcheck import inspect_text


class MathChecks(unittest.TestCase):
    def codes(self, s, d="presentation", m=""):
        r = inspect_text(d, s, m)
        json.dumps(r)
        return [v["code"] for v in r["issues"]]

    def test_bad(self):
        for s in [
            "(47 − 21) / 21 × 100 = 118.80%",
            "The result 7/10 = 63%.",
            "6 × (4 + 8) equals 25",
            "$2,800 + $330 = $2,970",
            "4 ÷ 3 = 1.2",
        ]:
            self.assertEqual(self.codes(s), ["arithmetic"], s)

    def test_good(self):
        for s in [
            "100 × (5/10) = 50%",
            "Total. 3 × 5 = 15.",
            "5/7 = 71.4%",
            "2 * (3+4) = 14",
            "6 x 4 = 24",
            "(14 − 9)/9 × 100 = 55.56%",
            "−7 + 4 = −3",
            "40% - 5% = 35 pp",
            "15/7 ≈ 2.14",
            "5% × $800 = $40",
            "1/8 = 12.5 percent",
        ]:
            self.assertFalse(self.codes(s), s)
            self.assertIn("1 explicit", inspect_text("research", s, "")["evidence"], s)

    def test_limits(self):
        self.assertEqual(self.codes("No figures.", "research", "[1] A [2] B"), ["citation"])
        self.assertFalse(self.codes("Both [1, 2].", "research", "[1] A [2] B"))
        self.assertEqual(self.codes("one " * 331, "research"), ["word_limit"])
        self.assertFalse(self.codes("one " * 400, "presentation", "[1] A [2] B"))

    def test_unsupported(self):
        for s in (
            "Plain words",
            "a=4",
            "3/0 = 5",
            "5^2 + 3 = 28",
            "9 + 1 = 7 + 3",
            "(" * 1200 + "4/7 = 44",
            "0.3 = 10",
            "2025-2026 = 1",
        ):
            self.assertFalse(self.codes(s), s)

from __future__ import annotations

import unittest

from evals.arms import (
    ALL_ARMS,
    BRAINAPI,
    HYBRID_METADATA,
    RAWLOG,
    canonical_arm,
    expand_systems,
)
from evals.metrics import slice_label


class ArmsTests(unittest.TestCase):
    def test_aliases(self) -> None:
        self.assertEqual(canonical_arm("hybrid"), HYBRID_METADATA)
        self.assertEqual(canonical_arm("hybrid_baseline"), HYBRID_METADATA)
        self.assertEqual(canonical_arm("raw_log"), RAWLOG)
        self.assertEqual(
            expand_systems(["hybrid", "hybrid_baseline", "rawlog", "brainapi"]),
            [HYBRID_METADATA, RAWLOG, BRAINAPI],
        )
        self.assertEqual(len(ALL_ARMS), 5)

    def test_unknown_arm_fails(self) -> None:
        with self.assertRaises(SystemExit):
            canonical_arm("vectorstore")

    def test_slice_label_uses_gold_index(self) -> None:
        question = {
            "gold_pairs": [["stmt-a", "stmt-b"]],
        }
        index = {("stmt-a", "stmt-b"): True}
        self.assertEqual(slice_label(question, index), "seeded")
        index = {("stmt-a", "stmt-b"): False}
        self.assertEqual(slice_label(question, index), "natural")

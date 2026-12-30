"""Public prompts match the pilot writer bytes, with no evaluation keys."""

import hashlib
import unittest
from pathlib import Path

import brief


class PromptTests(unittest.TestCase):
    def test_hashes(self):
        path = Path(__file__).with_name("data") / "prompts.sha256"
        records = path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(records), 18)
        for record in records:
            checksum, case_id = record.split()
            with self.subTest(case_id=case_id):
                request = brief.build(case_id)
                self.assertEqual(set(request), {"domain", "task", "material", "writer_request"})
                actual = hashlib.sha256(request["writer_request"].encode()).hexdigest()
                self.assertEqual(checksum, actual)

    def test_unknown(self):
        with self.assertRaises(ValueError):
            brief.build("F99")

import unittest

from src.core.saving.normalize import normalize_predicate, normalize_value


class SharedNormalizeTests(unittest.TestCase):
    def test_normalize_predicate_cases(self):
        self.assertEqual(normalize_predicate(None), "")
        cases = (
            ("", ""),
            ("HAS_WINDOW", "HAS_WINDOW"),
            ("has_window", "HAS_WINDOW"),
            ("HAS-A", "HAS_A"),
            ("HAS A", "HAS_A"),
            ("HAS.A", "HAS_A"),
            ("HAS__A", "HAS_A"),
            ("__HAS_A__", "HAS_A"),
            ("HAS---A", "HAS_A"),
            ("  has a  ", "HAS_A"),
            ("HAS.A-B C", "HAS_A_B_C"),
            ("café", "CAF"),
            ("HAS😀A", "HAS_A"),
            ("v2.0", "V2_0"),
            ("ß", "SS"),
        )
        for raw, expected in cases:
            self.assertEqual(normalize_predicate(raw), expected, raw)

    def test_normalize_value_collapses_whitespace_and_lowercases(self):
        self.assertEqual(normalize_value(None), "")
        self.assertEqual(normalize_value(""), "")
        self.assertEqual(normalize_value("  "), "")
        self.assertEqual(normalize_value("Foo"), "foo")
        self.assertEqual(normalize_value("  Foo  "), "foo")
        self.assertEqual(normalize_value("Foo   Bar"), "foo bar")
        self.assertEqual(normalize_value("Foo\t\tBar"), "foo bar")
        self.assertEqual(normalize_value("  Kestrel   X2\t pump  "), "kestrel x2 pump")
        self.assertEqual(normalize_value("\u00a0Company  "), "company")
        self.assertEqual(normalize_value("A\u2003B"), "a b")


if __name__ == "__main__":
    unittest.main()

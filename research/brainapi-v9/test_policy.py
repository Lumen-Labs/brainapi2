import tempfile
import unittest

from verification.policy import apply_patch, assess, permitted


class TestPolicy(unittest.TestCase):
    def test_minimal_patch(self):
        src = "<head></head><body>yes and no</body>"
        p = apply_patch(
            "frontend",
            src,
            {
                "css": "a>b{margin:0}",
                "edits": [{"old": "yes", "new": "no"}, {"old": "no", "new": "yes"}],
            },
        )
        self.assertIn("no and yes", p)
        self.assertIn("a>b{margin:0}", p)

    def test_fail_closed(self):
        src = "<head></head><body>yes yes no</body>"
        for p in [
            {"css": "</style><script>"},
            {"edits": [{"old": "yes", "new": "no"}]},
            {"edits": [{"old": "xyz", "new": "go"}]},
            {"edits": [{"old": "no", "new": "a"}, {"old": "yes no", "new": "yes"}]},
            {"edits": [{"old": "no", "new": "<script>"}]},
        ]:
            self.assertRaises(ValueError, apply_patch, "presentation", src, p)

    def test_review(self):
        src = "The first group rose [1]."
        request = "Write a research memo"

        def review(steps):
            def call(stage, p, ims):
                return steps[stage]

            with tempfile.TemporaryDirectory() as d:
                s = assess("research", request, "[1] One. [2] Two.", src, d, call)
                self.assertEqual(
                    assess("research", request, "[1] One. [2] Two.", src, d, call, replay=True), s
                )
                return s

        answers = {
            "verify": {"repair": False, "fixes": [], "reason": "ok"},
            "repair": {"text": "One [1]. Two [2]."},
            "recheck": {"accept": True, "reason": "complete"},
        }
        _final, r = review(answers)
        self.assertEqual(r["status"], "accepted")
        self.assertEqual(r["stages"], ["verify", "repair", "recheck"])
        self.assertEqual(review(answers | {"recheck": {"accept": False}})[0], src)
        self.assertEqual(review(answers | {"repair": {"text": "No markers"}})[0], src)
        self.assertEqual(review(answers | {"verify": None})[0], src)

    def test_noop(self):
        with tempfile.TemporaryDirectory() as d:
            final, r = assess(
                "research",
                "Write a memo",
                "[1] Source",
                "OK [1]",
                d,
                lambda *_: {"repair": False, "reason": "ok", "fixes": []},
            )
            self.assertEqual(r["stages"], ["verify"])
            self.assertEqual(final, "OK [1]")

    def test_reject_bad_response(self):
        self.assertFalse(permitted({"accept": "true"}, {"issues": []}))
        self.assertFalse(permitted({"accept": True}, {"issues": []}))
        self.assertFalse(
            permitted({"accept": True, "reason": "yes"}, {"issues": [{"severity": "error"}]})
        )

"""Offline v9 CLI tests. No test can contact a model."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import verify_and_repair as cli

BRIEF = {
    "domain": "research",
    "task": "Check the share.",
    "material": "[1] Eight of 20. [2] Same group.",
    "draft": "8 / 20 = 25% [1]",
}
LIVE = ["--live", "--draft-tokens", "2000"]


def result(answer, **overrides):
    return {
        "exit": 0,
        "web": False,
        "calls": [],
        "answer": answer,
        "seconds": 0,
        "usage": {
            "input_tokens": 1000,
            "cached_input_tokens": 256,
            "output_tokens": 100,
            "reasoning_output_tokens": 40,
        },
    } | overrides


class TestSelectiveCLI(unittest.TestCase):
    def execute(self, args=(), data=BRIEF, replies=(), expected=0):
        stream = io.StringIO()
        with (
            patch("sys.stdin", io.StringIO(json.dumps(data))),
            redirect_stdout(stream),
            patch.object(cli, "ask", side_effect=replies) as ask,
        ):
            self.assertEqual(cli.run(args), expected)
        self.assertEqual(ask.call_count, len(replies))
        return json.loads(stream.getvalue()), ask

    def test_local_errors_and_warnings(self):
        for text, expected in [(BRIEF["draft"], True), ("8 / 20 = 25% [1,2]", False)]:
            out, _ = self.execute(data=BRIEF | {"draft": text})
            self.assertEqual(out["output"], text)
            self.assertEqual(out["trace"]["status"], "inspection_only")
            self.assertEqual(out["trace"]["would_review"], expected)
            self.assertTrue(out["trace"]["local"]["issues"])

    def test_reject_invalid_usage_parameters(self):
        args = [["--live"], ["--live", "--draft-tokens", "-1"], LIVE + ["--limit", "0"]]
        for values in args:
            with (
                self.subTest(values=values),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                self.execute(values)

    def test_live_warning_skips(self):
        out, _ = self.execute(LIVE, BRIEF | {"draft": "8 / 20 = 25% [1,2]"})
        self.assertEqual(out["trace"]["status"], "skipped")
        self.assertEqual(out["trace"]["budget"]["spent"], 2000)

    def test_editor_control(self):
        out, calls = self.execute(
            LIVE + ["--general-editor"],
            BRIEF | {"draft": "8 / 20 = 25% [1,2]"},
            [result({"repair": False, "reason": "No edit", "fixes": []})],
        )
        self.assertEqual(out["trace"]["budget"]["spent"], 3100)
        self.assertEqual(out["trace"]["version"], "general-editor")
        self.assertNotIn("possible inconsistencies", calls.call_args.args[0])

    def test_budget_blocks_review(self):
        out, _ = self.execute(LIVE + ["--limit", "36000"])
        self.assertEqual(out["trace"]["status"], "budget")
        self.assertEqual(out["output"], BRIEF["draft"])

    def test_metered_edit(self):
        repaired = "8 / 20 = 40% [1,2]"
        answers = [
            result({"repair": True, "fixes": ["Share and citation"], "reason": "Missing [2]"}),
            result({"text": repaired}),
            result({"accept": True, "reason": "Verified."}),
        ]
        exact = "Use both source markers. Attached evidence and guide."
        with tempfile.TemporaryDirectory() as parent:
            dest = Path(parent) / "private"
            out, ask = self.execute(
                LIVE + ["--output-dir", str(dest)], BRIEF | {"writer_request": exact}, answers
            )
            self.assertTrue(dest.is_dir())
            self.assertTrue(all(exact in call.args[0] for call in ask.call_args_list))
            self.assertEqual(out["output"], repaired)
            self.assertEqual(out["trace"]["budget"]["spent"], 2000 + 3 * 1100)
            self.assertEqual(
                [x["stage"] for x in out["post_draft_calls"]], ["verify", "repair", "recheck"]
            )

    def test_fail_closed_on_unmetered_response(self):
        out, _ = self.execute(LIVE, replies=[result({}, usage={"input_tokens": 10})], expected=1)
        self.assertEqual(out["trace"]["status"], "unmetered")
        self.assertEqual(out["output"], BRIEF["draft"])

    def test_unexpected_tool_call_is_billed_and_rejected(self):
        out, _ = self.execute(
            LIVE,
            replies=[result({"repair": True, "fixes": ["x"], "reason": "y"}, calls=["unexpected"])],
        )
        self.assertEqual(out["trace"]["budget"]["spent"], 3100)
        self.assertEqual(out["output"], BRIEF["draft"])

    def test_completed_overrun_counts_in_full(self):
        too_large = result({}, usage={"input_tokens": 35000, "output_tokens": 10})
        out, _ = self.execute(LIVE + ["--limit", "37000"], replies=[too_large])
        self.assertEqual(out["trace"]["status"], "budget")
        self.assertEqual(out["trace"]["budget"]["spent"], 37010)
        self.assertTrue(out["trace"]["budget"]["overrun"])
        self.assertEqual(out["output"], BRIEF["draft"])

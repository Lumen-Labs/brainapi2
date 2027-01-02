"""Synthetic, independent fixtures for the offline presentation and UI verifier."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from verification.browser import inspect_html


def deck(contents, css=""):
    return (
        "<style>body{margin:0}.slide{position:relative;width:1280px;height:720px;overflow:hidden}"
        + css
        + "</style>"
        + "".join('<section class="slide">' + text + "</section>" for text in contents)
    )


class BrowserTest(unittest.TestCase):
    def examine(self, medium, doc, material=""):
        with tempfile.TemporaryDirectory() as d:
            target = Path(d) / "sheet.jpg"
            res = inspect_html(medium, doc, material, target)
            self.assertEqual(res, json.loads(json.dumps(res)))
            self.assertLessEqual(len(res["evidence"]), 1200)
            for x in res["issues"]:
                self.assertEqual(set(x), {"code", "severity", "detail"})
                self.assertIn(x["severity"], ["error", "warning"])
            with Image.open(target) as img:
                self.assertEqual(img.format, "JPEG")
                self.assertLessEqual(img.width, 1800)
                self.assertLessEqual(img.height, 1050)
                img.verify()
            return res

    def test_slide_pass(self):
        r = self.examine("presentation", deck(["<p>Some text</p>"] * 4))
        self.assertEqual(r["issues"], [])
        self.assertIn("Slide 4", r["evidence"])

    def test_slide_overlap_and_overflow(self):
        r = self.examine(
            "presentation",
            deck(
                [
                    '<div style="width:1310px">Wide</div>',
                    '<div style="position:absolute;top:713px">Clipped end</div>',
                    '<p style="position:absolute;top:40px">Colliding labels</p><p style="position:absolute;top:42px">Second label</p>',
                    "<span>Good</span>",
                ]
            ),
        )
        self.assertEqual(
            {i["code"] for i in r["issues"]}, {"slide_overflow", "text_clipped", "text_overlap"}
        )
        self.assertTrue(any("Slide 3" in i["detail"] for i in r["issues"]))

    def test_script_and_shape(self):
        r = self.examine(
            "presentation",
            deck(
                ['<div>Keep</div><script>document.body.innerText="Removed"</script>'],
                ".slide{width:930px}",
            ),
        )
        self.assertIn("Keep", r["evidence"])
        self.assertEqual(
            {i["code"] for i in r["issues"]}, {"script_in_slides", "slide_size", "slide_count"}
        )

    def test_live_update(self):
        r = self.examine(
            "frontend",
            '<input type="number" id="units" value="1" oninput="document.querySelector(\'output\').textContent=this.value"><output id="quantity">1</output>',
            "Show #units and #quantity",
        )
        self.assertEqual(r["issues"], [])
        self.assertEqual(r["evidence"].count("text changed"), 2)

    def test_script_errors_and_hooks(self):
        r = self.examine(
            "frontend",
            '<div style="width:620px">Wide</div><button onclick="throw new Error(\'click failed\')">Go</button><input id="tag"><input id="tag">',
            "Use #tag and #confirm. Use color #00ff00.",
        )
        self.assertEqual(
            {i["code"] for i in r["issues"]},
            {"page_overflow", "script_error", "missing_id", "duplicate_id"},
        )
        self.assertFalse(any("00ff00" in i["detail"] for i in r["issues"]))

    def test_rejects_unsupported_input(self):
        with self.assertRaises(ValueError):
            inspect_html("other", "html", "", ".")

    def test_timeout_guard(self):
        with patch("verification.browser.TIME_LIMIT", 0.3):
            r = self.examine("frontend", "<script>while(true){}</script>")
            self.assertEqual(r["issues"][0]["code"], "browser_unavailable")


if __name__ == "__main__":
    unittest.main()

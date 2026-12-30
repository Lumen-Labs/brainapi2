import unittest

from engine.api import DIRECTORY, compose
from engine.graph import GRAPH
from engine.hybrid import CAP, prepare


class Hybrid(unittest.TestCase):
    def test_exact(self):
        q = "Build a frontend calculator"
        a = prepare(q)
        self.assertEqual(a["trace"]["lane"], "adaptive")
        self.assertEqual(a["guide"], compose(q)["guide"])

    def test_graph(self):
        p = prepare("Build a website", "book filter fee chart brand calculator order quote product")
        self.assertEqual(p["trace"]["lane"], "graph")
        self.assertTrue(p["trace"]["omitted"])
        self.assertLessEqual(len(p["cards"]), CAP)
        self.assertEqual(p["cards"][-1]["phase"], "check")

    def test_weak(self):
        self.assertIn("weak_match", prepare("Research a topic")["trace"]["triggers"])

    def test_ambiguous(self):
        for prompt in ("make a website and slides", "repair a bicycle"):
            p = prepare(prompt)
            self.assertEqual(p["trace"]["lane"], "abstain")
            self.assertFalse(p["guide"])

    def test_private(self):
        for q in ["Research", "Make a presentation", "Build a website"]:
            p = prepare(q, "PrivateString54324")
            self.assertNotIn("PrivateString54324", str(p))
            self.assertNotEqual(p["binding"], prepare(q)["binding"])

    def test_dependencies(self):
        for k, (_, a, _) in DIRECTORY.items():
            for ctx in [
                "",
                "price book table event forecast board teach guide explain choose total timeline role growth population year recommend cause",
            ]:
                p = prepare(a[0], ctx)
                self.assertEqual(k, p["route"])
                ids = {c["key"] for c in p["cards"]}
                self.assertLessEqual(len(ids), CAP)
                for c in p["cards"]:
                    self.assertEqual(c["text"], GRAPH.cards[k, c["key"]]["body"])
                    for edge in GRAPH.adj.get((k, c["key"]), []):
                        if edge.kind in ("requires", "check"):
                            self.assertIn(edge.dst, ids)

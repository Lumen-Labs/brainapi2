import unittest

from engine.api import DIRECTORY, compose
from engine.graph import GRAPH, Edge, TaskGraph


class Tests(unittest.TestCase):
    def test_equal_library(self):
        for slug, (_, terms, _) in DIRECTORY.items():
            texts = {x["text"] for x in compose(terms[0], mode="static")["cards"]}
            self.assertEqual(
                texts, {v["body"] for (owner, k), v in GRAPH.cards.items() if owner == slug}
            )

    def test_scope_and_order(self):
        p = GRAPH.select(
            "frontend",
            "website quantity price filter",
            [{"id": "presentation"}, {"id": "frontend.4"}],
        )
        self.assertNotIn("presentation", p["ids"])
        self.assertIn("numbers", p["ids"])
        self.assertIn("frontend.4", p["ids"])
        self.assertEqual(p["ids"][-1], "frontend.6")
        self.assertEqual(len(set(p["ids"])), len(p["ids"]))
        self.assertEqual(len(p["ids"]), len(p["passages"]))

    def test_closure(self):
        for slug, chunks in GRAPH.corpora.items():
            selected = GRAPH.select(slug, "calculator teaching why", chunks)["ids"]
            self.assertLessEqual(len(selected), 8)
            for k in selected:
                for edge in GRAPH.adj.get((slug, k), []):
                    if edge.kind in ("requires", "check"):
                        self.assertIn(edge.dst, selected)

    def test_cycles_and_repeatability(self):
        graph = TaskGraph()
        graph.adj["research", "numbers"].append(Edge("research", "requires"))
        self.assertEqual(
            graph.select("research", "advice", []), graph.select("research", "advice", [])
        )

    def test_controls(self):
        with self.assertRaises(ValueError):
            GRAPH.select("frontend", "a", [], 1)

    def test_fallback(self):
        p = GRAPH.select("research", "", [])
        self.assertEqual(
            set(p["ids"]), {"research", "sources", "numbers", "research.1", "research.6"}
        )

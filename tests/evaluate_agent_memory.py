from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT.parent), str(ROOT)]

from test_agent_memory_save import Brain  # noqa: E402

from src.constants.embeddings import Vector  # noqa: E402
from src.core.intent.models import FactInput  # noqa: E402
from src.core.intent.reconcile import _parse, save_facts  # noqa: E402
from src.core.intent.service import remember_fact  # noqa: E402


def ollama(path, body):
    host = os.getenv("EVAL_OLLAMA_URL", "http://localhost:11434")
    request = urllib.request.Request(
        f"{host}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        return json.load(response)


class OllamaJson:
    def __init__(self, model):
        self.model = model
        self.cache = {}

    def generate_json(self, prompt, max_new_tokens=200):
        if prompt not in self.cache:
            reply = ollama(
                "/api/generate",
                {
                    "model": self.model,
                    "prompt": prompt,
                    "format": "json",
                    "stream": False,
                    "options": {"temperature": 0, "num_predict": max_new_tokens},
                },
            )
            self.cache[prompt] = json.loads(reply["response"])
        return self.cache[prompt]


class OllamaEmbeddings:
    def __init__(self, model):
        self.model = model
        self.count = 0

    def embed_text(self, text):
        self.count += 1
        reply = ollama("/api/embed", {"model": self.model, "input": text})
        return Vector(id=str(self.count), embeddings=reply["embeddings"][0], metadata={})


def run(cases, embeddings):
    rows = []
    for case in cases:
        brain = Brain()
        brain.embeddings = embeddings
        ids = {}
        for fact in case["existing"]:
            saved = remember_fact(
                fact=fact["text"],
                parsed=_parse(fact["text"]),
                source=fact.get("source", "seed.md"),
                source_key=fact.get("source_key"),
                valid_from=fact.get("valid_from"),
                brain_id="alpha",
                graph=brain.graph,
                data=brain.data,
                index=brain.index(),
            )
            ids[fact["text"]] = saved.fact.fact_id
            if fact.get("verified"):
                brain.set_state(saved.fact.fact_id, "verified")
        entry = {k: v for k, v in case["incoming"].items() if k != "triple"}
        result = save_facts(
            [FactInput(**{"source": "agent", **entry})],
            brain_id="alpha",
            graph=brain.graph,
            data=brain.data,
            index=brain.index(),
        ).results[0]
        closed = [text for text, fact_id in ids.items() if brain.state(fact_id)]
        replaces = set(case.get("replaces") or [])
        if "updated" in case["expect"] and not replaces:
            replaces = {case["existing"][0]["text"]}
        verified = {fact["text"] for fact in case["existing"] if fact.get("verified")}
        new, old = _parse(entry["text"]), [_parse(f["text"]) for f in case["existing"]]
        rows.append(
            {
                "id": case["id"],
                "group": case["group"],
                "outcome": result.outcome,
                "expect": case["expect"],
                "correct": result.outcome in case["expect"],
                "wrong_replacement": bool(set(closed) - replaces),
                "verified_replaced": bool(set(closed) & verified),
                "incoming": entry["text"],
                "triple": [new.subject, new.predicate, new.object],
                "existing": [
                    [f["text"], o.subject, o.predicate, o.object]
                    for f, o in zip(case["existing"], old)
                ],
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm", default="qwen2.5:14b")
    parser.add_argument("--embeddings", default="nomic-embed-text")
    parser.add_argument("--out")
    args = parser.parse_args()
    llm, embeddings = OllamaJson(args.llm), OllamaEmbeddings(args.embeddings)
    report = {}
    with patch("src.core.intent.parse._configured_llm", return_value=llm):
        for name in ("agent_memory_cases", "agent_memory_holdout"):
            cases = json.loads((ROOT / "fixtures" / f"{name}.json").read_text())["cases"]
            started = time.time()
            rows = run(cases, embeddings)
            report[name] = rows
            right = sum(row["correct"] for row in rows)
            print(f"{name}: {right}/{len(rows)} = {right / len(rows):.1%} in {time.time() - started:.0f}s")
            print("  wrong replacements:", sum(r["wrong_replacement"] for r in rows),
                  "verified replaced:", sum(r["verified_replaced"] for r in rows))
            print("  outcomes:", dict(Counter(r["outcome"] for r in rows)))
            for row in rows:
                if not row["correct"] or row["wrong_replacement"]:
                    print("  WRONG", row["id"], row["outcome"], "expected", row["expect"])
                    print("       ", row["triple"], "|", row["existing"])
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""Index the fixture as labeled Markdown through existing text ingestion."""

import argparse
import os
from time import monotonic, sleep

import httpx

from fixtures import HEADERS, ROWS


def seed(client):
    for sheet, rows in ROWS.items():
        for start in range(0, len(rows), 12):
            lines = [
                f"Worksheet {sheet}, source rows {start + 2}–{min(start + 13, len(rows) + 1)}",
                "| " + " | ".join(HEADERS) + " |",
                "| " + " | ".join(["---"] * len(HEADERS)) + " |",
            ]
            lines.extend("| " + " | ".join("" if v is None else str(v) for v in r) + " |"
                         for r in rows[start:start + 12])
            response = client.post("/ingest/", json={
                "data": {"data_type": "text", "text_data": "\n".join(lines)},
                "skip_enrichment": True,
            })
            response.raise_for_status()
            task = response.json()["task_id"]
            deadline = monotonic() + 90
            while monotonic() < deadline:
                state = client.get(f"/tasks/{task}").raise_for_status().json()["status"]
                if state == "completed":
                    break
                if state in {"failed", "partial_failed"}:
                    raise RuntimeError(f"Baseline import {task} failed.")
                sleep(0.3)
            else:
                raise TimeoutError(f"Baseline import {task} exceeded 90 seconds.")
            print(sheet, start + 2, task, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:18765")
    args = parser.parse_args()
    with httpx.Client(base_url=args.url, timeout=30, headers={
        "BrainPAT": os.environ["SPREADSHEET_BASELINE_PAT"],
        "X-Brain-ID": "spreadsheetbaseline",
    }) as client:
        seed(client)

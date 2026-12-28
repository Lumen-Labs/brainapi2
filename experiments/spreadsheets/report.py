"""Score exact workbook answers and record both retrieval paths side by side."""

import json
from pathlib import Path
import re
import sys
from decimal import Decimal


def classify(case, answer, *, exact):
    answer = answer.replace("\\", "")
    expected = case["expected"]
    if "error" in expected:
        return {"pass": bool(re.search(r"multiple rows match|(?:two|multiple|both|duplicate).*(?:rows|tabs|sheets)", answer, re.I))}
    if "keys" in expected:
        if exact:
            rows = re.findall(r"(January|CSV), row (\d+)\. Order ID = (\d{4}) \((January|CSV)!A(\d+)\)", answer)
            sheet = case["operation"]["sheets"][0]
            actual = {(int(row), key) for name, row, key, source_sheet, source in rows
                      if row == source and name == source_sheet == sheet}
        else:
            found = set(re.findall(r"\b\d{4}\b", answer))
            actual = {(row, key) for row, key in expected["keys"] if key in found}
        want = {tuple(key) for key in expected["keys"]}
        extra = sorted(actual - want) if exact else sorted(found - {key for _, key in want})
        missing = sorted(want - actual)
        return {"pass": not missing and not extra and (not exact or len(rows) == len(want)),
                "missing_rows": missing, "extra_rows_or_ids": extra}
    if exact:
        value = re.search(r"(?:=\s*)?(-?\d+(?:\.\d+)?)\s*(?:\((?:January|CSV)!|\n\nMatching rows:)", answer)
        if case["name"] == "row_math":
            value = re.search(r"Result = (-?\d+(?:\.\d+)?)", answer)
        correct = bool(value and Decimal(value[1]) == Decimal(expected["value"]))
    else:
        correct = any(Decimal(item) == Decimal(expected["value"])
                      for item in re.findall(r"(?<![\w!])\d+(?:\.\d+)?", answer))
    references = expected.get("sources", [expected["source"]] if "source" in expected else [])
    missing_sources = [source for source in references if source not in answer]
    return {"pass": correct and not missing_sources, "value_present": correct, "missing_sources": missing_sources}


def assemble(directory):
    baseline = {row["name"]: row for row in json.loads((directory / "baseline.json").read_text())}
    experiment = json.loads((directory / "experiment.json").read_text())
    api = json.loads((directory / "api.json").read_text())
    api_xlsx = {row["case"]: row for row in api["orders.xlsx"]}
    rows = []
    for case in experiment:
        name = case["name"]
        result = {"case": name, "expected": case["expected"], "spreadsheet_api": api_xlsx[name]}
        for label, source in [("baseline", baseline[name]), ("experiment", case)]:
            result[label] = {"api_ms": source["apiMs"], "chat": [
                {"pages": pages, **classify(case, "\n".join(page["answer"] for page in pages), exact=label == "experiment")}
                for pages in source["turns"]
            ]}
            if label == "baseline":
                payload = source["api"]
                hits = payload.get("hits", []) if isinstance(payload, dict) else []
                result[label]["api"] = {"hits": len(hits), "snippets": [hit.get("snippet") for hit in hits]}
        rows.append(result)
    csv_path = directory / "csv.json"
    csv = json.loads(csv_path.read_text()) if csv_path.exists() else []
    csv_checks = [
        {"case": case["name"], "expected": case["expected"], "chat": [
            {"pages": pages, **classify(case, "\n".join(page["answer"] for page in pages), exact=True)}
            for pages in case["turns"]
        ]}
        for case in csv
    ]
    results = {"xlsx": rows, "csv_api": api["january.csv"], "csv_chat": csv_checks}
    (directory / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    lines = ["# Spreadsheet accuracy experiment", "",
             "Synthetic data on a local staging stack. Strict scoring requires both the correct answer and the source coordinates.",
             "The baseline indexed labeled Markdown with text and embeddings. Retrieval returned passages for chat to interpret.",
             "Both chat paths used the same local Ollama model. The cell-aware path calculated answers in PostgreSQL.", "",
             "| Case | Expected | Spreadsheet API ms | Baseline chat | Spreadsheet chat | Spreadsheet chat ms |",
             "| --- | --- | ---: | ---: | ---: | --- |"]
    for row in rows:
        expected = row["expected"]
        value = expected.get("value") or expected.get("error") or f"{len(expected['keys'])} matching rows"
        baseline_score = sum(item["pass"] for item in row["baseline"]["chat"])
        experiment_score = sum(item["pass"] for item in row["experiment"]["chat"])
        ms = ", ".join(str(sum(page["ms"] for page in item["pages"])) for item in row["experiment"]["chat"])
        lines.append(f"| {row['case']} | {value} | {row['spreadsheet_api']['latency_ms']} | {baseline_score}/3 | {experiment_score}/3 | {ms} |")
    if csv_checks:
        lines.extend(["", "| CSV case | Spreadsheet chat |", "| --- | ---: |"])
        for check in csv_checks:
            score = sum(item["pass"] for item in check["chat"])
            lines.append(f"| {check['case']} | {score}/3 |")
    lines.extend(["", "The accompanying results.json records each answer, retrieved baseline passages, source references, row differences, and latency.", ""])
    (directory / "results.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    assemble(Path(sys.argv[1]))

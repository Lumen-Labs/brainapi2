"""Compare real API results with the independent fixture oracle."""

import argparse
from decimal import Decimal
import json
import os
from pathlib import Path
from time import perf_counter

import httpx

from fixtures import expectations


def check(client, filename, csv=False):
    catalog = client.get("/retrieve/spreadsheets").raise_for_status().json()["workbooks"]
    workbook = next(item["id"] for item in catalog if item["filename"] == filename)
    report = []
    for case in expectations():
        name, operation, expected = case["name"], case["operation"], case["expected"]
        if csv and operation["sheets"] != ["January"]:
            continue
        if csv:
            operation = {**operation, "sheets": ["CSV"]}
            expected = json.loads(json.dumps(expected).replace("January!", "CSV!"))
        start = perf_counter()
        offset, results, actual = 0, [], {}
        while True:
            response = client.post("/retrieve/spreadsheets/query", json={
                **operation, "workbook": workbook, "offset": offset, "limit": 20,
            })
            if "error" in expected:
                actual = {"error": response.json()["detail"]}
                assert response.status_code == 422 and actual["error"].startswith(expected["error"])
                break
            result = response.raise_for_status().json()
            results.append(result)
            offset = result.get("next_offset")
            if offset is None:
                break
        if "keys" in expected:
            rows = [row for page in results for row in page["rows"]]
            actual = {"keys": [[row["row"], row["cells"][0]["value"]] for row in rows]}
            assert actual == expected
            assert all(page["matched"] == len(rows) for page in results)
            assert all(row["cells"][0]["source"] == f"{row['sheet']}!A{row['row']}" for row in rows)
        elif "value" in expected:
            result = results[0]
            if "value" in result:
                actual = {"value": result["value"]["value"], "sources": result["sources"]}
            elif name == "cell":
                item = result["rows"][0]["cells"][0]
                actual = {"value": item["value"], "source": item["source"]}
            else:
                item = result["rows"][0]["calculation"]
                actual = {key: item[key] for key in ("value", "sources")}
            assert Decimal(actual["value"]) == Decimal(expected["value"]), (name, expected, actual)
            assert {k: v for k, v in actual.items() if k != "value"} == {
                k: v for k, v in expected.items() if k != "value"
            }, (name, expected, actual)
        report.append({"case": name, "expected": expected, "actual": actual,
                       "latency_ms": round((perf_counter() - start) * 1000, 1)})
    return report


def check_validation(client):
    workbook = next(item["id"] for item in client.get("/retrieve/spreadsheets").raise_for_status().json()["workbooks"]
                    if item["filename"] == "orders.xlsx")
    path = "/retrieve/spreadsheets/query"
    base = {"workbook": workbook, "sheets": ["January"]}
    def run(**operation):
        return client.post(path, json={**base, **operation})
    assert run(range="Z999").status_code == 422
    assert run(range="E3").raise_for_status().json()["rows"][0]["cells"][0]["type"] == "blank"
    assert run(range="C3").raise_for_status().json()["rows"][0]["cells"][0]["value"] == "0"
    assert run(expression={"op": "divide", "left": {"number": "1"}, "right": {"number": "0"}}).status_code == 422
    cross_tab = run(expression={"op": "add", "left": {"sheet": "January", "cell": "C2"},
                                "right": {"sheet": "February", "cell": "C2"}}).raise_for_status().json()
    assert cross_tab["value"]["value"] == "10"
    assert cross_tab["sources"] == ["January!C2", "February!C2"]
    assert client.post(path, json=base, headers={"X-Brain-ID": "spreadsheetisolation"}).status_code == 404
    assert client.get("/retrieve/spreadsheets", headers={"X-Brain-ID": "spreadsheetbaseline"}).status_code == 404

    invalid = client.post("/ingest/spreadsheets", files={"file": ("invalid.csv", b"ID,id\n1,2", "text/csv")})
    assert invalid.status_code == 422
    assert all(item["filename"] != "invalid.csv"
               for item in client.get("/retrieve/spreadsheets").raise_for_status().json()["workbooks"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:18765")
    args = parser.parse_args()
    with httpx.Client(base_url=args.url, timeout=30, headers={
        "BrainPAT": os.environ["SPREADSHEET_EXPERIMENT_PAT"],
        "X-Brain-ID": "spreadsheetexperiment",
    }) as client:
        check_validation(client)
        report = {name: check(client, name, csv=name.endswith(".csv")) for name in ("orders.xlsx", "january.csv")}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print({name: len(cases) for name, cases in report.items()})

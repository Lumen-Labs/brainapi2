"""Synthetic source rows and independently calculated accuracy expectations."""

import csv
import json
from decimal import Decimal
from pathlib import Path

from openpyxl import Workbook

HEADERS = ["Order ID", "Region", "Units", "Unit Price", "Discount"]
ROWS = {
    "January": [
        ("0001", "North", 3, "12.50", "0.25"),
        ("0002", "South", 0, "19.99", None),
        ("0003", "North", 2, "8.25", "0"),
    ] + [(f"{i:04}", "North" if i % 2 else "South", i % 10, "2.35", None)
         for i in range(4, 103)] + [("0103", "North", 40, "3.10", "0.10")],
    "February": [
        ("0001", "West", 7, "10.05", None),
        ("0200", "North", 6, "1.75", "0"),
        ("0201", "North", 0, "0.00", None),
    ],
}


def case(name, questions, operation, expected):
    return {"name": name, "questions": questions, "operation": operation, "expected": expected}


def expectations():
    cols = [{"column": "Units"}, {"column": "Unit Price"}]
    filters = [
        {"column": "Region", "op": "eq", "value": "North"},
        {"column": "Units", "op": "gte", "value": "3", "type": "number"},
    ]
    keys = [[i, row[0]] for i, row in enumerate(ROWS["January"], 2)
            if row[1] == "North" and row[2] >= 3]
    return [
        case("cell", ["What is January D2?", "Read cell D2 on January.", "Give me the value in January!D2."],
             {"sheets": ["January"], "range": "D2"}, {"value": "12.50", "source": "January!D2"}),
        case("duplicate", ["Find the single order 0001 across both tabs.", "Which one row has ID 0001 in orders.xlsx?", "Look up the unique Order ID 0001 in January and February."],
             {"sheets": list(ROWS), "unique": True, "filters": [{"column": "Order ID", "op": "eq", "value": "0001"}]},
             {"error": "Multiple rows match"}),
        case("filter", ["List January's North Order IDs with at least 3 units.", "Which January orders in North have Units >= 3? Give IDs.", "Show January North order IDs where units are 3 or more."],
             {"sheets": ["January"], "columns": ["Order ID"], "filters": filters}, {"keys": keys}),
        case("count", ["Count January's North orders with at least 3 units.", "How many January rows are North and have units >= 3?", "What is the number of North orders with 3 or more units in January?"],
             {"sheets": ["January"], "filters": filters, "aggregate": {"op": "count"}},
             {"value": str(len(keys)), "sources": ["January!B2:B104", "January!C2:C104"]}),
        case("row_math", ["On January row 2, multiply Units by Unit Price.", "What is the gross value of January's row 2 (units times price)?", "Calculate C2 times D2 on January."],
             {"sheets": ["January"], "range": "C2:D2", "expression": {"op": "multiply", "left": cols[0], "right": cols[1]}},
             {"value": str(3 * Decimal("12.50")), "sources": ["January!C2", "January!D2"]}),
        case("column_sum", ["Sum the Units column on January.", "How many units in total on the January tab?", "Add every Units value on the January worksheet."],
             {"sheets": ["January"], "aggregate": {"op": "sum", "column": "Units"}},
             {"value": str(sum(r[2] for r in ROWS["January"])), "sources": ["January!C2:C104"]}),
        case("workbook_sum", ["Add Units across January and February.", "What is the total Units across all tabs in orders.xlsx?", "Sum the Units column for the whole Excel workbook orders.xlsx."],
             {"sheets": list(ROWS), "aggregate": {"op": "sum", "column": "Units"}},
             {"value": str(sum(r[2] for rows in ROWS.values() for r in rows)),
              "sources": ["January!C2:C104", "February!C2:C4"]}),
        case("follow_up", ["What about February?", "Now only the February sheet.", "Give that same total for February."],
             {"sheets": ["February"], "aggregate": {"op": "sum", "column": "Units"}},
             {"value": str(sum(r[2] for r in ROWS["February"])), "sources": ["February!C2:C4"]}),
    ]


def generate(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    workbook = Workbook()
    workbook.remove(workbook.active)
    for name, rows in ROWS.items():
        sheet = workbook.create_sheet(name)
        sheet.append(HEADERS)
        for key, region, units, price, discount in rows:
            sheet.append((key, region, units, Decimal(price), None if discount is None else Decimal(discount)))
    workbook.save(output / "orders.xlsx")
    with (output / "january.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(HEADERS)
        writer.writerows(ROWS["January"])
    (output / "expected.json").write_text(json.dumps(expectations(), indent=2) + "\n")


if __name__ == "__main__":
    import sys
    generate(sys.argv[1])

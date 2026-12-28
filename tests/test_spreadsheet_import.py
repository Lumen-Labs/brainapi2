from io import BytesIO

from openpyxl import Workbook
import pytest

from src.core.spreadsheets.import_workbook import WorkbookError, read_workbook


def test_csv_preserves_text_keys_blanks_and_numbers():
    [(sheet, columns, rows)] = read_workbook(
        "orders.csv", b"Order ID,Units,Price,Discount\r\n0001,0,12.50,\r\n\r\n0002,3,2.50,0\r\n",
    )
    assert sheet == "CSV"
    assert columns == ["Order ID", "Units", "Price", "Discount"]
    assert rows[1] == [
        {"type": "text", "value": "0001"}, {"type": "number", "value": "0"},
        {"type": "number", "value": "12.50"}, {"type": "blank", "value": None},
    ]
    assert rows[2] == [{"type": "blank", "value": None}] * 4
    assert rows[3][0]["value"] == "0002"


def test_xlsx_preserves_sheets_and_uncached_formula_coordinates():
    workbook = Workbook()
    january = workbook.active
    january.title = "January"
    january.append(["Order ID", "Units"])
    january["A3"], january["B3"] = "0001", "=1+2"
    february = workbook.create_sheet("February")
    february.append(["Order ID", "Units"])
    february.append(["0001", 0])
    stream = BytesIO()
    workbook.save(stream)

    sheets = read_workbook("orders.xlsx", stream.getvalue())
    assert [sheet[0] for sheet in sheets] == ["January", "February"]
    assert sheets[0][2][1][1]["type"] == "blank"
    assert sheets[0][2][2][1] == {"type": "formula_unavailable", "value": None, "formula": "=1+2"}
    assert sheets[1][2][1][1] == {"type": "number", "value": "0"}


@pytest.mark.parametrize("payload", [b"ID,id\n1,2", b"ID,,Price\n1,,2", b"ID\n1,2"])
def test_rejects_ambiguous_or_unnamed_columns(payload):
    with pytest.raises(WorkbookError):
        read_workbook("invalid.csv", payload)

"""Exercise lossless CSV/XLSX intake and conservative grain resolution."""

import hashlib
from dataclasses import FrozenInstanceError
from datetime import datetime
from decimal import Decimal
from pathlib import Path

import pytest
from openpyxl import Workbook

from src.ingest import MAX_FILE_BYTES, ingest

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "pos_mg_road.csv"


def test_blueprint_sample_preserves_text_and_flags_ambiguous_dates() -> None:
    before = hashlib.sha256(FIXTURE.read_bytes()).hexdigest()
    result = ingest(FIXTURE)
    sheet, = result.sheets
    assert result.source_file_hash == before == hashlib.sha256(FIXTURE.read_bytes()).hexdigest()
    assert sheet.table == "orders" and sheet.grain_problem is None
    assert (result.n_input, result.n_parsed, result.n_quarantined) == (6, 6, 0)
    assert result == ingest(FIXTURE)
    assert sheet.headers == ("OrderNo", "OrderDate", "Total_Sales", "Status", "Ext_Ref")
    assert [row.values["OrderNo"] for row in sheet.parsed] == [f"P100{i}" for i in range(1, 7)]
    assert sheet.parsed[0].values["OrderDate"] == "03/04/2026"
    assert not sheet.parsed[0].typed_shadows
    assert any(warning.raw_value == "03/04/2026" and warning.row_id == sheet.parsed[0].row_id
               for warning in sheet.date_warnings)
    assert sheet.parsed[-1].values["Total_Sales"] == "INR 600"
    assert sheet.parsed[0].source_row == 2
    with pytest.raises(FrozenInstanceError):
        sheet.parsed[0].row_id = "changed"


def test_csv_keeps_zeroes_unknown_columns_and_quarantines_bad_rows(tmp_path: Path) -> None:
    raw = tmp_path / "orders.csv"
    raw.write_bytes(
        b'external_order_id,placed_at,gross_amount,notes\r\n'
        b'000043,2026-04-03T12:00:00+05:30,1200.00,"line 1\r\nline 2"\r\n'
        b'000044,03/04/2026,INR 600,source text\r\n'
        b'000045,short\r\n'
        b',2026-04-01,100,missing ID\r\n'
        b'"broken"tail,2026-04-01,100,bad quoting\r\n'
        b'\r\n'
    )
    before = raw.read_bytes()
    result = ingest(raw)
    sheet, = result.sheets
    assert (result.n_input, result.n_parsed, result.n_quarantined) == (6, 2, 4)
    first, second = sheet.parsed
    assert (first.source_row, second.source_row) == (2, 4)
    assert first.values["external_order_id"] == "000043"
    assert first.values["notes"] == "line 1\r\nline 2"
    assert first.typed_shadows == {"gross_amount": Decimal("1200.00"),
                                    "placed_at": datetime.fromisoformat("2026-04-03T12:00:00+05:30")}
    assert second.values["gross_amount"] == "INR 600" and not second.typed_shadows
    assert [item.reason.split(":")[0] for item in sheet.quarantined] == [
        "wrong_column_count", "missing_or_unreadable_key", "malformed_csv", "blank_row",
    ]
    assert result.source_file_hash == hashlib.sha256(before).hexdigest()
    assert raw.read_bytes() == before


def test_xlsx_stages_each_sheet_and_preserves_formulas_and_zeroes(tmp_path: Path) -> None:
    path = tmp_path / "orders.xlsx"
    workbook = Workbook()
    orders = workbook.active
    orders.title = "Orders"
    orders.append(["OrderNo", "OrderDate", "Total_Sales", "Note"])
    orders.append(["000012", "03/04/2026", "=SUM(250,350)", None])
    orders.append([7, "04/04/2026", "INR 600", "retained"])
    orders["A3"].number_format = "00000"
    orders.append([None, "06/04/2026", 100])
    outlets = workbook.create_sheet("Outlets")
    outlets.append(["outlet_id", "brand_id", "venue_id", "outlet_name"])
    outlets.append(["001", "002", "003", "Coriander Kitchen"])
    workbook.save(path)
    workbook.close()

    before = hashlib.sha256(path.read_bytes()).hexdigest()
    result = ingest(path)
    order_sheet, outlet_sheet = result.sheets
    assert result.source_file_hash == before == hashlib.sha256(path.read_bytes()).hexdigest()
    assert (result.n_input, result.n_parsed, result.n_quarantined) == (4, 3, 1)
    assert (order_sheet.table, outlet_sheet.table) == ("orders", "outlets")
    assert (order_sheet.source_id != outlet_sheet.source_id)
    first, second = order_sheet.parsed
    assert first.values["OrderNo"] == "000012"
    assert first.values["Total_Sales"] == "=SUM(250,350)" and first.formulas == ("Total_Sales",)
    assert first.values["Note"] == ""
    assert second.values["OrderNo"] == "00007" and second.values["Total_Sales"] == "INR 600"
    assert order_sheet.quarantined[0].reason == "missing_or_unreadable_key: external_order_id"


def test_multiple_matching_grains_require_confirmation(tmp_path: Path) -> None:
    path = tmp_path / "mixed.csv"
    path.write_text("Order ID,OrderDate,Line No,Item\n0001,03/04/2026,01,Lassi\n", encoding="utf-8")
    sheet, = ingest(path).sheets
    assert sheet.table is None and sheet.grain_problem == "ambiguous_grain"
    assert set(sheet.candidates) == {"orders", "order_items"}
    assert sheet.n_input == sheet.n_quarantined == 1
    confirmed, = ingest(path, declared_table="order_items").sheets
    assert confirmed.table == "order_items" and confirmed.n_parsed == 1
    assert confirmed.parsed[0].values["Order ID"] == "0001"


def test_rejects_oversize_and_unsupported_files(tmp_path: Path) -> None:
    path = tmp_path / "oversize.csv"
    with path.open("wb") as handle:
        handle.truncate(MAX_FILE_BYTES + 1)
    with pytest.raises(ValueError, match="25 MB"):
        ingest(path)
    with pytest.raises(ValueError, match=r"\.csv or \.xlsx"):
        ingest(tmp_path / "orders.xlsm")


def test_settlements_require_payout_or_line_evidence(tmp_path: Path) -> None:
    path = tmp_path / "settlements.csv"
    path.write_text("settlement_id,payout\n001,600\n", encoding="utf-8")
    ambiguous, = ingest(path).sheets
    assert ambiguous.table == "settlements" and ambiguous.grain is None
    assert ambiguous.grain_problem == "ambiguous_settlement_grain" and ambiguous.n_quarantined == 1
    payout, = ingest(path, settlement_grain="payout").sheets
    assert payout.grain == "one payout" and payout.n_parsed == 1
    path.write_text("settlement_id,settlement_line_id,payout\n001,01,600\n", encoding="utf-8")
    line, = ingest(path).sheets
    assert line.grain == "one settlement line" and line.n_parsed == 1


def test_confirmed_header_hints_are_scoped_and_preserve_source_values(tmp_path: Path) -> None:
    path = tmp_path / "receipts.csv"
    path.write_text("ReceiptNumber,Date,Time,TotalAmount\n0001,2025-01-01,12:00,9000\n", encoding="utf-8")
    sheet, = ingest(path).sheets
    assert sheet.grain_problem == "unrecognized_grain"
    hints = {"ReceiptNumber": "external_order_id", "Date": "placed_at"}
    with pytest.raises(ValueError, match="require a declared table"):
        ingest(path, header_hints=hints)
    sheet, = ingest(path, declared_table="orders", header_hints=hints).sheets
    receipt, = sheet.parsed
    assert receipt.values["ReceiptNumber"] == "0001"
    assert receipt.values["Time"] == "12:00"
    assert receipt.values["TotalAmount"] == "9000"
    assert receipt.typed_shadows == {}

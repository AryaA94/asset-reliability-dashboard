"""Tests for the Excel export, using the small synthetic database fixture."""

import io

from openpyxl import load_workbook

from asset_reliability import excel_report, pipeline


def test_workbook_contents(db):
    fm = pipeline.build(db)
    data = excel_report.build_workbook(fm, threshold=30, cp=1, cf=5)
    wb = load_workbook(io.BytesIO(data))
    assert wb.sheetnames == ["Read me", "Fleet", "Weibull", "Cost"]

    readme = " ".join(str(c.value) for row in wb["Read me"].iter_rows() for c in row if c.value)
    assert "SIMULATED" in readme and "NOT real prices" in readme

    fleet = wb["Fleet"]
    assert fleet["A1"].value == "Unit"
    assert fleet.max_row == 1 + len(fm.predictions)          # header + one row per test engine
    assert {fleet.cell(r, 2).value for r in range(2, fleet.max_row + 1)} <= {"High", "Watch", "OK"}
    for name in ("Fleet", "Weibull", "Cost"):
        assert len(wb[name]._charts) == 1


def test_risk_column_follows_threshold(db):
    fm = pipeline.build(db)
    wb = load_workbook(io.BytesIO(excel_report.build_workbook(fm, threshold=1e6)))
    assert {wb["Fleet"].cell(r, 2).value for r in range(2, wb["Fleet"].max_row + 1)} == {"High"}

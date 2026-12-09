"""M6: one-click Excel report (fleet table + charts) for reliability teams."""

from __future__ import annotations

import io
from datetime import date

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference, ScatterChart, Series
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

from . import maintenance as mt
from . import pipeline

RISK_FILL = {"High": "F8D7D7", "Watch": "FCE8D2", "OK": "D9F2E6"}
BOLD = Font(bold=True)


def _write_table(ws, df: pd.DataFrame, start_row: int = 1) -> None:
    for j, col in enumerate(df.columns, start=1):
        ws.cell(start_row, j, col).font = BOLD
    for i, row in enumerate(df.itertuples(index=False), start=start_row + 1):
        for j, v in enumerate(row, start=1):
            ws.cell(i, j, v.item() if isinstance(v, np.generic) else v)
    for j, col in enumerate(df.columns, start=1):
        ws.column_dimensions[get_column_letter(j)].width = max(12, len(str(col)) + 2)


def build_workbook(fm: pipeline.FleetModel, threshold: float = 30, cp: float = 1.0, cf: float = 5.0) -> bytes:
    w = fm.weibull
    wb = Workbook()

    # --- Read me ---
    ws = wb.active
    ws.title = "Read me"
    lines = [
        ("Asset Reliability Report", None),
        ("Generated", date.today().isoformat()),
        ("DATA", "SIMULATED: NASA C-MAPSS FD001 turbofan engines. Not real plant or fleet data."),
        ("RUL model", "Gradient boosting, trained on RUL capped at 125 cycles"),
        ("Risk rule", f"High if predicted RUL <= {threshold:g} cycles; Watch if <= {2 * threshold:g}; else OK"),
        ("Cost assumptions", f"Cp = {cp:g}, Cf = {cf:g} (relative units, NOT real prices)"),
        ("True RUL column", "Known only because the data is simulated; a real fleet would not have it"),
    ]
    for i, (k, v) in enumerate(lines, start=1):
        ws.cell(i, 1, k).font = BOLD
        if v is not None:
            ws.cell(i, 2, v)
    ws["A1"].font = Font(bold=True, size=14)
    ws.column_dimensions["A"].width = 20
    ws.column_dimensions["B"].width = 90

    # --- Fleet ---
    table = pipeline.fleet_table(fm, threshold)[
        ["unit", "risk", "predicted_rul", "health_index", "last_cycle", "true_rul", "error"]]
    table.columns = ["Unit", "Risk", "Predicted RUL", "Health index", "Age (cycles)", "True RUL (sim)", "Pred - true"]
    ws = wb.create_sheet("Fleet")
    _write_table(ws, table)
    for i, risk in enumerate(table["Risk"], start=2):
        ws.cell(i, 2).fill = PatternFill("solid", fgColor=RISK_FILL[risk])
    ws.freeze_panes = "A2"
    n = len(table)
    chart = BarChart()
    chart.title = "Predicted RUL by unit (most urgent first)"
    chart.y_axis.title = "Predicted RUL (cycles)"
    chart.x_axis.title = "Unit"
    chart.add_data(Reference(ws, min_col=3, min_row=1, max_row=n + 1), titles_from_data=True)
    chart.set_categories(Reference(ws, min_col=1, min_row=2, max_row=n + 1))
    chart.legend = None
    chart.width, chart.height = 30, 9
    ws.add_chart(chart, "I2")

    # --- Weibull ---
    ws = wb.create_sheet("Weibull")
    params = pd.DataFrame({
        "Quantity": ["Shape beta", "Scale eta (cycles)", "B10 life (cycles)", "Mean life MTTF (cycles)",
                     "Engines in fit (train failures)"],
        "Value": [round(w.beta, 3), round(w.eta, 2), round(w.b10, 2), round(w.mttf, 2), w.n],
    })
    _write_table(ws, params)
    grid = np.arange(0, 401, 10)
    curve = pd.DataFrame({"Age (cycles)": grid, "R(t)": np.round(w.reliability(grid), 5),
                          "Hazard h(t)": np.round(w.hazard(np.maximum(grid, 1)), 6)})
    _write_table(ws, curve, start_row=8)
    sc = ScatterChart()
    sc.title = "Reliability R(t), Weibull fit"
    sc.x_axis.title = "Age (cycles)"
    sc.y_axis.title = "R(t)"
    s = Series(Reference(ws, min_col=2, min_row=8, max_row=8 + len(curve)),
               Reference(ws, min_col=1, min_row=9, max_row=8 + len(curve)), title_from_data=True)
    s.marker.symbol = "none"
    sc.series.append(s)
    sc.legend = None
    ws.add_chart(sc, "E2")

    # --- Cost ---
    ws = wb.create_sheet("Cost")
    opt = mt.optimal_age(w.beta, w.eta, cp, cf)
    summary = pd.DataFrame({
        "Quantity": ["Cp (assumed)", "Cf (assumed)", "Optimal replacement age (cycles)",
                     "Cost per cycle at optimum", "Run-to-failure cost per cycle", "Saving vs run-to-failure"],
        "Value": [cp, cf, "run to failure" if opt.age is None else round(opt.age, 1),
                  round(opt.cost_rate, 6), round(opt.run_to_failure_cost_rate, 6),
                  f"{100 * opt.saving_vs_run_to_failure:.1f}%"],
    })
    _write_table(ws, summary)
    cc = pipeline.cost_curve(w, cp, cf).iloc[::8].round(6)
    cc.columns = ["Replacement age T", "Cost per cycle"]
    _write_table(ws, cc, start_row=9)
    lc = ScatterChart()
    lc.title = f"Expected cost per cycle (Cf/Cp = {cf / cp:.1f}, assumed)"
    lc.x_axis.title = "Replacement age T (cycles)"
    lc.y_axis.title = "Cost per cycle"
    s = Series(Reference(ws, min_col=2, min_row=9, max_row=9 + len(cc)),
               Reference(ws, min_col=1, min_row=10, max_row=9 + len(cc)), title_from_data=True)
    s.marker.symbol = "none"
    lc.series.append(s)
    lc.legend = None
    ws.add_chart(lc, "E2")

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()

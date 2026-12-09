"""M6: write the Excel report to outputs/fleet_report.xlsx.

Usage: python scripts/export_excel.py [--threshold 30] [--cp 1] [--cf 5]
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from asset_reliability import excel_report, pipeline  # noqa: E402

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--threshold", type=float, default=30)
    p.add_argument("--cp", type=float, default=1.0)
    p.add_argument("--cf", type=float, default=5.0)
    a = p.parse_args()
    out = ROOT / "outputs" / "fleet_report.xlsx"
    out.parent.mkdir(exist_ok=True)
    out.write_bytes(excel_report.build_workbook(pipeline.build(), a.threshold, a.cp, a.cf))
    print(f"Wrote {out}")

"""M3: sensor selection, health index, cross-validation and official test-set evaluation.

Usage: python scripts/run_rul.py   (needs data/cmapss.db from build_db.py)
Writes outputs/rul.json, outputs/test_predictions.csv and docs/figures/*.png
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from asset_reliability import rul  # noqa: E402
from asset_reliability import rul_report as rr  # noqa: E402

if __name__ == "__main__":
    res = rr.analyse()
    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    res["predictions"].to_csv(out / "test_predictions.csv", index=False)
    (out / "rul.json").write_text(json.dumps({
        "rul_cap": rul.RUL_CAP,
        "smooth_window": rul.SMOOTH_WINDOW,
        "min_abs_spearman": rul.MIN_ABS_SPEARMAN,
        "gb_params": rul.GB_PARAMS,
        "sensors_kept": res["sensors_kept"],
        "cv_mean": res["cv_summary"].to_dict(orient="records"),
        "test_metrics": res["test_metrics"],
    }, indent=2))
    rr.make_figures(res, ROOT / "docs" / "figures")

    sel = res["selection"]
    print(f"Sensors kept ({len(res['sensors_kept'])}): {', '.join(res['sensors_kept'])}")
    print("Dropped:", ", ".join(f"{r.sensor} ({r.reason})" for r in sel[~sel.keep].itertuples()))
    print("\n5-fold GroupKFold CV on train (engines cut at random points), mean over folds:")
    print(res["cv_summary"].round(2).to_string(index=False))
    print("\nOfficial FD001 test set (100 engines, scored at last observed cycle):")
    for name, m in res["test_metrics"].items():
        print(f"  {name:12s} RMSE = {m['rmse']:6.2f}   NASA score = {m['nasa_score']:9.1f}")

"""M2: Weibull, bootstrap CIs, Kaplan-Meier and the censoring experiment on FD001.

Usage: python scripts/run_reliability.py   (needs data/cmapss.db from build_db.py)
Writes outputs/reliability.json and docs/figures/*.png
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from asset_reliability import reliability_report as rr  # noqa: E402

if __name__ == "__main__":
    result = rr.analyse()
    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    (out / "reliability.json").write_text(json.dumps(rr.public(result), indent=2))
    figs = rr.make_figures(result, ROOT / "docs" / "figures")

    w, ci = result["weibull_train"], result["bootstrap"]["ci95"]
    print("Weibull MLE on 100 FD001 train run-to-failure lifetimes")
    for k in ("beta", "eta", "b10", "mttf"):
        print(f"  {k:5s} = {w[k]:8.2f}   95% bootstrap CI [{ci[k][0]:.2f}, {ci[k][1]:.2f}]")
    ce = result["censoring_experiment"]
    print("Censoring experiment (100 train failures + 100 test engines stopped early)")
    for name in ("naive_stops_as_failures", "censored_mle", "oracle_true_test_lives"):
        f = ce[name]
        print(f"  {name:25s} beta={f['beta']:.2f} eta={f['eta']:.1f} mean life={f['mttf']:.1f}")
    print(f"  KM median (censored) = {ce['km_median_censored']}, KM median (oracle) = {ce['km_median_oracle']}")
    print(f"Wrote {out / 'reliability.json'} and {len(figs)} figures")

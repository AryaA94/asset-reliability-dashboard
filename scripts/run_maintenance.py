"""M4: optimal age-replacement on the FD001 Weibull fit, plus cost-ratio sensitivity.

Usage: python scripts/run_maintenance.py [--cp 1] [--cf 5]
Costs are ASSUMPTIONS in relative units (not real prices). Needs data/cmapss.db.
Writes outputs/maintenance.json and docs/figures/cost_curve.png, cost_sensitivity.png
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from asset_reliability import maintenance as mt  # noqa: E402
from asset_reliability import reliability as rel  # noqa: E402
from asset_reliability import reliability_report as rr  # noqa: E402
from asset_reliability.plotstyle import MUTED, SERIES, new_axes, save  # noqa: E402

RATIOS = [1.5, 2, 3, 5, 10, 20, 50]

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cp", type=float, default=1.0, help="preventive replacement cost (assumed)")
    p.add_argument("--cf", type=float, default=5.0, help="failure replacement cost (assumed)")
    args = p.parse_args()

    lt = rr.lifetimes()
    w = rel.fit_weibull(lt[lt.split == "train"].last_cycle)
    opt = mt.optimal_age(w.beta, w.eta, args.cp, args.cf)
    sens = mt.sensitivity(w.beta, w.eta, RATIOS)

    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    (out / "maintenance.json").write_text(json.dumps({
        "assumptions": {"cp": args.cp, "cf": args.cf, "units": "relative cost units, not real prices"},
        "weibull": {"beta": w.beta, "eta": w.eta},
        "optimal_age": opt.age, "cost_rate": opt.cost_rate,
        "run_to_failure_cost_rate": opt.run_to_failure_cost_rate,
        "saving_vs_run_to_failure": opt.saving_vs_run_to_failure,
        "sensitivity": sens,
    }, indent=2))

    figs = ROOT / "docs" / "figures"
    T = np.linspace(20, 400, 500)
    fig, ax = new_axes(f"Age-replacement cost curve (assumed Cp={args.cp:g}, Cf={args.cf:g})",
                       "Planned replacement age T (cycles)", "Expected cost per cycle")
    ax.plot(T, mt.cost_rate(T, w.beta, w.eta, args.cp, args.cf), color=SERIES[0], linewidth=2)
    ax.axhline(opt.run_to_failure_cost_rate, color=MUTED, linestyle="--", linewidth=1)
    ax.text(T[-1], opt.run_to_failure_cost_rate, "run to failure", color=MUTED, fontsize=9,
            ha="right", va="bottom")
    if opt.age is not None:
        ax.plot([opt.age], [opt.cost_rate], "o", color=SERIES[1], markersize=8)
        ax.annotate(f"optimum T* = {opt.age:.0f} cycles", (opt.age, opt.cost_rate),
                    xytext=(10, 18), textcoords="offset points", color=MUTED, fontsize=9)
    save(fig, figs / "cost_curve.png")

    fig, ax = new_axes("Sensitivity: optimal replacement age vs cost ratio Cf/Cp",
                       "Cost ratio Cf/Cp (log scale)", "Optimal age T* (cycles)")
    finite = [r for r in sens if r["optimal_age"] is not None]
    ax.plot([r["cost_ratio_cf_over_cp"] for r in finite], [r["optimal_age"] for r in finite],
            "-o", color=SERIES[0], linewidth=2, markersize=6)
    ax.set_xscale("log")
    ax.set_xticks(RATIOS, [f"{r:g}" for r in RATIOS])
    ax.axhline(w.mttf, color=MUTED, linestyle="--", linewidth=1)
    ax.text(RATIOS[-1], w.mttf, "Weibull mean life", color=MUTED, fontsize=9, ha="right", va="bottom")
    save(fig, figs / "cost_sensitivity.png")

    print(f"Weibull (train): beta={w.beta:.2f}, eta={w.eta:.1f}")
    print(f"Assumed costs: Cp={args.cp:g}, Cf={args.cf:g} (relative units)")
    if opt.age is None:
        print("No finite optimum: run to failure is cheapest")
    else:
        print(f"Optimal replacement age T* = {opt.age:.1f} cycles")
        print(f"Cost per cycle {opt.cost_rate:.5f} vs run-to-failure {opt.run_to_failure_cost_rate:.5f} "
              f"({100 * opt.saving_vs_run_to_failure:.1f}% lower)")
    print("\nCf/Cp  optimal age  saving vs run-to-failure")
    for r in sens:
        age = "none (RTF)" if r["optimal_age"] is None else f"{r['optimal_age']:.1f}"
        print(f"{r['cost_ratio_cf_over_cp']:5g}  {age:>11s}  {100 * r['saving_vs_run_to_failure']:5.1f}%")

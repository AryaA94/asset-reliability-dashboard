"""M2 analysis on the database: Weibull on run-to-failure lifetimes, Kaplan-Meier
with censored test engines, and a censoring experiment.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import etl
from . import reliability as rel
from .plotstyle import MUTED, SERIES, new_axes, save


def lifetimes(db_path: Path = etl.DEFAULT_DB, dataset: str = "FD001"):
    return etl.read_table(
        "SELECT * FROM v_unit_lifetime WHERE dataset = :ds ORDER BY engine_id", db_path, {"ds": dataset}
    )


def fit_summary(f: rel.WeibullFit) -> dict:
    return {"beta": f.beta, "eta": f.eta, "b10": f.b10, "mttf": f.mttf, "n": f.n, "n_failures": f.n_failures}


def analyse(db_path: Path = etl.DEFAULT_DB, n_boot: int = 1000, seed: int = 42) -> dict:
    lt = lifetimes(db_path)
    train = lt[lt.split == "train"]
    test = lt[lt.split == "test"]

    # 1) Weibull on the 100 run-to-failure train lifetimes.
    main = rel.fit_weibull(train.last_cycle)
    ci = rel.bootstrap_weibull(train.last_cycle, n_boot=n_boot, seed=seed)

    # 2) Censoring experiment. Train engines failed; test engines were stopped early.
    t_all = np.r_[train.last_cycle, test.last_cycle]
    censored = rel.fit_weibull(t_all, np.r_[np.ones(len(train)), np.zeros(len(test))])
    naive = rel.fit_weibull(t_all)                          # wrongly counts stops as failures
    oracle = rel.fit_weibull(np.r_[train.true_life, test.true_life])  # test true life = last cycle + NASA RUL

    km_t, km_s = rel.kaplan_meier(t_all, np.r_[np.ones(len(train)), np.zeros(len(test))])
    oracle_t, oracle_s = rel.kaplan_meier(np.r_[train.true_life, test.true_life], np.ones(len(lt)))

    return {
        "dataset": "FD001",
        "weibull_train": fit_summary(main),
        "bootstrap": {"n_boot": n_boot, "seed": seed, "ci95": ci},
        "censoring_experiment": {
            "censored_mle": fit_summary(censored),
            "naive_stops_as_failures": fit_summary(naive),
            "oracle_true_test_lives": fit_summary(oracle),
            "km_median_censored": rel.km_median(km_t, km_s),
            "km_median_oracle": rel.km_median(oracle_t, oracle_s),
            "naive_mean_of_observed_times": float(t_all.mean()),
            "oracle_mean_life": float(np.r_[train.true_life, test.true_life].mean()),
        },
        "_curves": {"km": (km_t, km_s), "oracle_km": (oracle_t, oracle_s)},
        "_fits": {"main": main, "censored": censored, "naive": naive},
    }


def make_figures(result: dict, out_dir: Path) -> list[Path]:
    main: rel.WeibullFit = result["_fits"]["main"]
    t = np.linspace(1, 400, 400)
    paths = []

    # Reliability curve with bootstrap band (band from the CI corners is not exact; we
    # instead show the empirical train survival as steps for comparison).
    fig, ax = new_axes("FD001 reliability R(t): Weibull fit vs Kaplan-Meier",
                       "Age (cycles)", "Probability of surviving past age t")
    ax.plot(t, main.reliability(t), color=SERIES[0], linewidth=2,
            label=f"Weibull fit, train failures (beta={main.beta:.2f}, eta={main.eta:.1f})")
    km_t, km_s = result["_curves"]["km"]
    ax.step(np.r_[0, km_t], np.r_[1, km_s], where="post", color=SERIES[1], linewidth=1.5,
            label="Kaplan-Meier, train failures + censored test engines")
    ax.axvline(main.b10, color=MUTED, linewidth=1, linestyle="--")
    ax.annotate(f"B10 = {main.b10:.0f} cycles", (main.b10, 0.92), xytext=(6, 0),
                textcoords="offset points", color=MUTED, fontsize=9)
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    paths.append(out_dir / "reliability_curve.png")
    save(fig, paths[-1])

    fig, ax = new_axes("FD001 hazard rate h(t) from the Weibull fit",
                       "Age (cycles)", "Failures per cycle, given survival to t")
    ax.plot(t, main.hazard(t), color=SERIES[0], linewidth=2)
    ax.text(0.02, 0.92, f"beta = {main.beta:.2f} > 1: hazard rises with age (wear-out)",
            transform=ax.transAxes, color=MUTED, fontsize=9)
    paths.append(out_dir / "hazard.png")
    save(fig, paths[-1])

    ce = result["censoring_experiment"]
    labels = ["Naive\n(stops = failures)", "Censored MLE\n(handles censoring)", "Oracle\n(true test lives)"]
    values = [ce["naive_stops_as_failures"]["mttf"], ce["censored_mle"]["mttf"],
              ce["oracle_true_test_lives"]["mttf"]]
    fig, ax = new_axes("Mean life estimate: what ignoring censoring does",
                       "", "Weibull mean life (cycles)", figsize=(7, 3.6))
    bars = ax.bar(labels, values, color=[SERIES[1], SERIES[0], SERIES[2]], width=0.55)
    for b, v in zip(bars, values):
        ax.annotate(f"{v:.0f}", (b.get_x() + b.get_width() / 2, v), xytext=(0, 3),
                    textcoords="offset points", ha="center", color=MUTED, fontsize=9)
    paths.append(out_dir / "censoring_bias.png")
    save(fig, paths[-1])
    return paths


def public(result: dict) -> dict:
    """Drop the private (non-JSON) entries."""
    return {k: v for k, v in result.items() if not k.startswith("_")}

"""M3 analysis on the database: sensor selection, health index, CV and test evaluation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import etl
from . import rul
from .plotstyle import MUTED, SERIES, new_axes, save


def load_split(split: str, db_path: Path = etl.DEFAULT_DB, dataset: str = "FD001") -> pd.DataFrame:
    return etl.read_table(
        """SELECT c.*, u.unit_number, u.true_rul_at_end
           FROM cycles c JOIN units u ON u.engine_id = c.engine_id
           WHERE u.split = :split AND u.dataset = :ds
           ORDER BY c.engine_id, c.cycle""",
        db_path, {"split": split, "ds": dataset},
    )


def prepare(db_path: Path = etl.DEFAULT_DB):
    """Train/test frames with smoothed sensors, plus the sensor-selection table."""
    train = rul.add_train_rul(load_split("train", db_path))
    selection = rul.select_sensors(train)
    sensors = list(selection.loc[selection.keep, "sensor"])
    train = rul.smooth(train, sensors)
    test = rul.smooth(load_split("test", db_path), sensors)
    return train, test, selection, sensors


def fit_models(train: pd.DataFrame, sensors: list[str]) -> dict:
    return {
        "baseline": rul.BaselineModel().fit(train),
        "gb_uncapped": rul.GBModel(sensors, cap=None).fit(train),
        f"gb_cap{rul.RUL_CAP}": rul.GBModel(sensors, cap=rul.RUL_CAP).fit(train),
    }


def predict_test(models: dict, test: pd.DataFrame) -> pd.DataFrame:
    last = rul.last_cycle_rows(test)
    out = last[["engine_id", "unit_number", "cycle", "true_rul_at_end"]].rename(
        columns={"cycle": "last_cycle", "true_rul_at_end": "true_rul"}).reset_index(drop=True)
    for name, m in models.items():
        out[f"pred_{name}"] = m.predict(last)
    out["health_index"] = models[f"gb_cap{rul.RUL_CAP}"].hi.transform(last)
    return out


def analyse(db_path: Path = etl.DEFAULT_DB) -> dict:
    train, test, selection, sensors = prepare(db_path)
    cv = rul.cross_validate(train, sensors)
    models = fit_models(train, sensors)
    preds = predict_test(models, test)
    test_metrics = {
        name: {"rmse": rul.rmse(preds.true_rul, preds[f"pred_{name}"]),
               "nasa_score": rul.nasa_score(preds.true_rul, preds[f"pred_{name}"])}
        for name in models
    }
    cv_summary = cv.groupby("cap")[["rmse", "nasa_score"]].mean().reset_index()
    return {
        "sensors_kept": sensors,
        "selection": selection,
        "cv": cv,
        "cv_summary": cv_summary,
        "test_metrics": test_metrics,
        "predictions": preds,
        "models": models,
        "train": train,
    }


def make_figures(res: dict, out_dir: Path) -> list[Path]:
    paths = []
    preds = res["predictions"]
    best = f"pred_gb_cap{rul.RUL_CAP}"

    fig, ax = new_axes(f"FD001 test set: predicted vs true RUL (gradient boosting, cap {rul.RUL_CAP})",
                       "True RUL (cycles)", "Predicted RUL (cycles)", figsize=(6.4, 5))
    lim = max(preds.true_rul.max(), preds[best].max()) + 10
    ax.plot([0, lim], [0, lim], color=MUTED, linewidth=1, linestyle="--")
    ax.scatter(preds.true_rul, preds[best], s=22, color=SERIES[0], edgecolor="white", linewidth=0.6)
    ax.text(0.02, 0.95, "dashed line = perfect prediction; above it = late (riskier)",
            transform=ax.transAxes, color=MUTED, fontsize=9)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    paths.append(out_dir / "rul_pred_vs_true.png")
    save(fig, paths[-1])

    sel = res["selection"].dropna(subset=["spearman_rul"]).sort_values("spearman_rul", key=abs)
    fig, ax = new_axes("Sensor selection: |Spearman correlation| with RUL (train)",
                       "|Spearman rho|", "", figsize=(7, 4.6))
    colors = [SERIES[0] if k else MUTED for k in sel.keep]
    ax.barh(sel.sensor, sel.spearman_rul.abs(), color=colors, height=0.6)
    ax.axvline(rul.MIN_ABS_SPEARMAN, color=MUTED, linestyle="--", linewidth=1)
    ax.text(rul.MIN_ABS_SPEARMAN + 0.01, 0.2, "keep threshold", color=MUTED, fontsize=9)
    paths.append(out_dir / "sensor_selection.png")
    save(fig, paths[-1])

    train = res["train"]
    hi_model = res["models"][f"gb_cap{rul.RUL_CAP}"].hi
    fig, ax = new_axes("Health index over life, three train engines", "Cycle", "Health index (1 = new, 0 = failed)")
    for color, e in zip(SERIES, [1, 2, 3]):
        g = train[train.engine_id == e]
        ax.plot(g.cycle, hi_model.transform(g), color=color, linewidth=1.6, label=f"engine {e}")
    ax.legend(frameon=False, fontsize=9)
    paths.append(out_dir / "health_index.png")
    save(fig, paths[-1])
    return paths

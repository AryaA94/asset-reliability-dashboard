"""Shared loading for the dashboard and the Excel export.

ensure_data() makes the app work from a clean clone (e.g. on Streamlit Cloud):
it downloads the verified data and builds the database if they are missing.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import download, etl, maintenance, rul
from . import reliability as rel
from . import reliability_report, rul_report


def ensure_data(db_path: Path = etl.DEFAULT_DB) -> Path:
    if not db_path.exists():
        if not (etl.DEFAULT_RAW / "train_FD001.txt").exists():
            download.download_cmapss(etl.DEFAULT_RAW.parent)
        etl.build_database(etl.DEFAULT_RAW, db_path)
    return db_path


def risk_flag(pred_rul, threshold: float) -> list[str]:
    """High if predicted RUL <= threshold, Watch if <= 2x threshold, else OK."""
    pred = np.asarray(pred_rul, float)
    return np.where(pred <= threshold, "High", np.where(pred <= 2 * threshold, "Watch", "OK")).tolist()


@dataclass
class FleetModel:
    weibull: rel.WeibullFit
    lifetimes: pd.DataFrame
    train: pd.DataFrame
    test: pd.DataFrame
    sensors: list[str]
    model: rul.GBModel
    predictions: pd.DataFrame

    def engine_history(self, engine_id: int) -> pd.DataFrame:
        """All cycles of one test engine with health index and predicted RUL at each cycle."""
        g = self.test[self.test.engine_id == engine_id].copy()
        g["health_index"] = self.model.hi.transform(g)
        g["predicted_rul"] = self.model.predict(g)
        last = g.cycle.max()
        g["true_rul"] = g.true_rul_at_end + last - g.cycle
        return g


def build(db_path: Path = etl.DEFAULT_DB) -> FleetModel:
    ensure_data(db_path)
    lt = reliability_report.lifetimes(db_path)
    w = rel.fit_weibull(lt[lt.split == "train"].last_cycle)
    train, test, _, sensors = rul_report.prepare(db_path)
    model = rul.GBModel(sensors, cap=rul.RUL_CAP).fit(train)
    last = rul.last_cycle_rows(test)
    preds = pd.DataFrame({
        "engine_id": last.engine_id.to_numpy(),
        "unit": last.unit_number.to_numpy(),
        "last_cycle": last.cycle.to_numpy(),
        "predicted_rul": np.round(model.predict(last), 1),
        "health_index": np.round(model.hi.transform(last), 3),
        "true_rul": last.true_rul_at_end.to_numpy(),
    })
    return FleetModel(w, lt, train, test, sensors, model, preds)


def fleet_table(fm: FleetModel, threshold: float) -> pd.DataFrame:
    t = fm.predictions.copy()
    t["risk"] = risk_flag(t.predicted_rul, threshold)
    t["error"] = (t.predicted_rul - t.true_rul).round(1)
    return t.sort_values("predicted_rul").reset_index(drop=True)


def cost_curve(w: rel.WeibullFit, cp: float, cf: float, t_max: float = 400) -> pd.DataFrame:
    T = np.linspace(10, t_max, 400)
    return pd.DataFrame({"age": T, "cost_per_cycle": maintenance.cost_rate(T, w.beta, w.eta, cp, cf)})

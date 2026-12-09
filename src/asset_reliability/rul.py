"""M3: sensor selection, smoothing, health index and RUL models.

Everything is fitted on the train (run-to-failure) engines only. The official
test set is used once, at the end, for RMSE and the NASA score.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from .etl import SENSOR_COLS

RUL_CAP = 125          # cycles; see README "RUL cap" for why
SMOOTH_WINDOW = 5      # trailing cycles
MIN_ABS_SPEARMAN = 0.1 # fixed before modelling: drop only sensors with almost no trend
GB_PARAMS = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, random_state=0)


# ---------- metrics ----------

def rmse(y_true, y_pred) -> float:
    d = np.asarray(y_pred, float) - np.asarray(y_true, float)
    return float(np.sqrt(np.mean(d**2)))


def nasa_score(y_true, y_pred) -> float:
    """PHM08 asymmetric score (lower is better).

    d = predicted - true. Late predictions (d > 0: we think the engine has more
    life than it does) are penalised harder (divide by 10) than early ones
    (divide by 13), because a late call can mean an in-service failure.
    """
    d = np.asarray(y_pred, float) - np.asarray(y_true, float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


# ---------- data preparation ----------

def add_train_rul(df: pd.DataFrame) -> pd.DataFrame:
    """RUL at each cycle of a run-to-failure engine = its last cycle - cycle."""
    out = df.copy()
    out["life"] = out.groupby("engine_id").cycle.transform("max")
    out["rul"] = out["life"] - out["cycle"]
    return out


def select_sensors(train: pd.DataFrame) -> pd.DataFrame:
    """Score every sensor and decide which to keep.

    Rule 1: drop sensors with <= 2 distinct values (constant or on/off: no trend).
    Rule 2: keep the rest only if |Spearman correlation with RUL| >= MIN_ABS_SPEARMAN.
    """
    rows = []
    for s in SENSOR_COLS:
        n_unique = train[s].nunique()
        rho = train[s].corr(train["rul"], method="spearman") if n_unique > 2 else np.nan
        keep = bool(n_unique > 2 and abs(rho) >= MIN_ABS_SPEARMAN)
        reason = "constant or two-valued" if n_unique <= 2 else ("kept" if keep else "weak trend")
        rows.append({"sensor": s, "n_unique": int(n_unique), "spearman_rul": rho, "keep": keep, "reason": reason})
    return pd.DataFrame(rows)


def smooth(df: pd.DataFrame, sensors: list[str], window: int = SMOOTH_WINDOW) -> pd.DataFrame:
    """Trailing rolling mean per engine (uses only current and past cycles)."""
    out = df.sort_values(["engine_id", "cycle"]).copy()
    out[sensors] = (
        out.groupby("engine_id")[sensors]
        .rolling(window, min_periods=1).mean()
        .reset_index(level=0, drop=True)
    )
    return out


# ---------- health index ----------

@dataclass
class HealthIndex:
    """Linear map from standardised sensors to 'fraction of life remaining'.

    HI is about 1 for a new engine and falls toward 0 at failure.
    """
    sensors: list[str]
    scaler: StandardScaler = field(default_factory=StandardScaler)
    model: LinearRegression = field(default_factory=LinearRegression)

    def fit(self, train: pd.DataFrame) -> "HealthIndex":
        target = train["rul"] / train["life"]
        self.model.fit(self.scaler.fit_transform(train[self.sensors]), target)
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        return np.clip(self.model.predict(self.scaler.transform(df[self.sensors])), 0, 1)


# ---------- models ----------

class BaselineModel:
    """Predicted RUL = mean train life - current age (never below 0)."""

    def fit(self, train: pd.DataFrame) -> "BaselineModel":
        self.mean_life = float(train.groupby("engine_id").life.first().mean())
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.maximum(self.mean_life - df["cycle"].to_numpy(float), 0)


@dataclass
class GBModel:
    """Gradient boosting on smoothed sensors + age + health index."""
    sensors: list[str]
    cap: int | None = RUL_CAP

    def features(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[self.sensors].copy()
        X["cycle"] = df["cycle"].to_numpy()
        X["health_index"] = self.hi.transform(df)
        return X

    def fit(self, train: pd.DataFrame) -> "GBModel":
        self.hi = HealthIndex(self.sensors).fit(train)
        y = train["rul"] if self.cap is None else train["rul"].clip(upper=self.cap)
        self.model = HistGradientBoostingRegressor(**GB_PARAMS).fit(self.features(train), y)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        # Boosting can overshoot its training range slightly; clip to [0, cap].
        return np.clip(self.model.predict(self.features(df)), 0, self.cap)


def last_cycle_rows(df: pd.DataFrame) -> pd.DataFrame:
    """The final observed row of each engine (where a test prediction is made)."""
    return df.sort_values("cycle").groupby("engine_id").tail(1).sort_values("engine_id")


def cross_validate(train: pd.DataFrame, sensors: list[str], caps=(None, 100, RUL_CAP, 150),
                   n_splits: int = 5) -> pd.DataFrame:
    """GroupKFold by engine on the train set.

    Each fold's held-out engines are cut at a random cycle (like the test set) and
    scored at that cut point against their true RUL, so engines never leak between folds.
    """
    rng = np.random.default_rng(0)
    rows = []
    for fold, (tr_idx, va_idx) in enumerate(GroupKFold(n_splits).split(train, groups=train.engine_id)):
        tr, va = train.iloc[tr_idx], train.iloc[va_idx]
        cut = {e: rng.integers(int(0.1 * g.cycle.max()), g.cycle.max() + 1)
               for e, g in va.groupby("engine_id")}
        va_last = va[va.cycle == va.engine_id.map(cut)]
        for cap in caps:
            pred = GBModel(sensors, cap).fit(tr).predict(va_last)
            rows.append({"fold": fold, "cap": "none" if cap is None else cap,
                         "rmse": rmse(va_last.rul, pred), "nasa_score": nasa_score(va_last.rul, pred)})
        base = BaselineModel().fit(tr).predict(va_last)
        rows.append({"fold": fold, "cap": "baseline", "rmse": rmse(va_last.rul, base),
                     "nasa_score": nasa_score(va_last.rul, base)})
    return pd.DataFrame(rows)

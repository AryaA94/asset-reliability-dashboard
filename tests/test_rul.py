"""Tests for the RUL pipeline pieces, on small synthetic data."""

import numpy as np
import pandas as pd
import pytest

from asset_reliability import rul


def test_rmse_hand_example():
    assert rul.rmse([10, 20], [13, 16]) == pytest.approx(np.sqrt((9 + 16) / 2))


def test_nasa_score_is_asymmetric():
    late = rul.nasa_score([50], [60])    # 10 cycles too late
    early = rul.nasa_score([50], [40])   # 10 cycles too early
    assert late == pytest.approx(np.exp(1) - 1)
    assert early == pytest.approx(np.exp(10 / 13) - 1)
    assert late > early
    assert rul.nasa_score([5, 7], [5, 7]) == 0


def make_fleet(n_engines=12, seed=0):
    """Engines whose s2 rises toward failure, s1 constant, s6 two-valued, s3 pure noise."""
    rng = np.random.default_rng(seed)
    rows = []
    for e in range(1, n_engines + 1):
        life = int(rng.integers(80, 160))
        for c in range(1, life + 1):
            r = {f"s{i}": 0.0 for i in range(1, 22)}
            r.update(engine_id=e, cycle=c)
            r["s1"] = 1.0
            r["s6"] = float(c % 2)
            r["s2"] = c / life + rng.normal(0, 0.02)
            r["s3"] = rng.normal()
            for i in range(4, 22):
                if i != 6:
                    r[f"s{i}"] = (c / life) * i + rng.normal(0, 0.05)
            rows.append(r)
    return rul.add_train_rul(pd.DataFrame(rows))


def test_add_train_rul_counts_down_to_zero():
    df = make_fleet(2)
    for _, g in df.groupby("engine_id"):
        assert g.rul.iloc[-1] == 0
        assert g.rul.iloc[0] == g.life.iloc[0] - 1


def test_sensor_selection_drops_flat_and_noise():
    sel = rul.select_sensors(make_fleet()).set_index("sensor")
    assert not sel.loc["s1", "keep"] and sel.loc["s1", "reason"] == "constant or two-valued"
    assert not sel.loc["s6", "keep"]
    assert sel.loc["s2", "keep"]
    assert not sel.loc["s3", "keep"] and sel.loc["s3", "reason"] == "weak trend"


def test_smoothing_is_trailing_and_per_engine():
    df = pd.DataFrame({"engine_id": [1, 1, 1, 2, 2], "cycle": [1, 2, 3, 1, 2],
                       "s2": [1.0, 3.0, 5.0, 100.0, 200.0]})
    out = rul.smooth(df, ["s2"], window=2)
    assert list(out.s2) == [1.0, 2.0, 4.0, 100.0, 150.0]   # engine 2 never sees engine 1


def test_health_index_falls_with_age():
    df = make_fleet()
    hi = rul.HealthIndex(["s2", "s4", "s5"]).fit(df).transform(df)
    df["hi"] = hi
    first, last = df[df.cycle == 1].hi.mean(), df[df.rul == 0].hi.mean()
    assert first > 0.8 and last < 0.2
    assert hi.min() >= 0 and hi.max() <= 1


def test_cap_limits_predictions():
    df = make_fleet()
    m = rul.GBModel(["s2", "s4", "s5"], cap=50).fit(df)
    assert m.predict(df).max() <= 50 + 1e-6


def test_gb_beats_baseline_on_synthetic_degradation():
    train, test = make_fleet(30, seed=1), make_fleet(10, seed=2)
    test_last = test[test.cycle == (test.life * 0.6).astype(int)]
    gb = rul.GBModel(["s2", "s4", "s5"], cap=None).fit(train).predict(test_last)
    base = rul.BaselineModel().fit(train).predict(test_last)
    assert rul.rmse(test_last.rul, gb) < rul.rmse(test_last.rul, base)


def test_baseline_never_negative():
    df = make_fleet(3)
    m = rul.BaselineModel().fit(df)
    assert m.predict(pd.DataFrame({"cycle": [1, 10_000]})).min() == 0

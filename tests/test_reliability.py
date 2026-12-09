"""Tests for the reliability statistics, using cases with known answers."""

import numpy as np
import pytest
from lifelines import KaplanMeierFitter, WeibullFitter

from asset_reliability import reliability as rel


def simulate(beta, eta, n, seed=0):
    return eta * np.random.default_rng(seed).weibull(beta, n)


def test_mle_recovers_known_parameters():
    t = simulate(beta=3.0, eta=200.0, n=20000)
    f = rel.fit_weibull(t)
    assert f.beta == pytest.approx(3.0, rel=0.03)
    assert f.eta == pytest.approx(200.0, rel=0.01)


def test_mle_matches_lifelines_with_censoring():
    rng = np.random.default_rng(1)
    t = simulate(2.5, 150.0, 300, seed=2)
    censor_at = rng.uniform(50, 300, t.size)
    obs = np.minimum(t, censor_at)
    event = t <= censor_at
    ours = rel.fit_weibull(obs, event)
    ll = WeibullFitter().fit(obs, event)
    assert ours.beta == pytest.approx(ll.rho_, rel=1e-3)
    assert ours.eta == pytest.approx(ll.lambda_, rel=1e-3)


def test_closed_forms():
    # beta = 1 is the exponential distribution: MTTF = eta, hazard constant 1/eta.
    assert rel.mttf(1.0, 100.0) == pytest.approx(100.0)
    assert rel.hazard([10, 50, 90], 1.0, 100.0) == pytest.approx([0.01] * 3)
    # B10 = eta * (-ln 0.9)^(1/beta)
    assert rel.b_life(0.10, 2.0, 100.0) == pytest.approx(100 * np.sqrt(-np.log(0.9)))
    # R(eta) = exp(-1) for any beta
    assert rel.reliability(100.0, 3.7, 100.0) == pytest.approx(np.exp(-1))
    # 10% failed by B10
    f = rel.WeibullFit(2.0, 100.0, 1, 1)
    assert 1 - f.reliability(f.b10) == pytest.approx(0.10)


def test_hazard_shape_follows_beta():
    t = np.array([10.0, 100.0])
    assert np.diff(rel.hazard(t, 0.5, 100))[0] < 0   # early failures: falling hazard
    assert np.diff(rel.hazard(t, 3.0, 100))[0] > 0   # wear-out: rising hazard


def test_ignoring_censoring_biases_life_low():
    # Independent (random) censoring: each unit is stopped at a random time C
    # unrelated to its failure time; we see min(T, C) and whether it failed.
    t = simulate(3.0, 200.0, 4000, seed=3)
    c = np.random.default_rng(4).uniform(0, 400, t.size)
    obs, event = np.minimum(t, c), t <= c
    proper = rel.fit_weibull(obs, event)
    naive = rel.fit_weibull(obs)              # treats every stop as a failure
    assert proper.eta == pytest.approx(200.0, rel=0.03)
    assert proper.beta == pytest.approx(3.0, rel=0.06)
    assert naive.eta < 0.9 * proper.eta


def test_kaplan_meier_hand_example():
    # times 1,2(censored),3,3,4 ; at t=1: 5 at risk, 1 fails -> 0.8
    # t=3: 3 at risk, 2 fail -> 0.8 * 1/3 ; t=4: 1 at risk, 1 fails -> 0
    times, s = rel.kaplan_meier([1, 2, 3, 3, 4], [1, 0, 1, 1, 1])
    assert list(times) == [1, 3, 4]
    assert s == pytest.approx([0.8, 0.8 / 3, 0.0])
    assert rel.km_median(times, s) == 3.0


def test_kaplan_meier_matches_lifelines():
    rng = np.random.default_rng(5)
    t = rng.integers(1, 50, 200).astype(float)
    e = rng.uniform(size=200) < 0.6
    times, s = rel.kaplan_meier(t, e)
    km = KaplanMeierFitter().fit(t, e)
    assert s == pytest.approx(km.survival_function_at_times(times).values)


def test_bootstrap_interval_contains_estimate():
    t = simulate(2.0, 100.0, 100, seed=6)
    f = rel.fit_weibull(t)
    ci = rel.bootstrap_weibull(t, n_boot=200, seed=0)
    assert ci["beta"][0] < f.beta < ci["beta"][1]
    assert ci["eta"][0] < f.eta < ci["eta"][1]


def test_fit_needs_a_failure():
    with pytest.raises(ValueError):
        rel.fit_weibull([10, 20], [0, 0])

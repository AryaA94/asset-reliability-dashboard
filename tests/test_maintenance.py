"""Tests for the age-replacement cost model."""

import numpy as np
import pytest
from scipy import integrate

from asset_reliability import maintenance as mt
from asset_reliability import reliability as rel


@pytest.mark.parametrize("beta,eta,T", [(1.0, 100, 50), (2.5, 200, 150), (4.4, 225, 400), (0.7, 50, 10)])
def test_cycle_length_closed_form_matches_numeric(beta, eta, T):
    numeric, _ = integrate.quad(lambda t: rel.reliability(t, beta, eta), 0, T)
    assert mt.expected_cycle_length(T, beta, eta) == pytest.approx(numeric, rel=1e-8)


def test_cost_rate_tends_to_run_to_failure():
    beta, eta, cf = 3.0, 100.0, 10.0
    assert mt.cost_rate(1e4, beta, eta, 1.0, cf) == pytest.approx(mt.run_to_failure_cost_rate(beta, eta, cf))


def test_random_failures_have_no_finite_optimum():
    # beta = 1: an old unit is as good as a new one, so early replacement never pays.
    o = mt.optimal_age(1.0, 100.0, cp=1.0, cf=50.0)
    assert o.age is None
    assert o.saving_vs_run_to_failure == 0


def test_failure_cheaper_than_prevention_means_run_to_failure():
    assert mt.optimal_age(3.0, 100.0, cp=5.0, cf=1.0).age is None


def test_optimum_matches_brute_force():
    beta, eta, cp, cf = 3.0, 100.0, 1.0, 10.0
    grid = np.linspace(1, 300, 300_000)
    brute = grid[np.argmin(mt.cost_rate(grid, beta, eta, cp, cf))]
    o = mt.optimal_age(beta, eta, cp, cf)
    assert o.age == pytest.approx(brute, abs=0.01)
    assert o.cost_rate < o.run_to_failure_cost_rate


def test_costlier_failures_mean_earlier_replacement():
    rows = mt.sensitivity(4.0, 200.0, [2, 5, 10, 20])
    ages = [r["optimal_age"] for r in rows]
    assert all(a is not None for a in ages)
    assert ages == sorted(ages, reverse=True)


def test_only_ratio_matters():
    a = mt.optimal_age(3.0, 100.0, 1.0, 8.0).age
    b = mt.optimal_age(3.0, 100.0, 250.0, 2000.0).age
    assert a == pytest.approx(b, rel=1e-4)


def test_rejects_non_positive_costs():
    with pytest.raises(ValueError):
        mt.optimal_age(3.0, 100.0, 0.0, 5.0)

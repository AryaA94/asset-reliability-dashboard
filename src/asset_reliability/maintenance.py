"""M4: age-replacement policy on a fitted Weibull.

Policy: replace a unit preventively at age T, or correctively if it fails first.
Long-run expected cost per unit time (renewal-reward theorem):

    C(T) = [Cp * R(T) + Cf * (1 - R(T))] / integral_0^T R(t) dt

Cp = preventive replacement cost, Cf = failure (corrective) cost. The costs are
user inputs and assumptions, not real prices; only their ratio Cf/Cp matters
for the optimal age.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize, special

from . import reliability as rel


def expected_cycle_length(T, beta: float, eta: float):
    """Mean time between replacements = integral of R(t) from 0 to T.

    Closed form: eta * Gamma(1 + 1/beta) * P(1/beta, (T/eta)^beta),
    where P is the regularised lower incomplete gamma function.
    """
    T = np.asarray(T, dtype=float)
    return eta * special.gamma(1 + 1 / beta) * special.gammainc(1 / beta, (T / eta) ** beta)


def cost_rate(T, beta: float, eta: float, cp: float, cf: float):
    """Expected cost per unit time when replacing at age T."""
    r = rel.reliability(T, beta, eta)
    return (cp * r + cf * (1 - r)) / expected_cycle_length(T, beta, eta)


def run_to_failure_cost_rate(beta: float, eta: float, cf: float) -> float:
    """Cost per unit time if we never replace early: Cf / MTTF."""
    return cf / rel.mttf(beta, eta)


@dataclass(frozen=True)
class Optimum:
    age: float | None          # None = no finite optimum: run to failure
    cost_rate: float
    run_to_failure_cost_rate: float

    @property
    def saving_vs_run_to_failure(self) -> float:
        """Fractional saving per unit time compared with run-to-failure."""
        return 1 - self.cost_rate / self.run_to_failure_cost_rate


def optimal_age(beta: float, eta: float, cp: float, cf: float, upper_factor: float = 5.0) -> Optimum:
    """Find the replacement age T* that minimises cost_rate.

    Uses a coarse grid to find the basin, then a bounded scalar search. If the
    best cost is not below run-to-failure (e.g. beta <= 1, or Cf <= Cp),
    reports age=None.
    """
    if cp <= 0 or cf <= 0:
        raise ValueError("costs must be positive")
    rtf = run_to_failure_cost_rate(beta, eta, cf)
    grid = np.linspace(eta * 1e-3, eta * upper_factor, 4000)
    costs = cost_rate(grid, beta, eta, cp, cf)
    i = int(np.argmin(costs))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, grid.size - 1)]
    res = optimize.minimize_scalar(lambda t: cost_rate(t, beta, eta, cp, cf), bounds=(lo, hi), method="bounded")
    best_t, best_c = float(res.x), float(res.fun)
    if best_c >= rtf * (1 - 1e-6) or i >= grid.size - 2:
        return Optimum(None, rtf, rtf)
    return Optimum(best_t, best_c, rtf)


def sensitivity(beta: float, eta: float, ratios, cp: float = 1.0) -> list[dict]:
    """Optimal age and saving for several cost ratios Cf/Cp."""
    rows = []
    for k in ratios:
        o = optimal_age(beta, eta, cp, cp * k)
        rows.append({
            "cost_ratio_cf_over_cp": float(k),
            "optimal_age": o.age,
            "cost_rate": o.cost_rate,
            "run_to_failure_cost_rate": o.run_to_failure_cost_rate,
            "saving_vs_run_to_failure": o.saving_vs_run_to_failure,
        })
    return rows

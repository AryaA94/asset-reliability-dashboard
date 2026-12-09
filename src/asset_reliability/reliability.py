"""Failure-time statistics: Weibull MLE (with right-censoring), bootstrap CIs,
B10 life, MTTF, R(t), hazard, and Kaplan-Meier.

Weibull parameterisation: shape beta, scale eta,
    R(t) = exp(-(t/eta)^beta),  h(t) = (beta/eta) * (t/eta)^(beta-1).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize, special


@dataclass(frozen=True)
class WeibullFit:
    beta: float   # shape
    eta: float    # scale (characteristic life: 63.2% have failed by t = eta)
    n: int
    n_failures: int

    def reliability(self, t):
        return reliability(t, self.beta, self.eta)

    def hazard(self, t):
        return hazard(t, self.beta, self.eta)

    @property
    def b10(self) -> float:
        return b_life(0.10, self.beta, self.eta)

    @property
    def mttf(self) -> float:
        return mttf(self.beta, self.eta)


def reliability(t, beta: float, eta: float):
    """Probability of surviving past t."""
    t = np.asarray(t, dtype=float)
    return np.exp(-((t / eta) ** beta))


def hazard(t, beta: float, eta: float):
    """Instantaneous failure rate at age t, given survival to t."""
    t = np.asarray(t, dtype=float)
    return (beta / eta) * (t / eta) ** (beta - 1)


def b_life(p: float, beta: float, eta: float) -> float:
    """Age by which a fraction p of units have failed (p=0.10 -> B10 life)."""
    return eta * (-np.log(1 - p)) ** (1 / beta)


def mttf(beta: float, eta: float) -> float:
    """Mean time to failure = eta * Gamma(1 + 1/beta).

    For a non-repairable unit (an engine run to failure once) this is the
    quantity people often call MTBF.
    """
    return eta * special.gamma(1 + 1 / beta)


def weibull_loglik(beta: float, eta: float, t, event) -> float:
    """Log-likelihood with right-censoring.

    Failures contribute the density f(t); censored units contribute R(t),
    i.e. "it survived at least this long".
    """
    t = np.asarray(t, dtype=float)
    d = np.asarray(event, dtype=bool)
    z = t / eta
    log_f = np.log(beta) - np.log(eta) + (beta - 1) * np.log(z) - z**beta
    log_r = -(z**beta)
    return float(np.sum(np.where(d, log_f, log_r)))


def fit_weibull(t, event=None) -> WeibullFit:
    """Maximum-likelihood Weibull fit. event[i] = 1 for failure, 0 for censored."""
    t = np.asarray(t, dtype=float)
    event = np.ones_like(t, dtype=bool) if event is None else np.asarray(event, dtype=bool)
    if np.any(t <= 0):
        raise ValueError("times must be positive")
    if event.sum() == 0:
        raise ValueError("need at least one failure to fit a Weibull")

    # Optimise over log-parameters so beta and eta stay positive.
    def neg_ll(x):
        return -weibull_loglik(np.exp(x[0]), np.exp(x[1]), t, event)

    x0 = np.array([0.0, np.log(t.mean())])
    res = optimize.minimize(neg_ll, x0, method="Nelder-Mead",
                            options={"xatol": 1e-10, "fatol": 1e-10, "maxiter": 20000})
    if not res.success:
        raise RuntimeError(f"Weibull fit did not converge: {res.message}")
    beta, eta = np.exp(res.x)
    return WeibullFit(float(beta), float(eta), int(t.size), int(event.sum()))


def bootstrap_weibull(t, event=None, n_boot: int = 1000, seed: int = 42, level: float = 0.95) -> dict:
    """Percentile bootstrap: resample units with replacement and refit.

    Returns {name: (low, high)} for beta, eta, b10 and mttf.
    """
    t = np.asarray(t, dtype=float)
    event = np.ones_like(t, dtype=bool) if event is None else np.asarray(event, dtype=bool)
    rng = np.random.default_rng(seed)
    draws = {"beta": [], "eta": [], "b10": [], "mttf": []}
    for _ in range(n_boot):
        idx = rng.integers(0, t.size, t.size)
        if event[idx].sum() == 0:
            continue
        f = fit_weibull(t[idx], event[idx])
        draws["beta"].append(f.beta)
        draws["eta"].append(f.eta)
        draws["b10"].append(f.b10)
        draws["mttf"].append(f.mttf)
    alpha = (1 - level) / 2
    return {k: (float(np.quantile(v, alpha)), float(np.quantile(v, 1 - alpha))) for k, v in draws.items()}


def kaplan_meier(t, event):
    """Kaplan-Meier survival estimate.

    Returns (times, survival) at each distinct failure time. At each failure
    time S is multiplied by (1 - failures / units still at risk); censored
    units leave the risk set without lowering S.
    """
    t = np.asarray(t, dtype=float)
    d = np.asarray(event, dtype=bool)
    times = np.unique(t[d])
    surv, s = [], 1.0
    for u in times:
        at_risk = np.sum(t >= u)
        failures = np.sum((t == u) & d)
        s *= 1 - failures / at_risk
        surv.append(s)
    return times, np.array(surv)


def km_median(times, surv) -> float | None:
    """First time the KM curve drops to 0.5 or below (None if it never does)."""
    below = np.nonzero(surv <= 0.5)[0]
    return float(times[below[0]]) if below.size else None

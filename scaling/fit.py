"""Fitting code for the scaling study.

Approach 2 (IsoFLOP profiles, Hoffmann et al. 2022, section 3.2)
    For each compute budget C, fit a parabola to final loss as a function of log N and
    take its vertex as N_opt(C); D_opt(C) = C / (6 N_opt). Then fit power laws
    N_opt = k_N C^a and D_opt = k_D C^b by least squares in log-log space. Because
    D_opt = C / (6 N_opt), b = 1 - a exactly; both are reported anyway.

Approach 3 (parametric loss, section 3.3)
    L(N, D) = E + A / N^alpha + B / D^beta, fitted by minimizing the Huber loss
    (delta = 1e-3) between log L_hat and log L, computed stably as
    log L_hat = logsumexp(a - alpha log N, b - beta log D, e) with A = e^a, B = e^b, E = e^e,
    with L-BFGS started from a grid of initial points (the paper's procedure). Minimizing
    L(N, D) subject to 6 N D = C gives
        N_opt = G (C / 6)^(beta / (alpha + beta)),  G = (alpha A / (beta B))^(1 / (alpha + beta)),
    so this approach also implies exponents a = beta / (alpha + beta), b = alpha / (alpha + beta).

Uncertainty
    Both approaches are refitted on bootstrap resamples of the runs (resampling runs within
    each budget for approach 2, all runs for approach 3); the 5th-95th percentiles of the
    refitted exponents are reported.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

# ---------------------------------------------------------------- approach 2


@dataclass
class Parabola:
    coef: np.ndarray  # loss = c0 x^2 + c1 x + c2, x = log10 N

    @property
    def log10_n_opt(self) -> float:
        return -self.coef[1] / (2 * self.coef[0])

    @property
    def n_opt(self) -> float:
        return 10 ** self.log10_n_opt

    @property
    def loss_opt(self) -> float:
        return float(np.polyval(self.coef, self.log10_n_opt))

    @property
    def convex(self) -> bool:
        return self.coef[0] > 0


def fit_parabola(n: np.ndarray, loss: np.ndarray) -> Parabola:
    return Parabola(np.polyfit(np.log10(n), loss, 2))


def fit_power_law(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """y = k x^a by least squares on log y vs log x. Returns (k, a)."""
    a, logk = np.polyfit(np.log(x), np.log(y), 1)
    return float(np.exp(logk)), float(a)


def isoflop_fit(budgets: np.ndarray, n: np.ndarray, loss: np.ndarray) -> dict:
    """budgets, n, loss: one entry per run. Returns per-budget optima and power laws."""
    cs = np.unique(budgets)
    n_opt, l_opt = [], []
    for c in cs:
        m = budgets == c
        p = fit_parabola(n[m], loss[m])
        if not p.convex:
            raise ValueError(f"isoFLOP profile at C={c:g} is not convex")
        n_opt.append(p.n_opt)
        l_opt.append(p.loss_opt)
    n_opt, l_opt = np.array(n_opt), np.array(l_opt)
    d_opt = cs / (6 * n_opt)
    kn, a = fit_power_law(cs, n_opt)
    kd, b = fit_power_law(cs, d_opt)
    return {"budgets": cs, "n_opt": n_opt, "d_opt": d_opt, "loss_opt": l_opt,
            "k_n": kn, "a": a, "k_d": kd, "b": b}


def bootstrap_isoflop(budgets, n, loss, reps: int = 1000, seed: int = 0) -> dict:
    """Resample runs within each budget (keeping at least 3 distinct sizes, the minimum
    for a parabola), refit everything; return the refitted exponents."""
    rng = np.random.default_rng(seed)
    cs = np.unique(budgets)
    idx_by_c = [np.flatnonzero(budgets == c) for c in cs]
    a_s, b_s, fails = [], [], 0
    for _ in range(reps):
        take = []
        for idx in idx_by_c:
            while True:
                s = rng.choice(idx, size=len(idx), replace=True)
                if len(np.unique(n[s])) >= 3:
                    break
            take.append(s)
        t = np.concatenate(take)
        try:
            f = isoflop_fit(budgets[t], n[t], loss[t])
        except ValueError:
            fails += 1  # a resample whose profile came out concave has no minimum
            continue
        a_s.append(f["a"])
        b_s.append(f["b"])
    return {"a": np.array(a_s), "b": np.array(b_s), "failed": fails}


# ---------------------------------------------------------------- approach 3


def _huber(r: np.ndarray, delta: float) -> np.ndarray:
    ar = np.abs(r)
    return np.where(ar <= delta, 0.5 * r**2, delta * (ar - 0.5 * delta))


def _objective(theta, logn, logd, logl, delta):
    a, b, e, alpha, beta = theta
    pred = logsumexp(np.stack([a - alpha * logn, b - beta * logd, np.full_like(logn, e)]), axis=0)
    r = pred - logl
    # gradient by hand: d pred / d (a, b, e) are the softmax weights of the three terms
    w = np.exp(np.stack([a - alpha * logn, b - beta * logd, np.full_like(logn, e)]) - pred)
    dh = np.where(np.abs(r) <= delta, r, delta * np.sign(r))
    grad = np.array([np.sum(dh * w[0]), np.sum(dh * w[1]), np.sum(dh * w[2]),
                     np.sum(dh * w[0] * -logn), np.sum(dh * w[1] * -logd)])
    return float(np.sum(_huber(r, delta))), grad


@dataclass
class ParametricFit:
    E: float
    A: float
    B: float
    alpha: float
    beta: float
    objective: float

    def loss(self, n, d):
        return self.E + self.A / np.asarray(n, float) ** self.alpha + self.B / np.asarray(d, float) ** self.beta

    def n_opt(self, c):
        g = (self.alpha * self.A / (self.beta * self.B)) ** (1 / (self.alpha + self.beta))
        return g * (np.asarray(c, float) / 6) ** (self.beta / (self.alpha + self.beta))

    def d_opt(self, c):
        return np.asarray(c, float) / (6 * self.n_opt(c))

    @property
    def a(self):
        return self.beta / (self.alpha + self.beta)

    @property
    def b(self):
        return self.alpha / (self.alpha + self.beta)


# 3 x 3 x 4 x 5 x 5 = 900 starting points (Hoffmann et al. used a similar grid); the
# fit converges to the same basin from most of them, so a denser grid only costs time
DEFAULT_GRID = {
    "alpha": [0.2, 0.5, 1.0],
    "beta": [0.2, 0.5, 1.0],
    "e": [-0.5, 0.0, 0.5, 1.0],
    "a": [0.0, 5.0, 10.0, 15.0, 20.0],
    "b": [0.0, 5.0, 10.0, 15.0, 20.0],
}


def fit_parametric(n, d, loss, delta: float = 1e-3, grid: dict | None = None, inits: list | None = None) -> ParametricFit:
    """Huber fit of log L. Every grid point (or every theta in `inits`) seeds one L-BFGS
    run; the best final objective wins. Exponents are bounded to [0, 3] to keep the
    optimizer away from degenerate regions (e.g. alpha -> 0 with A -> huge)."""
    logn, logd, logl = np.log(np.asarray(n, float)), np.log(np.asarray(d, float)), np.log(np.asarray(loss, float))
    g = grid or DEFAULT_GRID
    starts = inits if inits is not None else [
        (a, b, e, al, be) for al, be, e, a, b in itertools.product(g["alpha"], g["beta"], g["e"], g["a"], g["b"])]
    bounds = [(None, None), (None, None), (None, None), (0.0, 3.0), (0.0, 3.0)]
    best = None
    for x0 in starts:
        r = minimize(_objective, np.array(x0, float), args=(logn, logd, logl, delta), jac=True,
                     method="L-BFGS-B", bounds=bounds)
        if best is None or r.fun < best.fun:
            best = r
    a, b, e, alpha, beta = best.x
    return ParametricFit(float(np.exp(e)), float(np.exp(a)), float(np.exp(b)), float(alpha), float(beta), float(best.fun))


def bootstrap_parametric(n, d, loss, base: ParametricFit, reps: int = 200, seed: int = 0) -> list[ParametricFit]:
    """Resample runs with replacement and refit, seeding from the full-data fit plus a
    small grid (a full grid per resample would be slow and finds the same basin)."""
    rng = np.random.default_rng(seed)
    n, d, loss = map(lambda v: np.asarray(v, float), (n, d, loss))
    seed_theta = (np.log(base.A), np.log(base.B), np.log(base.E), base.alpha, base.beta)
    small = [(a, b, e, al, be) for al, be, e, a, b in itertools.product(
        [0.3, 1.0], [0.3, 1.0], [0.0, 0.5], [5.0, 15.0], [5.0, 15.0])]
    fits = []
    for _ in range(reps):
        s = rng.choice(len(n), size=len(n), replace=True)
        fits.append(fit_parametric(n[s], d[s], loss[s], inits=[seed_theta, *small]))
    return fits

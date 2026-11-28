"""The fitting code recovers known exponents from synthetic data."""
import numpy as np
import pytest
from scipy.optimize import check_grad

from scaling.fit import (ParametricFit, _objective, bootstrap_isoflop, fit_parabola, fit_parametric, fit_power_law,
                         isoflop_fit)
from scaling.shapes import LADDER, Shape, swiglu_dff

# Chinchilla's published fit (Hoffmann et al. 2022, eq. 10)
TRUE = ParametricFit(E=1.69, A=406.4, B=410.7, alpha=0.34, beta=0.28, objective=0.0)


def isoflop_grid(law, budgets, per_budget=9, span=1.0):
    """Runs spaced evenly in log N around the true optimum of each budget."""
    c, n, d, l = [], [], [], []
    for C in budgets:
        center = np.log10(law.n_opt(C))
        for x in np.linspace(center - span, center + span, per_budget):
            N = 10**x
            D = C / (6 * N)
            c.append(C), n.append(N), d.append(D), l.append(law.loss(N, D))
    return np.array(c), np.array(n), np.array(d), np.array(l)


def test_power_law_exact():
    x = np.logspace(10, 20, 7)
    k, a = fit_power_law(x, 3.0 * x**0.37)
    assert k == pytest.approx(3.0, rel=1e-9) and a == pytest.approx(0.37, abs=1e-12)


def test_parabola_vertex():
    n = np.logspace(6, 8, 7)
    loss = 2.0 + 0.3 * (np.log10(n) - 7.2) ** 2
    p = fit_parabola(n, loss)
    assert p.convex and p.log10_n_opt == pytest.approx(7.2) and p.loss_opt == pytest.approx(2.0)


def test_isoflop_recovers_allocation_exponents():
    """On noise-free data from L(N, D), the parabola vertices track the true optimum, so
    N_opt ~ C^a with a = beta / (alpha + beta) and D_opt ~ C^b, b = 1 - a."""
    budgets = np.logspace(18, 22, 5)
    c, n, d, l = isoflop_grid(TRUE, budgets, span=0.6)
    f = isoflop_fit(c, n, l)
    assert f["a"] == pytest.approx(TRUE.a, abs=0.01)
    assert f["b"] == pytest.approx(TRUE.b, abs=0.01)
    assert f["a"] + f["b"] == pytest.approx(1.0, abs=1e-9)
    assert np.allclose(np.log(f["n_opt"]), np.log(TRUE.n_opt(budgets)), atol=0.05)


def test_isoflop_bootstrap_brackets_truth_under_noise():
    rng = np.random.default_rng(0)
    budgets = np.logspace(18, 21, 4)
    c, n, d, l = isoflop_grid(TRUE, budgets, per_budget=6, span=0.7)
    l = l + rng.normal(0, 0.003, size=l.shape)
    bs = bootstrap_isoflop(c, n, l, reps=300)
    lo, hi = np.percentile(bs["a"], [2.5, 97.5])
    assert lo < TRUE.a < hi


def test_objective_gradient():
    rng = np.random.default_rng(1)
    logn, logd = rng.uniform(13, 20, 30), rng.uniform(18, 25, 30)
    logl = np.log(TRUE.loss(np.exp(logn), np.exp(logd))) + rng.normal(0, 0.01, 30)
    theta = np.array([5.0, 6.0, 0.4, 0.3, 0.25])
    for delta in (1e-3, 1.0):
        err = check_grad(lambda t: _objective(t, logn, logd, logl, delta)[0],
                         lambda t: _objective(t, logn, logd, logl, delta)[1], theta)
        assert err < 1e-4


def test_parametric_fit_recovers_parameters():
    budgets = np.logspace(18, 22, 5)
    c, n, d, l = isoflop_grid(TRUE, budgets, per_budget=7, span=1.0)
    f = fit_parametric(n, d, l)
    assert f.alpha == pytest.approx(TRUE.alpha, abs=0.01)
    assert f.beta == pytest.approx(TRUE.beta, abs=0.01)
    assert f.E == pytest.approx(TRUE.E, abs=0.02)
    assert f.a == pytest.approx(TRUE.a, abs=0.01)
    # and its predictions extrapolate: 100x beyond the largest budget
    assert f.loss(1e11, 2e12) == pytest.approx(TRUE.loss(1e11, 2e12), rel=1e-3)


def test_parametric_fit_with_noise():
    rng = np.random.default_rng(2)
    budgets = np.logspace(18, 22, 5)
    c, n, d, l = isoflop_grid(TRUE, budgets, per_budget=7, span=1.0)
    l = l * np.exp(rng.normal(0, 0.005, size=l.shape))
    f = fit_parametric(n, d, l)
    assert f.a == pytest.approx(TRUE.a, abs=0.05)
    assert f.alpha == pytest.approx(TRUE.alpha, abs=0.1)


def test_shapes_match_model():
    from minilm.model import TransformerLM
    for s in LADDER[:6]:
        m = TransformerLM(10_000, 256, s.d_model, s.layers, s.heads, s.d_ff)
        assert m.num_params() == s.n
        assert s.n == s.n_body + s.n_head
    assert swiglu_dff(512) == 1408 and Shape(512, 4).heads == 16

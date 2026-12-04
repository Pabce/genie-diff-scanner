"""genie_diff_scanner.fit on problems with known answers."""
import numpy as np

from genie_diff_scanner.fit import fit_quality, levenberg_marquardt

X = np.linspace(0, 2, 40)
TRUE = np.array([2.0, -1.3])
ERROR = 0.05


def model(p):
    return p[0] * np.exp(p[1] * X)


def jacobian(p):
    return np.stack([np.exp(p[1] * X), p[0] * X * np.exp(p[1] * X)], axis=1)


def problem(data):
    value = lambda p: (model(p) - data) / ERROR
    return value, lambda p: (value(p), jacobian(p) / ERROR)


def test_recovers_exact_parameters():
    value, both = problem(model(TRUE))
    fit = levenberg_marquardt(value, both, [1.0, 0.0], names=("a", "b"), scales=[0.1, 0.1], log=None)
    assert fit.converged
    assert np.allclose(fit.x, TRUE, rtol=1e-6)
    assert fit.chi2 < 1e-12


def test_noise_errors_and_quality():
    rng = np.random.default_rng(1)
    value, both = problem(model(TRUE) + rng.normal(0, ERROR, X.size))
    fit = levenberg_marquardt(value, both, [1.0, 0.0], scales=[0.1, 0.1], log=None)
    assert np.all(np.abs(fit.x - TRUE) < 4 * fit.errors)
    quality = fit_quality(fit.residuals, fit.jacobian, X > 1)
    assert quality["rank"] == 2
    assert abs(quality["total"]["nu_eff"] - (X.size - 2)) < 1e-9
    assert abs(sum(g["nu_eff"] for g in quality["groups"].values()) - (X.size - 2)) < 1e-9
    assert abs(sum(g["chi2"] for g in quality["groups"].values()) - fit.chi2) < 1e-9


def test_bound_is_held():
    value, both = problem(model(TRUE))
    fit = levenberg_marquardt(value, both, [1.0, 0.0], scales=[0.1, 0.1], upper=[1.5, np.inf], log=None)
    assert fit.x[0] == 1.5 and fit.at_bound[0] and not fit.at_bound[1]
    assert fit.covariance[0, 0] == 0

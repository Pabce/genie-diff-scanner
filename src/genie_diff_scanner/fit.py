"""Least-squares fits of tune parameters to data, and their goodness-of-fit diagnostics.

``levenberg_marquardt`` minimises chi2 = sum_i r_i^2 over box bounds, given the whitened residuals
r_i = (prediction_i - data_i) / error_i and their Jacobian, which :mod:`genie_diff_scanner.observables.lepton` provides
directly (``PointSpectrum.value_and_jacobian``). ``fit_quality`` splits chi2 and the degrees of freedom of a joint
fit between groups of points (the spectra of one measurement).

Diagonal errors only; a covariance matrix enters by whitening the residuals with its Cholesky factor first.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np


@dataclass
class FitResult:
    names: tuple
    x: np.ndarray                    # best parameters
    chi2: float
    residuals: np.ndarray            # whitened, at x
    jacobian: np.ndarray             # d residuals / d x at x
    covariance: np.ndarray           # (J^T J)^+ over the parameters free at x (zero rows/columns at an active bound)
    at_bound: np.ndarray             # bool per parameter
    converged: bool
    message: str
    history: list = field(default_factory=list)   # one dict per accepted step

    @property
    def errors(self):
        """One-sigma errors from the curvature of chi2 (no rescaling by chi2/dof)."""
        return np.sqrt(np.clip(np.diag(self.covariance), 0, None))


def levenberg_marquardt(value: Callable, value_and_jacobian: Callable, x0, *, names=None, scales=None, lower=None,
                        upper=None, max_steps=50, chi2_tolerance=1e-6, gradient_tolerance=1e-4, damping=1e-3,
                        log: Callable | None = print, callback: Callable | None = None) -> FitResult:
    """Minimise sum(r(x)^2) inside lower <= x <= upper.

    ``value(x)`` returns the whitened residuals r, ``value_and_jacobian(x)`` returns (r, dr/dx). The step is
    taken in the coordinates (x - x0) / scales, so ``scales`` should be the size of a meaningful change of each
    parameter. A parameter at a bound that chi2 pushes outwards is held there for the step. Stops when chi2 falls
    by less than ``chi2_tolerance`` of itself in an accepted step and the projected gradient of chi2 in scaled
    coordinates is below ``gradient_tolerance`` times chi2, or after ``max_steps`` accepted steps.
    ``callback(step)`` is called with the dict of the start (step 0) and of every accepted step, to save progress.
    """
    x = np.asarray(x0, float).copy()
    n = len(x)
    names = tuple(names) if names is not None else tuple(f"x{i}" for i in range(n))
    s = np.ones(n) if scales is None else np.asarray(scales, float)
    lo = np.full(n, -np.inf) if lower is None else np.asarray(lower, float)
    hi = np.full(n, np.inf) if upper is None else np.asarray(upper, float)
    if np.any(x < lo) or np.any(x > hi):
        raise ValueError("The start is outside the bounds")
    say = log or (lambda *a, **k: None)
    r, jac = (np.asarray(v, float) for v in value_and_jacobian(x))
    chi2 = float(r @ r)
    history = [dict(step=0, chi2=chi2, x=x.tolist(), damping=damping)]
    say(f"step   0  chi2 {chi2:.4f}")
    if callback:
        callback(history[-1])
    lam, nu, converged, message = damping, 2.0, False, f"stopped after {max_steps} steps"
    steps = 0
    while steps < max_steps:
        js = jac * s                                   # Jacobian in scaled coordinates
        gradient = js.T @ r                            # half the gradient of chi2
        blocked = ((x <= lo) & (gradient > 0)) | ((x >= hi) & (gradient < 0))
        free = ~blocked
        projected = np.linalg.norm(gradient[free]) if free.any() else 0.0
        if projected <= gradient_tolerance * max(chi2, 1e-300):
            converged, message = True, "projected gradient below tolerance"
            break
        a = js[:, free].T @ js[:, free]
        diag = np.maximum(np.diag(a), 1e-12 * max(np.max(np.diag(a)), 1e-300))
        while True:
            step = np.zeros(n)
            try:
                step[free] = -np.linalg.solve(a + lam * np.diag(diag), gradient[free])
                trial = np.clip(x + s * step, lo, hi)
                taken = (trial - x) / s
                predicted = -(2 * gradient @ taken + taken @ (js.T @ js) @ taken)
                try:
                    r_trial = np.asarray(value(trial), float)
                    chi2_trial = float(r_trial @ r_trial) if np.all(np.isfinite(r_trial)) else np.inf
                except FloatingPointError:             # the model cannot be evaluated there: a rejected trial
                    chi2_trial = np.inf
                rho = (chi2 - chi2_trial) / predicted if predicted > 0 else -1.0
            except np.linalg.LinAlgError:
                rho = -1.0
            if rho > 0:
                break
            lam *= nu
            nu *= 2
            if lam > 1e12:
                message = "no step lowers chi2 (damping limit)"
                break
        if rho <= 0:
            break
        lam *= max(1 / 3, 1 - (2 * rho - 1) ** 3)
        nu = 2.0
        previous, x = chi2, trial
        r, jac = (np.asarray(v, float) for v in value_and_jacobian(x))
        chi2 = float(r @ r)
        steps += 1
        history.append(dict(step=steps, chi2=chi2, x=x.tolist(), damping=lam))
        say(f"step {steps:3d}  chi2 {chi2:.4f}  " + "  ".join(f"{k}={v:.5g}" for k, v in zip(names, x)))
        if callback:
            callback(history[-1])
        if previous - chi2 < chi2_tolerance * chi2:
            converged, message = True, "chi2 change below tolerance"
            break
    at_bound = (x <= lo) | (x >= hi)
    free = ~at_bound
    covariance = np.zeros((n, n))
    if free.any():
        covariance[np.ix_(free, free)] = np.linalg.pinv(jac[:, free].T @ jac[:, free])
    return FitResult(names, x, chi2, r, jac, covariance, at_bound, converged, message, history)


def fit_quality(residuals, jacobian, groups, *, rank_rtol=1e-10, at_bound=None):
    """chi2 and effective degrees of freedom of a joint fit, overall and per group of points.

    The parameters are shared between groups, so a group is not charged with all of them: with H = J J^+ the
    projection onto the directions the parameters can move the prediction (local-linear, whitened), a group g
    gets nu_eff = N_g - trace(H_gg). The groups' nu_eff add up to N - rank(J). A diagnostic, not a p-value.
    Parameters at an active bound (``at_bound``) are left out of J.
    """
    r = np.asarray(residuals, float)
    j = np.asarray(jacobian, float)
    if at_bound is not None:
        j = j[:, ~np.asarray(at_bound, bool)]
    groups = np.asarray(groups)
    u, sv, _ = np.linalg.svd(j, full_matrices=False) if j.size else (np.zeros((len(r), 0)), np.zeros(0), None)
    rank = int(np.count_nonzero(sv > rank_rtol * sv[0])) if len(sv) and sv[0] > 0 else 0
    leverage = np.sum(u[:, :rank] ** 2, axis=1)

    def block(mask):
        points, nu = int(mask.sum()), float(mask.sum() - leverage[mask].sum())
        chi2 = float(np.sum(r[mask] ** 2))
        return dict(points=points, chi2=chi2, nu_eff=nu, chi2_per_nu=chi2 / nu if nu > 1e-10 else None)

    return dict(rank=rank, total=block(np.ones(len(r), bool)),
                groups={key.item() if hasattr(key, "item") else key: block(groups == key) for key in np.unique(groups)})

"""Fit GEM21_11a to one carbon spectrum, end to end: data -> prediction with Jacobian -> least squares.

    python scripts/memguard.py --limit-gb 8 -- python examples/fit_quickstart.py

The spectrum is Sealock et al. at E = 0.961 GeV, theta = 37.5 deg (60 points). examples/fit_c12.py is the
full version: nine spectra, six parameters, resumable, with plots.
"""
import csv
from pathlib import Path

import jax
jax.config.update("jax_enable_x64", True)
import numpy as np

from genie_diff_scanner.fit import levenberg_marquardt
from genie_diff_scanner.observables import lepton

# 1. Data: d2sigma/dOmega dE' in nb/(sr GeV) and its random error
path = Path(__file__).parent / "data" / "c12_inclusive_electron.csv"
with path.open() as stream:
    rows = [r for r in csv.DictReader(line for line in stream if not line.startswith("#"))
            if r["panel"] == "C12_E0p961_th37p5"]
E, theta, omega, data, error = (np.array([r[k] for r in rows], float)
                                for k in ("E_GeV", "theta_deg", "omega_GeV", "xsec_nb_sr_GeV", "error_nb_sr_GeV"))

# 2. Model: the tune's prediction at the data points, in the same units
points = lepton.Points.from_energy_transfer(E, theta, omega)
spectrum = lepton.PointSpectrum("GEM21_11a_00_000", 11, lepton.Target.nucleus(1000060120), points, accuracy=1e-2)

# 3. Fit: whitened residuals and their exact Jacobian
names = ("QEL-EM-XSecScale", "MEC-EM-XSecScale", "RES-EM-XSecScale", "RES-Mv")
x0 = [spectrum.parameters[k] for k in names]                     # the tune's nominal values


def value(x):
    return (spectrum.value(dict(zip(names, x))).total - data) / error


def value_and_jacobian(x):
    prediction, jacobian = spectrum.value_and_jacobian(names, dict(zip(names, x)), together=True)
    return (prediction.total - data) / error, jacobian.total / error[:, None]


result = levenberg_marquardt(value, value_and_jacobian, x0, names=names,
                             scales=[0.1, 0.1, 0.1, 0.084], lower=[0, 0, 0, 0.5], upper=[3, 3, 3, 1.5])

nu = len(data) - len(names)
print(f"chi2 {float(value(x0) @ value(x0)):.1f} at nominal -> {result.chi2:.1f} ({result.message}); "
      f"chi2/nu = {result.chi2:.1f}/{nu} = {result.chi2 / nu:.2f}")
for name, start, fit, err in zip(names, x0, result.x, result.errors):
    print(f"  {name:18s} {start:.4g} -> {fit:.4f} +- {err:.4f}")

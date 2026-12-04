"""Whole-tune checks for G18_10a_02_11a: the sum of all channels against the
official GENIE spline, and derivatives of the sum.

The reference is the reduced official spline written by
validation/extract_spline_reference.py; the tests skip when it is absent.
"""
import gc
import json
import os
import pathlib
import subprocess

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from genie_diff_scanner.tunes import build_tune  # noqa: E402
from genie_diff_scanner.tunes.resolve import DEFAULT_CONFIG_ROOT  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "out/tune-census/g18_10a/spline_nuclei.json"
TUNE, CARBON = "G18_10a_02_11a", 1000060120
ENERGIES = (1.0, 2.0, 5.0, 8.0)      # 10 GeV is the Nieves nuclear-influence cutoff step

pytestmark = [
    pytest.mark.skipif(not DEFAULT_CONFIG_ROOT.is_dir(), reason="GENIE config tree not available"),
    pytest.mark.skipif(not REFERENCE.is_file(), reason="reduced official spline not available"),
]


@pytest.fixture(scope="module")
def spline_total():
    doc = json.loads(REFERENCE.read_text())
    grid = np.asarray(doc["energy_GeV"])

    def total(probe, energy):
        value = 0.0
        for c in doc["channels"]:
            if c["probe"] == probe and c["target"] == CARBON:
                x = np.asarray(c["xsec"])
                if np.interp(np.log(energy), np.log(grid), x) > 0:
                    value += float(np.exp(np.interp(np.log(energy), np.log(grid), np.log(np.maximum(x, 1e-300)))))
        return value
    return total


@pytest.fixture(scope="module", params=(14, -14))
def model(request):
    yield build_tune(TUNE, request.param, CARBON)
    jax.clear_caches()      # keep the two probes' compiled programs from piling up


@pytest.fixture(autouse=True)
def bounded_memory():
    yield
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True, text=True).stdout
    if int(out.strip() or 0) / 1048576.0 > 3.0:
        jax.clear_caches()
        gc.collect()


def test_every_generator_is_built_or_absent(model):
    assert not model.unsupported
    assert set(model.channels) | set(model.absent) == set(model.tune.generators())
    assert {"QEL-CC", "QEL-NC", "RES-CC", "RES-NC", "DIS-CC", "DIS-NC", "MEC-CC", "MEC-NC"} <= set(model.channels)


def test_total_matches_official_spline(model, spline_total):
    port = np.asarray(model.total(energies=ENERGIES))
    for energy, value in zip(ENERGIES, port):
        assert value == pytest.approx(spline_total(model.probe, energy), rel=5e-3), energy


def test_shared_parameter_derivatives_match_finite_differences(model):
    wrt = [k for k in ("QEL-Ma", "RES-Ma", "Wcut", "CKM-Vud", "DIS-CC-XSecScale") if k in model.differentiable]
    assert {"QEL-Ma", "RES-Ma"} <= set(wrt)
    energies = (1.0, 5.0)
    # One column at a time, dropping compiled programs in between: the gradient
    # programs of every channel together peaked at 5.9 GB, one column at a time
    # needs only those of the channels that column reaches.
    for key in wrt:
        column = np.asarray(model.jacobian([key], energies=energies))
        assert column.shape == (len(energies), 1)
        step = 1e-4 * abs(model.parameters[key])
        up = np.asarray(model.total({key: model.parameters[key] + step}, energies))
        down = np.asarray(model.total({key: model.parameters[key] - step}, energies))
        finite = (up - down) / (2 * step)
        scale = np.maximum(np.abs(finite), np.abs(column[:, 0])).max()
        assert np.allclose(column[:, 0], finite, atol=1e-4 * scale), key
        jax.clear_caches()
        gc.collect()

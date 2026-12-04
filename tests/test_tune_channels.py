"""Per-channel checks for G18_10a_02_11a (docs/VALIDATION.md, checks 2 to 4).

For every generator: the total against the reduced official GENIE spline, the
default quadrature against a finer one, autodiff against central finite
differences, and GENIE's probe/target vetoes. The spline tests skip when the
reduced reference is absent.

Run through the memory guard:
    scripts/memguard.py --limit-gb 6 -- .venv/bin/python -m pytest tests/test_tune_channels.py -q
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

from genie_diff_scanner.tunes import build_channel, resolve_tune  # noqa: E402
from genie_diff_scanner.tunes.resolve import DEFAULT_CONFIG_ROOT  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
CENSUS = ROOT / "out/tune-census/g18_10a"
TUNE = "G18_10a_02_11a"
C12, PROTON, NEUTRON = 1000060120, 1000010010, 1000000010

pytestmark = pytest.mark.skipif(not DEFAULT_CONFIG_ROOT.is_dir(), reason="GENIE config tree not available")

# generator: (spline algorithm stem, spline channel, [(probe, target)], energies, tolerance, parameters to differentiate)
CASES = {
    "QEL-CC": ("NievesQELCC", "Weak[CC],QES", [(14, C12), (-14, C12)], (0.7, 1.0, 3.0), 1e-2, ("QEL-Ma", "QEL-FA0")),
    "QEL-NC": ("AhrensNCEL", "Weak[NC],QES", [(14, C12), (-14, C12)], (0.7, 2.0, 8.0), 2e-3, ("QEL-Ma",)),
    "MEC-CC": ("NievesSimoVacasMEC", "Weak[CC],MEC", [(14, C12), (-14, C12)], (0.7, 2.0, 8.0), 2e-3, ("MEC-CC-XSecScale",)),
    "MEC-NC": ("EmpiricalMEC", "Weak[NC],MEC", [(14, C12), (-14, C12)], (0.7, 2.0, 8.0), 2e-3, ("QEL-Ma",)),
    "RES-CC": ("BergerSehgalRES", "Weak[CC],RES", [(14, C12), (-14, C12)], (1.0, 3.0, 8.0), 3e-3, ("RES-Ma", "Wcut")),
    "RES-NC": ("BergerSehgalRES", "Weak[NC],RES", [(14, C12), (-14, C12)], (1.0, 3.0, 8.0), 3e-3, ("RES-Ma",)),
    "DIS-CC": ("KNOTunedQPMDIS", "Weak[CC],DIS", [(14, C12), (-14, C12)], (2.0, 8.0, 30.0), 3e-3,
               ("DIS-CC-XSecScale", "BY-A", "DIS-HMultWgt-vp-CC-m2", "Wcut")),
    "DIS-NC": ("KNOTunedQPMDIS", "Weak[NC],DIS", [(14, C12), (-14, C12)], (2.0, 8.0, 30.0), 3e-3, ("BY-B", "Wcut")),
    "DIS-CC-CHARM": ("AivazisCharm", "Weak[CC],DIS,charm", [(14, C12), (-14, C12)], (8.0, 30.0), 1e-2, ()),
    "COH-CC-PION": ("BergerSehgalCOHPi", "Weak[CC],COH", [(14, C12), (-14, C12)], (1.0, 5.0, 30.0), 2e-3, ("COH-Ro",)),
    "COH-NC-PION": ("BergerSehgalCOHPi", "Weak[NC],COH", [(14, C12), (-14, C12)], (1.0, 5.0, 30.0), 2e-3, ("COH-Ro",)),
    "QEL-CC-CHARM": ("KovalenkoQELCharm", "Weak[CC],QES,charm", [(14, C12)], (5.0, 15.0), 2e-3, ()),
    "QEL-CC-LAMBDA": ("PaisQELLambda", "Weak[CC],QES", [(-14, C12)], (1.0, 5.0), 2e-3, ("QEL-Ma",)),
    "NUE-EL": ("NuElectron", "Weak[NC],NuEEL", [(14, C12), (-14, C12)], (1.0, 5.0), 2e-3, ("WeinbergAngle",)),
    "IMD": ("BardinIMDRadCor", "Weak[CC],IMD", [(14, C12)], (31.6227766,), 2e-3, ()),
    "DFR-CC": ("ReinDFR", "Weak[CC],DFR", [(14, PROTON), (-14, PROTON)], (2.0, 15.0), 2e-3, ("DFR-Beta",)),
    "DFR-NC": ("ReinDFR", "Weak[NC],DFR", [(14, PROTON), (-14, PROTON)], (2.0, 15.0), 2e-3, ("DFR-Beta",)),
}
# (generator, probe, target) GENIE produces nothing for
ABSENT = [("QEL-CC-LAMBDA", 14, C12), ("QEL-CC-CHARM", -14, C12), ("IMD", -14, C12), ("IMD-ANH", 14, C12),
          ("DFR-CC", 14, C12), ("COH-CC-PION", 14, PROTON), ("MEC-CC", 14, NEUTRON)]


@pytest.fixture(scope="module")
def tune():
    return resolve_tune(TUNE)


@pytest.fixture(scope="module")
def spline():
    docs = {}
    for name in ("spline_nuclei.json", "spline_free.json"):
        path = CENSUS / name
        if not path.is_file():
            pytest.skip("reduced official spline not available")
        docs[name] = json.loads(path.read_text())

    def value(stem, channel, probe, target, energy):
        doc = docs["spline_free.json" if target in (PROTON, NEUTRON) else "spline_nuclei.json"]
        grid = np.asarray(doc["energy_GeV"])
        for c in doc["channels"]:
            if stem in c["algorithm"] and c["channel"] == channel and c["probe"] == probe and c["target"] == target:
                return float(np.exp(np.interp(np.log(energy), np.log(grid), np.log(np.maximum(c["xsec"], 1e-300)))))
        raise KeyError((stem, channel, probe, target))
    return value


_BUILT = {}
MEMORY_CEILING_GB = 3.0


def _resident_gb():
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True, text=True).stdout
    return int(out.strip() or 0) / 1048576.0


@pytest.fixture(scope="module")
def channels(tune):
    def get(generator, probe, target, accuracy=1e-3):
        key = (generator, probe, target, accuracy)
        if key not in _BUILT:
            _BUILT[key] = build_channel(tune, generator, probe, target, accuracy=accuracy)
        return _BUILT[key]
    yield get
    _BUILT.clear()
    jax.clear_caches()


@pytest.fixture(autouse=True)
def bounded_memory():
    """Compiled programs pile up over a hundred tests. Drop them, and the built
    channels that hold them, whenever the process passes the ceiling; the next
    test rebuilds what it needs."""
    yield
    if _resident_gb() > MEMORY_CEILING_GB:
        _BUILT.clear()
        jax.clear_caches()
        gc.collect()


def _cases():
    return [(g, probe, target) for g, case in CASES.items() for probe, target in case[2]]


@pytest.mark.parametrize("generator, probe, target", _cases())
def test_total_matches_official_spline(generator, probe, target, channels, spline):
    stem, channel_name, _, energies, tolerance, _ = CASES[generator]
    channel = channels(generator, probe, target)
    port = np.asarray(channel.sigma(dict(channel.parameters), np.asarray(energies)))
    for energy, value in zip(energies, port):
        assert value == pytest.approx(spline(stem, channel_name, probe, target, energy), rel=tolerance), energy


@pytest.mark.parametrize("generator", [g for g in CASES if g not in ("NUE-EL", "IMD")])
def test_default_quadrature_is_converged(generator, channels):
    probe, target = CASES[generator][2][0]
    energies = np.asarray(CASES[generator][3])
    coarse = channels(generator, probe, target)
    fine = channels(generator, probe, target, 1e-4)
    a = np.asarray(coarse.sigma(dict(coarse.parameters), energies))
    b = np.asarray(fine.sigma(dict(fine.parameters), energies))
    limit = 2e-3 if generator == "QEL-CC" else 1e-3      # Nieves inner rule: 1.3e-3 measured
    assert np.allclose(a, b, rtol=limit), (a / b - 1)


@pytest.mark.parametrize("generator, key", [(g, k) for g, case in CASES.items() for k in case[5]])
def test_autodiff_matches_finite_differences(generator, key, channels):
    probe, target = CASES[generator][2][0]
    energies = np.asarray(CASES[generator][3][:2])
    channel = channels(generator, probe, target)
    assert key in channel.differentiable
    base = dict(channel.parameters)
    _, tangent = jax.jvp(lambda x: channel.sigma({**base, key: x}, energies), (float(base[key]),), (1.0,))
    step = 1e-4 * abs(base[key])
    finite = (np.asarray(channel.sigma({**base, key: base[key] + step}, energies)) -
              np.asarray(channel.sigma({**base, key: base[key] - step}, energies))) / (2 * step)
    scale = max(np.abs(finite).max(), np.abs(np.asarray(tangent)).max())
    assert np.allclose(np.asarray(tangent), finite, atol=1e-4 * scale), key


@pytest.mark.parametrize("generator", ["DIS-CC", "DIS-NC", "RES-CC", "RES-NC"])
def test_wcut_derivative_is_not_a_staircase(generator, channels):
    """Wcut is a moving integration limit. If quadrature nodes slide across a
    jump in the integrand as Wcut moves, the total becomes a staircase with
    steps every few 1e-4 GeV: autodiff and a tiny finite difference agree with
    each other but both miss the slope over a slightly larger step. So compare
    autodiff with three small steps. Larger steps are not used because the true
    slope changes quickly with Wcut for resonances (1% over 3 MeV)."""
    energies = np.asarray([2.0, 15.0])
    channel = channels(generator, 14, C12)
    base = dict(channel.parameters)
    wcut = float(base["Wcut"])
    _, tangent = jax.jvp(lambda x: channel.sigma({**base, "Wcut": x}, energies), (wcut,), (1.0,))
    tangent = np.asarray(tangent)
    for step in (1e-4, 3e-4, 1e-3):
        finite = (np.asarray(channel.sigma({**base, "Wcut": wcut + step}, energies)) -
                  np.asarray(channel.sigma({**base, "Wcut": wcut - step}, energies))) / (2 * step)
        assert np.allclose(tangent, finite, rtol=5e-3, atol=1e-3 * np.abs(tangent).max()), (step, tangent, finite)


@pytest.mark.parametrize("generator, probe, target", ABSENT)
def test_generator_absent_where_genie_produces_nothing(generator, probe, target, tune):
    assert build_channel(tune, generator, probe, target) is None


def test_below_threshold_is_zero_not_nan(channels):
    for generator, energy in (("DIS-CC-CHARM", 1.0), ("IMD", 5.0), ("QEL-CC-CHARM", 1.0)):
        probe, target = CASES[generator][2][0]
        channel = channels(generator, probe, target)
        value = np.asarray(channel.sigma(dict(channel.parameters), np.asarray([energy])))
        assert value[0] == 0.0

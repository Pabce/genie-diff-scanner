"""G18_01a_00_000: the channels that differ from G18_02a, and the whole tune.

RES-CC and RES-NC are genie::ReinSehgalRESPXSec/NoPauliBlock, COH-CC-PION and
COH-NC-PION are genie::ReinSehgalCOHPiPXSec/Default. References are exact
gmkspl knots in validation/g18_01a/native_knots.json; both models are
deterministic in GENIE.

Run through the memory guard:
    scripts/memguard.py --limit-gb 6 --timeout 900 -- .venv/bin/python -m pytest tests/test_tune_g18_01a.py -q -p no:warnings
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

from genie_diff_scanner.tunes import Unsupported, build_channel, build_tune, resolve_tune  # noqa: E402
from genie_diff_scanner.tunes.resolve import DEFAULT_CONFIG_ROOT  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
KNOTS = ROOT / "validation/g18_01a/native_knots.json"
TUNE = "G18_01a_00_000"
C12, AR40, FE56 = 1000060120, 1000180400, 1000260560
PROTON, NEUTRON = 1000010010, 1000000010
RES = "genie::ReinSehgalRESPXSec"
COH = "genie::ReinSehgalCOHPiPXSec"

pytestmark = pytest.mark.skipif(not DEFAULT_CONFIG_ROOT.is_dir(), reason="GENIE config tree not available")

# generator: parameters whose derivative is checked on carbon with neutrinos
DERIVATIVES = {
    "RES-CC": ("RES-Ma", "RES-Mv", "RES-Zeta", "RES-Omega", "CKM-Vud"),
    "RES-NC": ("RES-Ma", "RES-Mv", "WeinbergAngle"),
    "COH-CC-PION": ("COH-Ma", "COH-Ro", "COH-ReImAmpl"),
    "COH-NC-PION": ("COH-Ma", "COH-Ro", "COH-ReImAmpl"),
}


@pytest.fixture(scope="module")
def tune():
    return resolve_tune(TUNE)


@pytest.fixture(scope="module")
def knots():
    if not KNOTS.is_file():
        pytest.skip("native knots not available")
    return json.loads(KNOTS.read_text())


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
    """Drop compiled programs, and the built channels that hold them, whenever
    the process passes the ceiling; the next test rebuilds what it needs."""
    yield
    if _resident_gb() > MEMORY_CEILING_GB:
        _BUILT.clear()
        jax.clear_caches()
        gc.collect()


def _knot_cases():
    if not KNOTS.is_file():
        return []
    return sorted(json.loads(KNOTS.read_text()))


@pytest.mark.parametrize("case", _knot_cases())
def test_total_matches_gmkspl_knots(case, channels, knots):
    """Muon, electron and tau neutrinos; free nucleons and carbon for RES,
    carbon and argon for coherent. GENIE's RES totals pass through its energy
    cache (a few 1e-4); its coherent integral is reproduced to a few 1e-5.
    Entries with "overrides" are gmkspl runs at perturbed XML values: they
    check that each key drives the same quantity in GENIE and here."""
    generator, probe, target = case.split("|")[:3]
    probe, target = int(probe), int(target)
    entry = knots[case]
    energies = np.asarray(entry["energy_GeV"])
    channel = channels(generator, probe, target)
    overrides = entry.get("overrides", {})
    assert set(overrides) <= set(channel.parameters)
    port = np.asarray(channel.sigma({**channel.parameters, **overrides}, energies))
    tolerance = 1e-3 if generator.startswith("RES") else 2e-4
    for energy, value, reference in zip(energies, port, entry["xsec"]):
        assert value == pytest.approx(reference, rel=tolerance), (case, energy, value / reference - 1)


def test_knots_cover_both_probes_and_all_flavours(knots):
    for generator in DERIVATIVES:
        probes = {int(case.split("|")[1]) for case in knots if case.startswith(generator + "|")}
        assert {14, -14, 12, 16} <= probes or generator == "RES-NC" and {14, -14, 12} <= probes


def test_nucleus_is_the_sum_of_its_nucleons(channels):
    """GENIE's nuclear RES total is Z*sigma_p + N*sigma_n (no Pauli blocking in this tune)."""
    energies = np.asarray([0.6, 2.0, 9.0])
    for generator, probe in (("RES-CC", 14), ("RES-NC", -14)):
        parts = [channels(generator, probe, target) for target in (PROTON, NEUTRON, AR40)]
        proton, neutron, argon = (np.asarray(c.sigma(dict(c.parameters), energies)) for c in parts)
        assert np.allclose(argon, 18 * proton + 22 * neutron, rtol=1e-9)


@pytest.mark.parametrize("generator, probe, target", [
    ("RES-CC", 14, C12), ("RES-NC", -14, C12), ("RES-CC", -14, PROTON), ("RES-CC", 16, NEUTRON),
    ("COH-CC-PION", 14, C12), ("COH-NC-PION", -14, AR40)])
def test_default_quadrature_is_converged(generator, probe, target, channels):
    """Up to 60 GeV: the massless-lepton RES density needs more nodes in log Q2
    there than the Berger-Sehgal default rule has."""
    energies = np.asarray([0.5, 1.0, 3.0, 9.0, 15.0, 60.0])
    coarse = channels(generator, probe, target)
    fine = channels(generator, probe, target, 1e-4)
    a = np.asarray(coarse.sigma(dict(coarse.parameters), energies))
    b = np.asarray(fine.sigma(dict(fine.parameters), energies))
    assert np.all(b[energies >= 5.0] > 0)
    assert np.allclose(a, b, rtol=1e-3, atol=0.0), (a / b - 1)


@pytest.mark.parametrize("generator, key", [(g, k) for g, keys in DERIVATIVES.items() for k in keys])
def test_autodiff_matches_finite_differences(generator, key, channels):
    energies = np.asarray([0.7, 3.0])
    channel = channels(generator, 14, C12)
    assert key in channel.differentiable
    base = dict(channel.parameters)
    _, tangent = jax.jvp(lambda x: channel.sigma({**base, key: x}, energies), (float(base[key]),), (1.0,))
    step = 1e-4 * abs(base[key])
    finite = (np.asarray(channel.sigma({**base, key: base[key] + step}, energies)) -
              np.asarray(channel.sigma({**base, key: base[key] - step}, energies))) / (2 * step)
    scale = max(np.abs(finite).max(), np.abs(np.asarray(tangent)).max())
    assert scale > 0
    assert np.allclose(np.asarray(tangent), finite, atol=1e-4 * scale), key


@pytest.mark.parametrize("generator, probe, target", [
    ("RES-CC", 14, C12), ("RES-NC", 14, C12), ("RES-CC", 14, NEUTRON), ("RES-NC", -14, PROTON)])
def test_wcut_derivative_is_not_a_staircase(generator, probe, target, channels):
    """Wcut is a moving integration limit, and in this tune it sits exactly on
    the masses of D13(1700) and D33(1700), where the W integral is split into
    panels. Compare autodiff with three small steps, on carbon and on free
    nucleons: the free-nucleon kernel models.res_weak.integral is 6% low here,
    which is why every target goes through the nuclear kernel."""
    energies = np.asarray([2.0, 15.0])
    channel = channels(generator, probe, target)
    assert "Wcut" in channel.differentiable
    base = dict(channel.parameters)
    wcut = float(base["Wcut"])
    assert wcut == 1.7
    _, tangent = jax.jvp(lambda x: channel.sigma({**base, "Wcut": x}, energies), (wcut,), (1.0,))
    tangent = np.asarray(tangent)
    assert np.all(tangent > 0)
    for step in (1e-4, 3e-4, 1e-3):
        finite = (np.asarray(channel.sigma({**base, "Wcut": wcut + step}, energies)) -
                  np.asarray(channel.sigma({**base, "Wcut": wcut - step}, energies))) / (2 * step)
        assert np.allclose(tangent, finite, rtol=5e-3, atol=1e-3 * np.abs(tangent).max()), (step, tangent, finite)


def test_parameters_are_read_from_the_tune(channels):
    cc, nc = channels("RES-CC", 14, C12), channels("RES-NC", 14, C12)
    assert cc.algorithm == RES + "/NoPauliBlock" and nc.algorithm == RES + "/NoPauliBlock"
    assert cc.parameters["RES-Ma"] == 1.12 and cc.parameters["Wcut"] == 1.7 and cc.parameters["RES-CC-XSecScale"] == 1.0
    assert "CKM-Vud" in cc.parameters and "WeinbergAngle" in nc.parameters and "RES-NC-XSecScale" in nc.parameters
    # Rein-Sehgal has dipole form factors: none of the Berger-Sehgal form-factor constants
    assert not [key for key in cc.parameters if key.startswith("GVCAL") or key == "RES-CA50"]
    for key in ("RES-Ma", "RES-Mv", "RES-Zeta", "RES-Omega", "Wcut"):
        assert cc.parameters[key] == nc.parameters[key]
    coherent = channels("COH-CC-PION", 14, C12)
    assert coherent.algorithm == COH + "/Default"
    assert dict(coherent.parameters) == {"COH-Ma": 1.0, "COH-Ro": 1.0, "COH-ReImAmpl": 0.3}
    assert set(coherent.differentiable) == set(coherent.parameters)


def test_coherent_is_the_same_for_neutrinos_and_antineutrinos(channels):
    energies = np.asarray([1.0, 6.0])
    for generator in ("COH-CC-PION", "COH-NC-PION"):
        nu, nubar = channels(generator, 14, FE56), channels(generator, -14, FE56)
        a = np.asarray(nu.sigma(dict(nu.parameters), energies))
        assert np.all(a > 0) and np.array_equal(a, np.asarray(nubar.sigma(dict(nubar.parameters), energies)))


def test_below_threshold_is_zero_not_nan(channels):
    for generator, probe, target, energy in (("RES-CC", 14, C12, 0.1), ("RES-CC", 16, NEUTRON, 3.0),
                                             ("COH-CC-PION", 14, C12, 0.2), ("COH-CC-PION", 16, C12, 1.8)):
        channel = channels(generator, probe, target)
        assert float(channel.sigma(dict(channel.parameters), np.asarray([energy]))[0]) == 0.0


@pytest.mark.parametrize("generator, probe, target", [
    ("COH-CC-PION", 14, PROTON), ("COH-NC-PION", -14, NEUTRON), ("RES-CC", 11, C12), ("COH-CC-PION", 11, C12)])
def test_generator_absent_where_genie_produces_nothing(generator, probe, target, tune):
    assert build_channel(tune, generator, probe, target) is None


class _OtherConfiguration:
    """The tune with another configuration of one algorithm selected."""

    def __init__(self, tune, generators, model):
        self._tune, self._generators, self._model = tune, generators, model

    def __getattr__(self, name):
        return getattr(self._tune, name)

    def model(self, generator):
        return self._model if generator in self._generators else self._tune.model(generator)


def test_pauli_blocked_configuration_uses_the_same_kernel(tune, channels):
    """ReinSehgalRESPXSec/WithPauliBlock: the analytic Pauli factor at the
    tabulated Fermi momentum removes a few percent on carbon and nothing on a
    free nucleon. There is no GENIE reference for this configuration here."""
    blocked_tune = _OtherConfiguration(tune, ("RES-CC", "RES-NC"), (RES, "WithPauliBlock"))
    energies = np.asarray([1.0, 5.0])
    blocked = build_channel(blocked_tune, "RES-CC", 14, C12)
    free = channels("RES-CC", 14, C12)
    kf = [key for key in blocked.parameters if key.startswith("FermiMomentumTable/")]
    assert len(kf) == 2 and set(blocked.parameters) - set(kf) == set(free.parameters)
    ratio = (np.asarray(blocked.sigma(dict(blocked.parameters), energies)) /
             np.asarray(free.sigma(dict(free.parameters), energies)))
    assert np.all((ratio > 0.9) & (ratio < 0.999)), ratio
    proton = build_channel(blocked_tune, "RES-CC", 14, PROTON)
    plain = channels("RES-CC", 14, PROTON)
    assert np.allclose(np.asarray(proton.sigma(dict(proton.parameters), energies)),
                       np.asarray(plain.sigma(dict(plain.parameters), energies)), rtol=1e-12)


def test_other_algorithms_are_refused_not_guessed(tune):
    with pytest.raises(Unsupported):
        build_channel(_OtherConfiguration(tune, ("RES-CC",), ("genie::MKSPPPXSec2020", "Default")), "RES-CC", 14, C12)
    with pytest.raises(Unsupported):
        build_channel(_OtherConfiguration(tune, ("COH-CC-PION",), (COH, "Other")), "COH-CC-PION", 14, C12)


@pytest.mark.parametrize("name, probe", [(TUNE, 14), (TUNE, -14), ("G18_01a_02_11a", 14)])
def test_whole_tune_builds(name, probe):
    model = build_tune(name, probe, C12, strict=False)
    assert model.unsupported == {}
    assert set(model.channels) | set(model.absent) == set(model.tune.generators())
    assert not set(model.channels) & set(model.absent)
    for generator in ("QEL-CC", "QEL-NC", "MEC-CC", "MEC-NC", "RES-CC", "RES-NC", "DIS-CC", "DIS-NC",
                      "COH-CC-PION", "COH-NC-PION"):
        assert generator in model.channels
    assert model.channels["RES-CC"].algorithm == RES + "/NoPauliBlock"
    assert model.channels["COH-NC-PION"].algorithm == COH + "/Default"
    if name != TUNE:                            # the tuned variant moves the resonance parameters
        assert model.parameters["RES-Ma"] == 0.989013 and model.parameters["Wcut"] == 2.2802
        assert model.parameters["RES-CC-XSecScale"] == 0.870225
    total = np.asarray(model.total(energies=np.asarray([1.0, 5.0])))
    assert np.all(np.isfinite(total)) and np.all(total > 0)
    del model
    jax.clear_caches()
    gc.collect()

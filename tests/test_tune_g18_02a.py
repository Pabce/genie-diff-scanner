"""G18_02a_00_000: the channels that differ from G18_10a, and the whole tune.

QEL-CC is Llewellyn-Smith on the Bodek-Ritchie Fermi gas, QEL-NC is Ahrens with
the tabulated Fermi momentum, MEC-CC and MEC-NC are the empirical model scaled
from those two. References are exact gmkspl knots in
validation/g18_02a/native_knots.json; where GENIE averages thrown nucleons
(nuclear QEL-CC and MEC-CC below 10 GeV) they are means over several seeds.

Run through the memory guard:
    scripts/memguard.py --limit-gb 6 --timeout 900 -- .venv/bin/python -m pytest tests/test_tune_g18_02a.py -q -p no:warnings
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
KNOTS = ROOT / "validation/g18_02a/native_knots.json"
TUNE = "G18_02a_00_000"
C12, O16, AR40, FE56 = 1000060120, 1000080160, 1000180400, 1000260560
PROTON, NEUTRON, DEUTERIUM = 1000010010, 1000000010, 1000010020
CUTOFF = 10.0                       # IntegralNuclearInfluenceCutoffEnergy, GeV
KF_N = "FermiMomentumTable/Default:kf-n@Pdg=1000060120"
KF_P = "FermiMomentumTable/Default:kf-p@Pdg=1000060120"
REMOVAL = "RFG-NucRemovalE@Pdg=1000060120"

pytestmark = pytest.mark.skipif(not DEFAULT_CONFIG_ROOT.is_dir(), reason="GENIE config tree not available")

# generator: parameters whose derivative is checked on carbon with neutrinos
DERIVATIVES = {
    "QEL-CC": ("QEL-Ma", "QEL-FA0", "CabibboAngle", REMOVAL, KF_P),
    "QEL-NC": ("QEL-Ma", "WeinbergAngle", KF_P, KF_N),
    "MEC-CC": ("QEL-Ma", "EmpiricalMEC-FracCCQE", REMOVAL),
    "MEC-NC": ("QEL-Ma", "EmpiricalMEC-FracNCQE", KF_N),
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


def _noisy(generator, target, energy):
    """GENIE throws nucleons for the nuclear Llewellyn-Smith total below the cutoff."""
    return generator in ("QEL-CC", "MEC-CC") and target not in (PROTON, NEUTRON) and energy < CUTOFF


@pytest.mark.parametrize("case", _knot_cases())
def test_total_matches_gmkspl_knots(case, channels, knots):
    generator, probe, target = case.split("|")
    probe, target = int(probe), int(target)
    entry = knots[case]
    energies = np.asarray(entry["energy_GeV"])
    native = np.asarray(entry["xsec"])
    errors = np.asarray(entry.get("rel_stderr", np.zeros(len(energies))))
    channel = channels(generator, probe, target)
    port = np.asarray(channel.sigma(dict(channel.parameters), energies))
    for energy, value, reference, error in zip(energies, port, native, errors):
        if _noisy(generator, target, energy):
            tolerance = max(1e-2, 3 * error)        # 1%, or three standard errors of the seed mean
        else:
            tolerance = 5e-4                        # deterministic in GENIE; its integrator is good to a few 1e-4
        assert value == pytest.approx(reference, rel=tolerance), (case, energy, value / reference - 1)


def test_seed_mean_shows_no_bias(channels, knots):
    """Averaged over the noisy carbon knots, port and seed means agree to 0.4%."""
    for probe in (14, -14):
        entry = knots[f"QEL-CC|{probe}|{C12}"]
        energies = np.asarray(entry["energy_GeV"])
        low = energies < CUTOFF
        channel = channels("QEL-CC", probe, C12)
        port = np.asarray(channel.sigma(dict(channel.parameters), energies[low]))
        assert np.mean(port / np.asarray(entry["xsec"])[low]) == pytest.approx(1.0, abs=4e-3)


@pytest.mark.parametrize("generator, probe, target", [
    ("QEL-CC", 14, C12), ("QEL-CC", -14, AR40), ("QEL-CC", 14, NEUTRON), ("QEL-NC", 14, C12),
    ("MEC-CC", 14, C12), ("MEC-NC", -14, C12)])
def test_default_quadrature_is_converged(generator, probe, target, channels):
    energies = np.asarray([0.4, 1.0, 3.0, 9.0, 15.0])
    coarse = channels(generator, probe, target)
    fine = channels(generator, probe, target, 1e-4)
    a = np.asarray(coarse.sigma(dict(coarse.parameters), energies))
    b = np.asarray(fine.sigma(dict(fine.parameters), energies))
    assert np.allclose(a, b, rtol=1e-3), (a / b - 1)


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


@pytest.mark.parametrize("probe, key", [(14, KF_P), (-14, KF_N), (14, REMOVAL)])
def test_pauli_edge_and_binding_derivatives_are_not_staircases(probe, key, channels):
    """The Fermi momentum of the recoil species is the Pauli edge and the
    removal energy moves the phase-space limits: both are moving boundaries.
    Compare autodiff with three steps, as for Wcut, so a slope that only holds
    between quadrature nodes or histogram points would show."""
    energies = np.asarray([0.6, 5.0])
    channel = channels("QEL-CC", probe, C12)
    assert key in channel.differentiable
    base = dict(channel.parameters)
    value = float(base[key])
    _, tangent = jax.jvp(lambda x: channel.sigma({**base, key: x}, energies), (value,), (1.0,))
    tangent = np.asarray(tangent)
    for step in (1e-4, 3e-4, 1e-3):
        finite = (np.asarray(channel.sigma({**base, key: value + step}, energies)) -
                  np.asarray(channel.sigma({**base, key: value - step}, energies))) / (2 * step)
        assert np.allclose(tangent, finite, rtol=2e-3), (step, tangent, finite)


def test_staircase_parameters_are_not_declared_differentiable(channels):
    """GENIE tabulates the Bodek-Ritchie momentum distribution on a fixed grid
    and compares each grid point with the Fermi momentum and the tail cut, so
    the total is a staircase in both: the slope between two grid points
    (what autodiff sees) is not the slope over a few MeV."""
    for probe, struck in ((14, KF_N), (-14, KF_P)):
        channel = channels("QEL-CC", probe, C12)
        for key in (struck, "RFG-MomentumCutOff", "IntegralNuclearInfluenceCutoffEnergy"):
            assert key in channel.parameters and key not in channel.differentiable
        mec = channels("MEC-CC", probe, C12)
        assert struck in mec.parameters and struck not in mec.differentiable
    energies = np.asarray([1.0])
    channel = channels("QEL-CC", 14, C12)
    base = dict(channel.parameters)
    value = float(base[KF_N])
    _, tangent = jax.jvp(lambda x: channel.sigma({**base, KF_N: x}, energies), (value,), (1.0,))
    step = 3e-3
    finite = (np.asarray(channel.sigma({**base, KF_N: value + step}, energies)) -
              np.asarray(channel.sigma({**base, KF_N: value - step}, energies))) / (2 * step)
    assert abs(float(tangent[0]) / float(finite[0]) - 1) > 0.1


def test_step_at_the_nuclear_influence_cutoff(channels):
    """At or below the cutoff the nucleon is averaged over the Fermi gas, above
    it GENIE keeps one nucleon at rest: a step of about 1% on carbon."""
    channel = channels("QEL-CC", 14, C12)
    at, above = np.asarray(channel.sigma(dict(channel.parameters), np.asarray([CUTOFF, CUTOFF * (1 + 1e-9)])))
    below = float(channel.sigma(dict(channel.parameters), np.asarray([CUTOFF * (1 - 1e-6)]))[0])
    assert at == pytest.approx(below, rel=1e-5)
    assert 0.005 < above / at - 1 < 0.03


def test_parameters_are_shared_by_xml_name(channels):
    cc, nc = channels("QEL-CC", 14, C12), channels("QEL-NC", 14, C12)
    mec_cc, mec_nc = channels("MEC-CC", 14, C12), channels("MEC-NC", 14, C12)
    for key in ("QEL-Ma", "QEL-FA0", "AnomMagnMoment-P", "AnomMagnMoment-N", KF_P):
        assert cc.parameters[key] == nc.parameters[key]
    assert set(cc.parameters) <= set(mec_cc.parameters) and set(nc.parameters) <= set(mec_nc.parameters)
    assert cc.parameters["QEL-Ma"] == 0.99 and cc.parameters[REMOVAL] == 0.025 and cc.parameters[KF_N] == 0.221
    for key in ("EmpiricalMEC-FracCCQE", "EmpiricalMEC-FracPN_CC", "EmpiricalMEC-APower"):
        assert key in mec_cc.parameters
    assert "EmpiricalMEC-FracNCQE" in mec_nc.parameters


@pytest.mark.parametrize("generator, probe, target", [
    ("QEL-CC", -14, NEUTRON), ("QEL-CC", 14, PROTON), ("MEC-CC", 14, NEUTRON), ("MEC-NC", 14, PROTON),
    ("MEC-CC", 14, DEUTERIUM)])
def test_generator_absent_where_genie_produces_nothing(generator, probe, target, tune):
    assert build_channel(tune, generator, probe, target) is None


def test_deuterium_quasi_elastic_is_refused_not_guessed(tune):
    with pytest.raises(Unsupported):
        build_channel(tune, "QEL-CC", 14, DEUTERIUM)


@pytest.mark.parametrize("name, probe", [(TUNE, 14), (TUNE, -14), ("G18_02a_02_11b", 14)])
def test_whole_tune_builds(name, probe):
    model = build_tune(name, probe, C12, strict=False)
    assert model.unsupported == {}
    assert set(model.channels) | set(model.absent) == set(model.tune.generators())
    assert not set(model.channels) & set(model.absent)
    for generator in ("QEL-CC", "QEL-NC", "MEC-CC", "MEC-NC", "RES-CC", "RES-NC", "DIS-CC", "DIS-NC"):
        assert generator in model.channels
    total = np.asarray(model.total(energies=np.asarray([1.0, 5.0])))
    assert np.all(np.isfinite(total)) and np.all(total > 0)
    del model
    jax.clear_caches()
    gc.collect()

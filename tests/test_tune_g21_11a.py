"""G21_11a_00_000: the channels that differ from G18_10a, and the whole tune.

QEL-CC is genie::HybridXSecAlgorithm: nuclei go to the SuSAv2 carbon tensor,
free nucleons to Llewellyn-Smith. MEC-CC is genie::SuSAv2MECPXSec. The other
generators are those of G18_10a at different parameter values (untuned RES-Ma,
Wcut and scales, one more resonance), checked here for RES and DIS on a free
proton. References are exact gmkspl knots in validation/g21_11a/native_knots.json;
GENIE integrates all of them deterministically or with VEGAS at 5e-4.

Run through the memory guard:
    scripts/memguard.py --limit-gb 6 --timeout 900 -- .venv/bin/python -m pytest tests/test_tune_g21_11a.py -q -p no:warnings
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

from genie_diff_scanner.models import mec_general, nuclear_general  # noqa: E402
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre  # noqa: E402
from genie_diff_scanner.tunes import Unsupported, build_channel, build_tune, resolve_tune  # noqa: E402
from genie_diff_scanner.tunes.channels import mec_susav2, qe_susav2  # noqa: E402
from genie_diff_scanner.tunes.resolve import DEFAULT_CONFIG_ROOT  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
KNOTS = ROOT / "validation/g21_11a/native_knots.json"
TUNE = "G21_11a_00_000"
HE4, C12, O16, AR40, FE56 = 1000020040, 1000060120, 1000080160, 1000180400, 1000260560
PROTON, NEUTRON, DEUTERIUM = 1000010010, 1000000010, 1000010020
Q3MAX = "NSV-Q3Max"
REMOVAL_C, REMOVAL_AR = "RFG-NucRemovalE@Pdg=1000060120", "RFG-NucRemovalE@Pdg=1000180400"
KF_C, KF_CA = "FermiMomentumTable/SuSA:kf-p@Pdg=1000060120", "FermiMomentumTable/SuSA:kf-p@Pdg=1000200400"

pytestmark = pytest.mark.skipif(not DEFAULT_CONFIG_ROOT.is_dir(), reason="GENIE config tree not available")

# (generator, target): parameters whose derivative is checked with neutrinos.
# Argon, because on carbon the removal energies and Fermi momenta drop out.
DERIVATIVES = {
    ("QEL-CC", AR40): ("QEL-CC-XSecScale", "CKM-Vud", REMOVAL_AR, REMOVAL_C, KF_CA, KF_C),
    ("MEC-CC", AR40): ("MEC-CC-XSecScale", "CKM-Vud", REMOVAL_AR, REMOVAL_C, KF_CA, KF_C),
    ("QEL-CC", NEUTRON): ("QEL-Ma", "QEL-FA0", "CabibboAngle"),
}
# Relative tolerance against a gmkspl knot. VEGAS runs at 5e-4; DIS is looser
# at its first knots above threshold.
TOLERANCE = {"QEL-CC": 5e-4, "MEC-CC": 5e-4, "RES-CC": 5e-4, "RES-NC": 5e-4, "DIS-CC": 1e-3, "DIS-NC": 1e-3}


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


def _central(channel, key, energies, step):
    base = dict(channel.parameters)
    return (np.asarray(channel.sigma({**base, key: base[key] + step}, energies)) -
            np.asarray(channel.sigma({**base, key: base[key] - step}, energies))) / (2 * step)


def _tangent(channel, key, energies, at=None):
    base = dict(channel.parameters)
    value = float(base[key] if at is None else at)
    return np.asarray(jax.jvp(lambda x: channel.sigma({**base, key: x}, energies), (value,), (1.0,))[1])


@pytest.mark.parametrize("case", _knot_cases())
def test_total_matches_gmkspl_knots(case, channels, knots):
    generator, probe, target = case.split("|")
    entry = knots[case]
    energies = np.asarray(entry["energy_GeV"])
    channel = channels(generator, int(probe), int(target))
    port = np.asarray(channel.sigma(dict(channel.parameters), energies))
    assert np.allclose(port, entry["xsec"], rtol=TOLERANCE[generator], atol=0.0), (case, port / np.asarray(entry["xsec"]) - 1)


@pytest.mark.parametrize("generator, probe, target", [
    ("QEL-CC", 14, C12), ("QEL-CC", -14, AR40), ("QEL-CC", 14, NEUTRON), ("MEC-CC", 14, C12), ("MEC-CC", -14, FE56)])
def test_default_quadrature_is_converged(generator, probe, target, channels):
    energies = np.asarray([0.4, 1.0, 3.0, 9.0, 15.0])
    coarse = channels(generator, probe, target)
    fine = channels(generator, probe, target, 1e-4)
    a = np.asarray(coarse.sigma(dict(coarse.parameters), energies))
    b = np.asarray(fine.sigma(dict(fine.parameters), energies))
    assert np.allclose(a, b, rtol=1e-3), (a / b - 1)


@pytest.mark.parametrize("generator, target, key", [(g, t, k) for (g, t), keys in DERIVATIVES.items() for k in keys])
def test_autodiff_matches_finite_differences(generator, target, key, channels):
    energies = np.asarray([0.7, 3.0])
    channel = channels(generator, 14, target)
    assert key in channel.differentiable
    tangent = _tangent(channel, key, energies)
    finite = _central(channel, key, energies, 1e-4 * abs(channel.parameters[key]))
    scale = max(np.abs(finite).max(), np.abs(tangent).max())
    assert scale > 0
    assert np.allclose(tangent, finite, atol=1e-4 * scale), key


@pytest.mark.parametrize("generator", ["QEL-CC", "MEC-CC"])
def test_removal_energy_derivative_is_not_a_staircase(generator, channels):
    """The removal energy slides the carbon tensor along q0, so every panel
    edge of the integral moves with it. Compare autodiff with three steps: a
    slope that only held between quadrature nodes would show."""
    energies = np.asarray([0.6, 5.0])
    channel = channels(generator, 14, AR40)
    tangent = _tangent(channel, REMOVAL_AR, energies)
    for step in (1e-4, 3e-4, 1e-3):
        finite = _central(channel, REMOVAL_AR, energies, step)
        assert np.allclose(tangent, finite, rtol=5e-3), (step, tangent, finite)


def test_q3max_follows_the_lepton_rectangle(channels):
    """NSV-Q3Max is the corner of GENIE's rectangle in the lepton variables.
    With the tensors ending at q3 = 2 GeV, a larger Q3Max changes nothing (the
    last q0 panel ends elsewhere, which moves the MEC total by 2e-8) and a
    smaller one removes phase space once the energy is above it."""
    energies = np.asarray([1.0, 5.0])
    for generator in ("QEL-CC", "MEC-CC"):
        channel = channels(generator, 14, C12)
        base = dict(channel.parameters)
        assert base[Q3MAX] == 2.0
        nominal, larger, smaller = (np.asarray(channel.sigma({**base, Q3MAX: value}, energies)) for value in (2.0, 2.5, 1.5))
        assert np.allclose(nominal, larger, rtol=1e-6, atol=0.0)
        assert smaller[0] == nominal[0] and 0.90 < smaller[1] / nominal[1] < 0.99


def test_q3max_gradient_is_declared_only_where_three_steps_agree(channels):
    """At the tune value, Q3Max = 2 GeV sits where the rectangle stops cutting
    into the tensor: the slope is zero (and autodiff says so) but the total
    falls just below, so a central difference is not zero at any step and
    neither channel declares a gradient there. Below that value the MEC total
    passes the three-step test."""
    energies = np.asarray([3.0, 8.0])
    for generator in ("QEL-CC", "MEC-CC"):
        channel = channels(generator, 14, C12)
        assert Q3MAX in channel.parameters and Q3MAX not in channel.differentiable
        assert any(Q3MAX in note for note in channel.notes)
    channel = channels("MEC-CC", 14, C12)
    base = dict(channel.parameters)
    nominal = np.asarray(channel.sigma(base, energies))
    assert np.all(np.abs(_tangent(channel, Q3MAX, energies)) < 1e-9 * nominal)
    assert np.all(np.asarray(channel.sigma({**base, Q3MAX: 1.9}, energies)) < nominal * (1 - 1e-5))
    tangent = _tangent(channel, Q3MAX, energies, at=1.5)
    for step in (1e-4, 3e-4, 1e-3):
        finite = (np.asarray(channel.sigma({**base, Q3MAX: 1.5 + step}, energies)) -
                  np.asarray(channel.sigma({**base, Q3MAX: 1.5 - step}, energies))) / (2 * step)
        assert np.allclose(tangent, finite, rtol=2e-3), (step, tangent, finite)


def test_mec_total_at_energies_on_the_tensor_grid(channels):
    """An energy that is a multiple of the 5 MeV tensor step used to give NaN:
    panel edges then coincide up to rounding and a cosine landed one ulp above 1."""
    channel = channels("MEC-CC", 14, C12)
    exact = np.asarray(channel.sigma(dict(channel.parameters), np.asarray([0.5, 1.0])))
    beside = np.asarray(channel.sigma(dict(channel.parameters), np.asarray([0.5, 1.0]) * (1 + 1e-9)))
    assert np.all(np.isfinite(exact)) and np.all(exact > 0)
    assert np.allclose(exact, beside, rtol=1e-6)


def test_mec_rectangle_kernel_at_energies_on_the_tensor_grid(tune):
    """The same for models.mec_general.integral_q0_q3, where the defect was."""
    path = mec_susav2.tensor_path(tune, tune.algorithm(*tune.model("MEC-CC"))["HadronTensorAlg"], "MEC_FullAll")
    if not path.is_file():
        pytest.skip("GENIE hadron tensor tables not available")
    tensor = mec_susav2.tensor_table(str(path))[0]
    profile = mec_general.Profile(nuclear_general.Target(12, 6), 14)
    values = {"MEC-CC-XSecScale": 1.0, "CKM-Vud": 0.97417, mec_general.CARBON_REMOVAL: 0.02}
    rule = gauss_legendre(2)
    channel = build_channel(tune, "MEC-CC", 14, C12)
    for energy in (0.5, 1.0):
        value = float(mec_general.integral_q0_q3(tensor, profile, values, energy, (0.0, energy, 0.0, 2.0), rule).values[0])
        # With Q3Max at the end of the tensor this (q0, q3) rectangle is the whole lepton rectangle.
        assert value == pytest.approx(float(channel.sigma(dict(channel.parameters), np.asarray([energy]))[0]), rel=2e-4)


def test_subnormal_tensor_entry_is_read_as_zero(tune, channels):
    path = mec_susav2.tensor_path(tune, tune.algorithm(*tune.model("MEC-CC"))["HadronTensorAlg"], "MEC_FullAll")
    if not path.is_file():
        pytest.skip("GENIE hadron tensor tables not available")
    tensor, a, z, kind, zeroed = mec_susav2.tensor_table(str(path))
    assert (a, z, kind, zeroed) == (12, 6, "MEC_FullAll", 1)
    assert np.all(np.isfinite(np.asarray(tensor.values))) and float(tensor.values[0, 0, 2]) == 0.0
    assert any("read as zero" in note for note in channels("MEC-CC", 14, C12).notes)


def test_hybrid_routes_come_from_the_xml(tune, channels):
    owner, child, listed = qe_susav2.route(tune, 14, NEUTRON)
    assert (owner, child, listed) == ("genie::HybridXSecAlgorithm/SuSAv2-QEL", "genie::LwlynSmithQELCCPXSec/Dipole", True)
    assert qe_susav2.route(tune, 14, C12)[1:] == ("genie::SuSAv2QELPXSec/SuSAv2", False)
    assert channels("QEL-CC", 14, NEUTRON).algorithm.endswith("-> genie::LwlynSmithQELCCPXSec/Dipole")
    assert channels("QEL-CC", -14, PROTON).algorithm.endswith("-> genie::LwlynSmithQELCCPXSec/Dipole")
    assert channels("QEL-CC", 14, C12).algorithm.endswith("-> genie::SuSAv2QELPXSec/SuSAv2")


class _OtherDefault:
    """The tune with another default child in the hybrid's routing table."""

    def __init__(self, tune, default):
        self._tune, self._default = tune, default

    def algorithm(self, name, config="Default"):
        settings = self._tune.algorithm(name, config)
        if name.startswith("genie::HybridXSecAlgorithm"):
            settings = {**settings, "DefaultXSecAlg": self._default}
        return settings

    def __getattr__(self, name):
        return getattr(self._tune, name)


def test_routing_that_is_not_built_is_refused(tune):
    with pytest.raises(Unsupported, match="routing"):
        build_channel(_OtherDefault(tune, "genie::NievesQELCCPXSec/Dipole"), "QEL-CC", 14, C12)
    with pytest.raises(Unsupported, match="Model-Config"):
        build_channel(_OtherDefault(tune, "genie::SuSAv2QELPXSec/CRPA"), "QEL-CC", 14, C12)


def test_parameters_are_read_from_the_tune(channels):
    qe_argon, mec_argon = channels("QEL-CC", 14, AR40), channels("MEC-CC", 14, AR40)
    for channel in (qe_argon, mec_argon):
        assert channel.parameters[Q3MAX] == 2.0 and channel.parameters["CKM-Vud"] == 0.97417
        assert channel.parameters[REMOVAL_C] == 0.020 and channel.parameters[REMOVAL_AR] == 0.028
        assert channel.parameters[KF_C] == 0.228 and channel.parameters[KF_CA] == 0.241   # argon takes calcium's row
    # On carbon itself nothing is rescaled, so those four are not parameters.
    assert set(channels("QEL-CC", 14, C12).parameters) == {"QEL-CC-XSecScale", "CKM-Vud", Q3MAX}
    assert set(channels("MEC-CC", 14, C12).parameters) == {"MEC-CC-XSecScale", "CKM-Vud", Q3MAX}
    assert channels("QEL-CC", 14, NEUTRON).parameters["QEL-Ma"] == 0.99


@pytest.mark.parametrize("generator, probe, target", [
    ("QEL-CC", -14, NEUTRON), ("QEL-CC", 14, PROTON), ("QEL-CC", 12, PROTON), ("MEC-CC", 14, NEUTRON),
    ("MEC-CC", 14, DEUTERIUM), ("MEC-CC", 11, C12)])
def test_generator_absent_where_genie_produces_nothing(generator, probe, target, tune):
    assert build_channel(tune, generator, probe, target) is None


def test_below_threshold_is_zero_not_nan(channels):
    for generator in ("QEL-CC", "MEC-CC"):
        channel = channels(generator, 14, C12)
        assert float(channel.sigma(dict(channel.parameters), np.asarray([0.05]))[0]) == 0.0


@pytest.mark.parametrize("probe", [14, -14])
def test_whole_tune_builds(probe):
    model = build_tune(TUNE, probe, C12, strict=False)
    assert model.unsupported == {}
    assert set(model.channels) | set(model.absent) == set(model.tune.generators())
    assert not set(model.channels) & set(model.absent)
    for generator in ("QEL-CC", "QEL-NC", "MEC-CC", "MEC-NC", "RES-CC", "RES-NC", "DIS-CC", "DIS-NC"):
        assert generator in model.channels
    # Untuned values of this tune, where G18_10a_02_11a has tuned ones.
    assert model.parameters["RES-Ma"] == 1.12 and model.parameters["Wcut"] == 1.7 and model.parameters["QEL-Ma"] == 0.99
    total = np.asarray(model.total(energies=np.asarray([1.0, 5.0])))
    assert np.all(np.isfinite(total)) and np.all(total > 0)
    del model
    jax.clear_caches()
    gc.collect()

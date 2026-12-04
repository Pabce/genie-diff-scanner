"""GEM21_11a_00_000: the electron-scattering tune, every generator of its list.

QEL-EM is genie::HybridXSecAlgorithm: nuclei go to the SuSAv2 electromagnetic
carbon tensors, a free nucleon to genie::RosenbluthPXSec. MEC-EM is
genie::SuSAv2MECPXSec with its electromagnetic tensor. RES-EM is
genie::BergerSehgalRESPXSec2014 and DIS-EM genie::KNOTunedQPMDISPXSec, both
with the photon. References are exact gmkspl knots in
validation/gem21_11a/native_knots.json, all from unmodified GENIE.

Run through the memory guard:
    scripts/memguard.py --limit-gb 6 --timeout 900 -- .venv/bin/python -m pytest tests/test_tune_gem21_11a.py -q -p no:warnings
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
from genie_diff_scanner.tunes.channels import qe_susav2  # noqa: E402
from genie_diff_scanner.tunes.resolve import DEFAULT_CONFIG_ROOT  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
KNOTS = ROOT / "validation/gem21_11a/native_knots.json"
TUNE = "GEM21_11a_00_000"
ELECTRON = 11
C12, AR40, FE56 = 1000060120, 1000180400, 1000260560
PROTON, NEUTRON, DEUTERIUM = 1000010010, 1000000010, 1000010020
GENERATORS = ("QEL-EM", "MEC-EM", "RES-EM", "DIS-EM")
Q3MAX, FLOOR = "NSV-Q3Max", "EM-Q2-min"
REMOVAL_C, REMOVAL_AR = "RFG-NucRemovalE@Pdg=1000060120", "RFG-NucRemovalE@Pdg=1000180400"
KF_C, KF_CA = "FermiMomentumTable/SuSA:kf-p@Pdg=1000060120", "FermiMomentumTable/SuSA:kf-p@Pdg=1000200400"

pytestmark = pytest.mark.skipif(not DEFAULT_CONFIG_ROOT.is_dir(), reason="GENIE config tree not available")

# (generator, target): parameters whose derivative is checked. Argon for the
# tensor channels, because on carbon the Fermi momenta drop out.
DERIVATIVES = {
    ("QEL-EM", AR40): ("QEL-EM-XSecScale", FLOOR, REMOVAL_AR, REMOVAL_C, KF_CA, KF_C),
    ("MEC-EM", AR40): ("MEC-EM-XSecScale", FLOOR, REMOVAL_AR, REMOVAL_C, KF_CA, KF_C),
    ("MEC-EM", C12): (REMOVAL_C,),
    ("QEL-EM", PROTON): ("QEL-EM-XSecScale", FLOOR, "AnomMagnMoment-P"),
    ("RES-EM", PROTON): ("RES-EM-XSecScale", "RES-Mv", "RES-Omega", "Wcut", FLOOR),
    ("DIS-EM", PROTON): ("DIS-EM-XSecScale", "NRB-EM-XSecScale", "Wcut", FLOOR, "BY-A"),
}
# Relative tolerance against a gmkspl knot. VEGAS runs at 5e-4 for the tensor
# channels; for RES and DIS GENIE interpolates a cache of free-nucleon totals
# in energy (and, for DIS, a cached spline of the low-W factor in W), which
# costs it up to 1.4e-3 (RES) and 2.2e-3 (DIS) below 1.5 GeV.
TOLERANCE = {"QEL-EM": 5e-4, "MEC-EM": 5e-4, "RES-EM": 2e-3, "DIS-EM": 3e-3}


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
    def get(generator, target, accuracy=1e-3):
        key = (generator, target, accuracy)
        if key not in _BUILT:
            _BUILT[key] = build_channel(tune, generator, ELECTRON, target, accuracy=accuracy)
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


def _central(channel, key, energies, step, at=None):
    base = dict(channel.parameters)
    value = float(base[key] if at is None else at)
    return (np.asarray(channel.sigma({**base, key: value + step}, energies)) -
            np.asarray(channel.sigma({**base, key: value - step}, energies))) / (2 * step)


def _tangent(channel, key, energies):
    base = dict(channel.parameters)
    return np.asarray(jax.jvp(lambda x: channel.sigma({**base, key: x}, energies), (float(base[key]),), (1.0,))[1])


@pytest.mark.parametrize("case", _knot_cases())
def test_total_matches_gmkspl_knots(case, channels, knots):
    generator, probe, target = case.split("|")
    assert int(probe) == ELECTRON
    entry = knots[case]
    energies = np.asarray(entry["energy_GeV"])
    channel = channels(generator, int(target))
    port = np.asarray(channel.sigma(dict(channel.parameters), energies))
    assert np.allclose(port, entry["xsec"], rtol=TOLERANCE[generator], atol=0.0), (case, port / np.asarray(entry["xsec"]) - 1)


@pytest.mark.parametrize("generator, target", [
    ("QEL-EM", C12), ("QEL-EM", AR40), ("QEL-EM", PROTON), ("MEC-EM", FE56), ("RES-EM", PROTON), ("RES-EM", NEUTRON),
    ("DIS-EM", PROTON)])
def test_default_quadrature_is_converged(generator, target, channels):
    energies = np.asarray([0.4, 1.0, 3.0, 9.0])
    coarse = channels(generator, target)
    fine = channels(generator, target, 1e-4)
    a = np.asarray(coarse.sigma(dict(coarse.parameters), energies))
    b = np.asarray(fine.sigma(dict(fine.parameters), energies))
    assert np.all(b > 0)
    assert np.allclose(a, b, rtol=1e-3), (a / b - 1)


@pytest.mark.parametrize("generator, target, key", [(g, t, k) for (g, t), keys in DERIVATIVES.items() for k in keys])
def test_autodiff_matches_finite_differences(generator, target, key, channels):
    energies = np.asarray([0.7, 3.0])
    channel = channels(generator, target)
    assert key in channel.differentiable
    tangent = _tangent(channel, key, energies)
    finite = _central(channel, key, energies, 1e-4 * abs(channel.parameters[key]))
    scale = max(np.abs(finite).max(), np.abs(tangent).max())
    assert scale > 0
    assert np.allclose(tangent, finite, atol=1e-4 * scale), (key, tangent, finite)


@pytest.mark.parametrize("generator", ["RES-EM", "DIS-EM"])
def test_wcut_derivative_is_not_a_staircase(generator, channels):
    """Wcut is a moving integration limit: compare autodiff with three small
    steps, so that a slope that only held between quadrature nodes would show."""
    energies = np.asarray([2.0, 8.0])
    channel = channels(generator, PROTON)
    tangent = _tangent(channel, "Wcut", energies)
    for step in (1e-4, 3e-4, 1e-3):
        finite = _central(channel, "Wcut", energies, step)
        assert np.allclose(tangent, finite, rtol=5e-3, atol=1e-3 * np.abs(tangent).max()), (step, tangent, finite)


@pytest.mark.parametrize("generator, target, key", [
    ("QEL-EM", AR40, REMOVAL_AR), ("MEC-EM", AR40, REMOVAL_AR), ("MEC-EM", C12, FLOOR), ("RES-EM", NEUTRON, FLOOR),
    ("DIS-EM", NEUTRON, FLOOR)])
def test_moving_edges_are_not_a_staircase(generator, target, key, channels):
    """The removal energy slides the carbon tensor along q0 and EM-Q2-min is
    the lower limit of every Q2 integral: three steps against autodiff. The
    steps stop at 3e-4: the totals curve, and at 1e-3 the central difference
    of the MEC removal-energy slope at 5 GeV is already 2.7% off by its h^2
    term (the mismatch falls as h^2 down to 3e-5)."""
    energies = np.asarray([0.6, 5.0])
    channel = channels(generator, target)
    tangent = _tangent(channel, key, energies)
    for step in (3e-5, 1e-4, 3e-4):
        finite = _central(channel, key, energies, step)
        assert np.allclose(tangent, finite, rtol=5e-3, atol=1e-3 * np.abs(tangent).max()), (step, tangent, finite)


def test_pdf_floor_derivative_exists_above_the_grid_floor_only(channels):
    """DIS-EM totals in PDF-Q2min: the tangent against central differences on the branch above 0.8 GeV^2, where
    0.80001 reproduces the nominal total; at or below 0.8 the tangent is NaN, not the zero of the constant branch."""
    channel = channels("DIS-EM", PROTON)
    key, energies = "PDF-Q2min", np.asarray([1.5, 4.0])
    assert key in channel.differentiable and channel.parameters[key] == 0.8
    base = dict(channel.parameters)
    sigma = lambda value: np.asarray(channel.sigma({**base, key: value}, energies))
    tangent = lambda value: np.asarray(jax.jvp(lambda x: channel.sigma({**base, key: x}, energies), (value,), (1.0,))[1])
    assert np.allclose(sigma(0.80001), sigma(0.8), rtol=1e-12)
    for at, step in ((0.80001, 5e-6), (0.9, 1e-4), (1.1, 1e-4)):
        finite = (sigma(at + step) - sigma(at - step)) / (2 * step)
        assert np.all(finite != 0) and np.allclose(tangent(at), finite, rtol=1e-5), (at, tangent(at), finite)
    assert np.all(np.isnan(tangent(0.8))) and np.all(np.isnan(tangent(0.5)))
    other = np.asarray(jax.jvp(lambda x: channel.sigma({**base, "BY-A": x}, energies), (base["BY-A"],), (1.0,))[1])
    assert np.all(np.isfinite(other))


def test_q3max_is_a_parameter_without_gradient(channels):
    """NSV-Q3Max is the corner of GENIE's lepton rectangle. The tensors end at
    q3 = 2 GeV, the tune value: a larger Q3Max changes nothing and a smaller
    one removes phase space once the energy is above it (little of it: with
    the photon pole the electron cross section sits at small q3)."""
    energies = np.asarray([1.0, 5.0])
    for generator in ("QEL-EM", "MEC-EM"):
        channel = channels(generator, C12)
        base = dict(channel.parameters)
        assert base[Q3MAX] == 2.0 and Q3MAX not in channel.differentiable
        assert any(Q3MAX in note for note in channel.notes)
        nominal, larger, smaller = (np.asarray(channel.sigma({**base, Q3MAX: value}, energies)) for value in (2.0, 2.5, 1.5))
        assert np.allclose(nominal, larger, rtol=1e-6, atol=0.0)
        assert smaller[0] == nominal[0] and 0.90 < smaller[1] / nominal[1] < 1 - 1e-5


def test_hybrid_routes_come_from_the_xml(tune, channels):
    owner, child, listed = qe_susav2.route(tune, ELECTRON, PROTON, "QEL-EM", 2212)
    assert (owner, child, listed) == ("genie::HybridXSecAlgorithm/SuSAv2-QEL", "genie::RosenbluthPXSec/Default", True)
    assert qe_susav2.route(tune, ELECTRON, NEUTRON, "QEL-EM", 2112)[1:] == ("genie::RosenbluthPXSec/Default", True)
    assert qe_susav2.route(tune, ELECTRON, C12, "QEL-EM", 2212)[1:] == ("genie::SuSAv2QELPXSec/SuSAv2", False)
    assert channels("QEL-EM", PROTON).algorithm.endswith("-> genie::RosenbluthPXSec/Default")
    assert channels("QEL-EM", C12).algorithm.endswith("-> genie::SuSAv2QELPXSec/SuSAv2")


def test_parameters_are_read_from_the_tune(tune, channels):
    floor = tune.common("Kinematics")[FLOOR]
    assert floor == 0.02
    for generator in GENERATORS:
        assert channels(generator, C12).parameters[FLOOR] == floor
    qe_argon, mec_argon = channels("QEL-EM", AR40), channels("MEC-EM", AR40)
    for channel in (qe_argon, mec_argon):
        assert channel.parameters[Q3MAX] == 2.0
        assert channel.parameters[REMOVAL_C] == 0.020 and channel.parameters[REMOVAL_AR] == 0.028
        assert channel.parameters[KF_C] == 0.228 and channel.parameters[KF_CA] == 0.241   # argon takes calcium's row
    # On carbon the quasi-elastic shift cancels; the MEC one keeps carbon's removal energy.
    assert set(channels("QEL-EM", C12).parameters) == {"QEL-EM-XSecScale", FLOOR, Q3MAX}
    assert set(channels("MEC-EM", C12).parameters) == {"MEC-EM-XSecScale", FLOOR, Q3MAX, REMOVAL_C}
    res = channels("RES-EM", C12).parameters
    xml = tune.algorithm(*tune.model("RES-EM"))
    assert (res["RES-Mv"], res["RES-Omega"], res["Wcut"], res["RES-EM-XSecScale"]) == (
        xml["RES-Mv"], xml["RES-Omega"], xml["Wcut"], xml["RES-EM-XSecScale"]) == (0.84, 1.05, 1.7, 1.0)
    assert "RES-Ma" not in res and "CKM-Vud" not in res
    dis = channels("DIS-EM", C12).parameters
    assert dis["Wcut"] == 1.7 and dis["DIS-EM-XSecScale"] == 1.0 and dis["NRB-EM-XSecScale"] == 1.0
    assert "DIS-CC-XSecScale" not in dis and "DIS-HMultWgt-vp-EM-m2" in dis and "DIS-HMultWgt-vp-CC-m2" not in dis


@pytest.mark.parametrize("generator, probe, target", [
    ("QEL-EM", 14, C12), ("MEC-EM", -14, C12), ("RES-EM", 12, PROTON), ("DIS-EM", 16, C12),
    ("MEC-EM", ELECTRON, PROTON), ("MEC-EM", ELECTRON, DEUTERIUM), ("MEC-CC", ELECTRON, C12), ("QEL-CC", ELECTRON, C12)])
def test_generator_absent_where_genie_produces_nothing(generator, probe, target, tune):
    if generator.endswith("-CC"):
        tune = resolve_tune("G21_11a_00_000")
    assert build_channel(tune, generator, probe, target) is None


@pytest.mark.parametrize("generator", GENERATORS)
@pytest.mark.parametrize("probe", [-11, 13])
def test_other_charged_leptons_are_refused(generator, probe, tune):
    with pytest.raises(Unsupported, match="only electrons"):
        build_channel(tune, generator, probe, C12)


def test_below_threshold_is_zero_not_nan(channels):
    for generator in GENERATORS:
        channel = channels(generator, C12)
        assert float(channel.sigma(dict(channel.parameters), np.asarray([0.01]))[0]) == 0.0


def test_whole_tune_builds(knots):
    model = build_tune(TUNE, ELECTRON, C12, strict=False)
    assert model.unsupported == {} and model.absent == ()
    assert set(model.channels) == set(model.tune.generators()) == set(GENERATORS)
    assert model.parameters[FLOOR] == 0.02 and model.parameters["Wcut"] == 1.7
    total = np.asarray(model.total(energies=np.asarray([1.0, 5.0])))
    assert np.all(np.isfinite(total)) and np.all(total > 0)
    # The floor reaches all four channels and each defines its derivative.
    assert all(FLOOR in channel.differentiable for channel in model.channels.values())
    del model
    jax.clear_caches()
    gc.collect()


def test_whole_tune_builds_on_argon_and_hydrogen():
    argon = build_tune(TUNE, ELECTRON, AR40, strict=False)
    assert argon.unsupported == {} and set(argon.channels) == set(GENERATORS)
    hydrogen = build_tune(TUNE, ELECTRON, PROTON, strict=False)
    assert hydrogen.unsupported == {} and hydrogen.absent == ("MEC-EM",)
    assert set(hydrogen.channels) == {"QEL-EM", "RES-EM", "DIS-EM"}


@pytest.mark.parametrize("sister", ["GEM21_11b_00_000", "GEM21_11c_00_000", "GEM21_11d_00_000"])
def test_sister_tunes_differ_only_in_hadron_transport(sister, tune):
    """GEM21_11b/c/d change HadronTransp-Model (final-state interactions),
    which cannot move an inclusive cross section: same XML otherwise, same
    channels, same parameter values."""
    other = resolve_tune(sister)
    for basename in ("CommonParam.xml", "EventGenerator.xml", "MECInteractionListGenerator.xml",
                     "TuneGeneratorList.xml", "ModelConfiguration.xml"):
        ours, theirs = tune.sets(basename), other.sets(basename)
        if basename == "ModelConfiguration.xml":
            ours = {name: {k: v for k, v in values.items() if k != "HadronTransp-Model"} for name, values in ours.items()}
            theirs = {name: {k: v for k, v in values.items() if k != "HadronTransp-Model"} for name, values in theirs.items()}
            assert tune.sets(basename)["Default"]["HadronTransp-Model"] != other.sets(basename)["Default"]["HadronTransp-Model"]
        assert ours == theirs, basename
    reference = build_tune(TUNE, ELECTRON, C12, strict=False)
    model = build_tune(sister, ELECTRON, C12, strict=False)
    assert model.unsupported == {} and set(model.channels) == set(GENERATORS)
    assert model.parameters == reference.parameters
    assert {g: c.algorithm for g, c in model.channels.items()} == {g: c.algorithm for g, c in reference.channels.items()}

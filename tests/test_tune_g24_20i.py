"""G24_20i_00_000 and AR23_20i_00_000 (the same configuration): changed channels and the whole tune.

QEL-CC is genie::NievesQELCCPXSec/ZExp on genie::LocalFGM/SpectralFunctionLikeWithCorrelation
(tunes.channels.qe_nieves_correlated). MEC-CC is genie::SuSAv2MECPXSec; QEL-NC and MEC-NC are
those of G18_10a at this tune's QEL-Ma. References are exact gmkspl knots in
validation/g24_20i/native_knots.json.

Local GENIE cannot integrate nuclear QEL-CC for this tune at nominal settings: its adaptive
angular integral never converges for the thrown nucleons. The neutrino knots come from a run
with that integral capped at 9600 evaluations, the antineutrino knots from a cap of 150.

Run through the memory guard:
    scripts/memguard.py --limit-gb 6 --timeout 900 -- .venv/bin/python -m pytest tests/test_tune_g24_20i.py -q -p no:warnings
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
from genie_diff_scanner.tunes.channels import qe_nieves_correlated  # noqa: E402
from genie_diff_scanner.tunes.resolve import DEFAULT_CONFIG_ROOT  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
KNOTS = ROOT / "validation/g24_20i/native_knots.json"
TUNE = "G24_20i_00_000"
C12, O16, AR40, FE56 = 1000060120, 1000080160, 1000180400, 1000260560
PROTON, NEUTRON = 1000010010, 1000000010
SRC, TAIL_END = "SRC-Fraction", "LFG-MomentumCutOff"
NUCLEAR_MODEL = "genie::LocalFGM/SpectralFunctionLikeWithCorrelation"

pytestmark = pytest.mark.skipif(not DEFAULT_CONFIG_ROOT.is_dir(), reason="GENIE config tree not available")

# Relative tolerance against a gmkspl knot. Nuclear QEL-CC is listed apart; QEL-CC here
# is the free nucleon, where the default angular rule leaves 1.3e-3 at 16 GeV.
TOLERANCE = {"QEL-CC": 2e-3, "MEC-CC": 5e-4, "QEL-NC": 1e-4, "MEC-NC": 1e-4}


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


def _knot_cases(select):
    if not KNOTS.is_file():
        return []
    return sorted(case for case in json.loads(KNOTS.read_text()) if select(*case.split("|")))


def _ratio(case, channels, knots):
    generator, probe, target = case.split("|")
    entry = knots[case]
    channel = channels(generator, int(probe), int(target))
    port = np.asarray(channel.sigma(dict(channel.parameters), np.asarray(entry["energy_GeV"])))
    return port / np.asarray(entry["xsec"])


def _central(channel, key, energies, step):
    base = dict(channel.parameters)
    return (np.asarray(channel.sigma({**base, key: base[key] + step}, energies)) -
            np.asarray(channel.sigma({**base, key: base[key] - step}, energies))) / (2 * step)


def _tangent(channel, key, energies):
    base = dict(channel.parameters)
    return np.asarray(jax.jvp(lambda x: channel.sigma({**base, key: x}, energies), (float(base[key]),), (1.0,))[1])


def _nuclear(generator, target):
    return generator == "QEL-CC" and int(target) not in (PROTON, NEUTRON)


@pytest.mark.parametrize("case", _knot_cases(lambda g, p, t: not _nuclear(g, t)))
def test_total_matches_gmkspl_knots(case, channels, knots):
    """Channels GENIE integrates deterministically, or with VEGAS at 5e-4 (MEC-CC)."""
    generator = case.split("|")[0]
    ratio = _ratio(case, channels, knots)
    assert np.allclose(ratio, 1.0, rtol=0.0, atol=TOLERANCE[generator]), (case, ratio - 1)


# The tests of nuclear QEL-CC are ordered so that each compiled channel is used up
# before the next one is built; the derivatives, which need the most memory, come last.

def test_more_tail_means_less_cross_section(channels):
    channel = channels("QEL-CC", 14, C12)
    base = dict(channel.parameters)
    energies = np.asarray([0.8])
    nominal, none, double = (float(channel.sigma({**base, SRC: value}, energies)[0]) for value in (0.12, 1e-9, 0.24))
    assert double < nominal < none and 2e-3 < (none - nominal) / nominal < 1e-2
    assert float(channel.sigma(base, np.asarray([0.05]))[0]) == 0.0              # below threshold: zero, not NaN


def test_default_quadrature_is_converged(channels):
    energies = np.asarray([0.6, 12.0])
    coarse, fine = channels("QEL-CC", 14, C12), channels("QEL-CC", 14, C12, 1e-4)
    a = np.asarray(coarse.sigma(dict(coarse.parameters), energies))
    b = np.asarray(fine.sigma(dict(fine.parameters), energies))
    assert np.allclose(a, b, rtol=2e-3), (a / b - 1)


@pytest.mark.parametrize("case", _knot_cases(lambda g, p, t: _nuclear(g, t) and int(p) > 0))
def test_nuclear_qel_cc_matches_capped_gmkspl_for_neutrinos(case, channels, knots):
    """Against GENIE with its angular integral capped at 9600 evaluations, which is
    where its value has stopped depending on the cap. One run of 500 thrown
    nucleons per knot (0.4 to 0.8% noise); the knot above 10 GeV uses the removal
    energy of a single thrown nucleon, where this channel takes the mean."""
    ratio = _ratio(case, channels, knots)
    assert np.allclose(ratio, 1.0, rtol=0.0, atol=2.5e-2), (case, ratio - 1)


@pytest.mark.parametrize("case", _knot_cases(lambda g, p, t: _nuclear(g, t) and int(p) < 0))
def test_nuclear_qel_cc_is_near_capped_gmkspl_for_antineutrinos(case, channels, knots):
    """This reference is only qualitative. The only antineutrino runs have GENIE's
    angular integral capped at 150 evaluations; for neutrinos that cap agrees with
    the converged one within 1 to 2% from 1 GeV up, and not below or above 10 GeV,
    so only knots between 1 and 10 GeV are stored."""
    ratio = _ratio(case, channels, knots)
    assert np.allclose(ratio, 1.0, rtol=0.0, atol=3e-2), (case, ratio - 1)


@pytest.mark.parametrize("target, neutrons", [(O16, 8), (FE56, 30)])
def test_other_nuclei_build(target, neutrons, channels):
    channel = channels("QEL-CC", 14, target)
    per_neutron = np.asarray(channel.sigma(dict(channel.parameters), np.asarray([1.0, 12.0]))) / neutrons
    assert np.all(per_neutron > 1.7e-11) and np.all(per_neutron < 2.4e-11)      # carbon and argon: 2.0 to 2.1e-11


@pytest.mark.parametrize("key", [SRC, TAIL_END])
def test_tail_derivative_is_not_a_staircase(key, channels):
    """The tail lowers the total by 4e-3. One momentum rule for sphere and tail
    together slides its nodes with SRC-Fraction across kinks of the response: its
    slope was 20% off and autodiff another 15% from that, agreeing with a tiny
    step only. Sphere and tail are integrated separately here, so the two keys
    enter through a smooth mixing weight. Autodiff against the smallest step at
    1e-4, then against two larger ones, as for Wcut."""
    energies = np.asarray([0.8, 12.0])
    channel = channels("QEL-CC", 14, C12)
    assert key in channel.differentiable
    tangent = _tangent(channel, key, energies)
    assert np.all(np.abs(tangent) > 0)
    finite = _central(channel, key, energies, 1e-3 * channel.parameters[key])
    assert np.allclose(tangent, finite, rtol=0.0, atol=1e-4 * np.abs(tangent).max()), (tangent, finite)
    for relative in (1e-2, 1e-1):
        finite = _central(channel, key, energies, relative * channel.parameters[key])
        assert np.allclose(tangent, finite, rtol=5e-3), (relative, tangent, finite)


def test_parameters_are_read_from_the_tune(channels, tune):
    channel = channels("QEL-CC", 14, AR40)
    removal = f"{NUCLEAR_MODEL}:RFG-NucRemovalE@Pdg=1000180400"
    assert channel.algorithm == "genie::NievesQELCCPXSec/ZExp"
    assert channel.parameters[SRC] == 0.12 and channel.parameters[TAIL_END] == 0.7
    assert channel.parameters[removal] == 0.010                      # the nuclear model's own value,
    assert tune.common("FermiGas")["RFG-NucRemovalE@Pdg=1000180400"] == 0.028   # not the common one MEC reads
    assert [channel.parameters[f"QEL-Z_A{k}"] for k in (1, 2, 3, 4)] == [2.30, -0.6, -3.8, 2.3]
    assert "QEL-Ma" not in channel.parameters
    for key in (SRC, TAIL_END, "QEL-Z_A1", "QEL-FA0", "QEL-T0", "QEL-Tcut", "CabibboAngle"):
        assert key in channel.differentiable
    # The removal offset has no declared gradient: autodiff of it is up to 0.7% off (see the notes).
    for key in (removal, "NUCL-R0", "IntegralNuclearInfluenceCutoffEnergy"):
        assert key in channel.parameters and key not in channel.differentiable
    assert any("RFG-NucRemovalE" in note and "gradient" in note for note in channel.notes)
    assert channels("QEL-NC", 14, AR40).parameters["QEL-Ma"] == 0.994989


def test_dispatch_leaves_the_plain_local_fermi_gas_alone(tune):
    assert qe_nieves_correlated.selected(tune, AR40)
    for name in ("G18_10a_02_11a", "G18_10i_00_000"):
        assert not qe_nieves_correlated.selected(resolve_tune(name), AR40)
    # Free nucleons have no nuclear model: the plain builder, same form factors.
    assert build_channel(tune, "QEL-CC", 14, NEUTRON).algorithm == "genie::NievesQELCCPXSec/ZExp"


class _OtherNuclearModel:
    """The tune with other settings of its LocalFGM configuration."""

    def __init__(self, tune, **changed):
        self._tune, self._changed = tune, changed

    def algorithm(self, name, config="Default"):
        settings = self._tune.algorithm(name, config)
        return {**settings, **self._changed} if name.startswith("genie::LocalFGM") else settings

    def __getattr__(self, name):
        return getattr(self._tune, name)


def test_other_correlated_configurations_are_refused(tune):
    for changed in ({"LFG-ForcePositiveErmv": False}, {"LFG-MomentumDependentErmv": False}, {"SRC-Fraction": 0.0}):
        with pytest.raises(Unsupported, match="correlated LocalFGM"):
            build_channel(_OtherNuclearModel(tune, **changed), "QEL-CC", 14, C12)


@pytest.mark.parametrize("generator, probe, target", [
    ("QEL-CC", -14, NEUTRON), ("QEL-CC", 14, PROTON), ("MEC-CC", 14, NEUTRON), ("MEC-NC", 14, PROTON)])
def test_generator_absent_where_genie_produces_nothing(generator, probe, target, tune):
    assert build_channel(tune, generator, probe, target) is None


@pytest.mark.parametrize("probe", [14, -14])
def test_whole_tune_builds(probe):
    model = build_tune(TUNE, probe, C12, strict=False)
    assert model.unsupported == {}
    assert set(model.channels) | set(model.absent) == set(model.tune.generators())
    assert not set(model.channels) & set(model.absent)
    for generator in ("QEL-CC", "QEL-NC", "MEC-CC", "MEC-NC", "RES-CC", "RES-NC", "DIS-CC", "DIS-NC"):
        assert generator in model.channels
    assert model.channels["QEL-CC"].algorithm == "genie::NievesQELCCPXSec/ZExp"
    assert model.channels["MEC-CC"].algorithm == "genie::SuSAv2MECPXSec/Default"
    # This tune's values, where G18_10a_02_11a has others.
    assert model.parameters[SRC] == 0.12 and model.parameters["NSV-Q3Max"] == 2.0
    assert model.parameters["RES-Ma"] == 1.088962 and model.parameters["Wcut"] == 1.809
    # The tune sets DIS-XSecScale, which genie::QPMDISPXSec does not read: its own 1.032 stays.
    assert model.parameters["DIS-CC-XSecScale"] == 1.032
    total = np.asarray(model.total(energies=np.asarray([1.0, 5.0])))
    assert np.all(np.isfinite(total)) and np.all(total > 0)
    del model
    jax.clear_caches()
    gc.collect()


@pytest.mark.parametrize("name, tail", [("AR23_20i_00_000", 0.12), ("G24_20i_06_22c", 0.151364)])
def test_other_names_of_the_configuration_build(name, tail):
    """AR23_20i is the same configuration under another name; G24_20i_06_22c retunes
    SRC-Fraction (and final-state parameters that no total depends on). Their totals
    are checked outside this file (validation/g24_20i/tune_level_summary.json)."""
    reference = build_tune(TUNE, 14, AR40, strict=False)
    model = build_tune(name, 14, AR40, strict=False)
    assert model.unsupported == {} and set(model.channels) == set(reference.channels)
    assert model.parameters[SRC] == tail
    changed = {key for key in reference.parameters if model.parameters[key] != reference.parameters[key]}
    assert changed == (set() if tail == 0.12 else {SRC})

"""G18_10a_02_11a: outgoing-lepton spectra of the neutrino generators (docs/SPECTRA.md).

MEC-CC is the Valencia tensor contraction itself and COH the Berger-Sehgal
density on the nucleus at rest: point densities. RES and DIS on a nucleus are
the weak free-nucleon density folded over the nuclear state of GENIE's event
chain (models.inelastic_fold); on a free nucleon they are the density with its
Jacobian. QEL-CC and QEL-NC give bin integrals only: GENIE has no lepton point
density for them (a nucleon average of an elastic line). MEC-NC is the
empirical model folded over the two-nucleon cluster
(tunes.channels.mec_empirical_fold; the fold itself is checked with electrons
and GENIE events in tests/test_spectra_g18_02a.py). The eight small
channels and the whole tune are in tests/test_spectra_g18_10a_small.py.

References are scanner point densities in validation/g18_10a/scanner_spectra.json
(nb per GeV per unit cosine; one generator list per current). The scanner's
nuclear fold subtracts charm from CC DIS at every W; GENIE's events and the
library keep the charm-hadron threshold, so DIS-CC on a nucleus is compared in
the scanner's convention (tunes.channels.dis.build_scanner_fold).

Run through the memory guard:
    scripts/memguard.py --limit-gb 6 --timeout 900 -- .venv/bin/python -m pytest tests/test_spectra_g18_10a.py -q -p no:warnings
"""
import dataclasses
import gc
import json
import os
import pathlib
import subprocess

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from genie_diff_scanner.models import inelastic_fold  # noqa: E402
from genie_diff_scanner.models.tensor_em import GEV2_TO_NB  # noqa: E402
from genie_diff_scanner.tunes import build_channel as _build_channel, resolve_tune  # noqa: E402
from genie_diff_scanner.tunes.channels import dis  # noqa: E402
from genie_diff_scanner.tunes.resolve import DEFAULT_CONFIG_ROOT  # noqa: E402


def build_channel(*args, **kwargs):
    """The channel in the raw convention: its ``spectrum`` is the plain average over nuclear states, the
    convention of the scanner references and of the identities in this file. GENIE's event convention, which
    ``spectrum`` is for resonance production and DIS on a nucleus (docs/OBSERVABLES.md), has
    tests/test_spectra_event.py."""
    channel = _build_channel(*args, **kwargs)
    if channel is None or channel.spectrum_raw is None:
        return channel
    return dataclasses.replace(channel, spectrum=channel.spectrum_raw, spectrum_raw=None)


ROOT = pathlib.Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "validation/g18_10a/scanner_spectra.json"
TUNE = "G18_10a_02_11a"
NUMU, NUMUBAR = 14, -14
C12, O16, AR40, FE56 = 1000060120, 1000080160, 1000180400, 1000260560
PROTON, NEUTRON = 1000010010, 1000000010
MUON = 0.1056583745
LIST = {"MEC-CC": "CCMEC", "RES-CC": "CCRES", "RES-NC": "NCRES", "DIS-CC": "CCDIS", "DIS-NC": "NCDIS"}
K1, K3, K6 = (1.0, 0.5), (3.0, 0.95), (6.0, 0.95)
CUT = (1.1137, 1.3137)       # at 3 GeV, W of a nucleon at rest passes Wcut = 1.928 GeV between these
CHARM = (1.4137, 1.8137)     # at 6 GeV, it passes the charm-hadron threshold, 2.81 GeV, between these

pytestmark = pytest.mark.skipif(not DEFAULT_CONFIG_ROOT.is_dir(), reason="GENIE config tree not available")


@pytest.fixture(scope="module")
def tune():
    return resolve_tune(TUNE)


@pytest.fixture(scope="module")
def reference():
    if not REFERENCE.is_file():
        pytest.skip("scanner reference not available")
    return json.loads(REFERENCE.read_text())


_BUILT = {}
MEMORY_CEILING_GB = 3.0


def _resident_gb():
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True, text=True).stdout
    return int(out.strip() or 0) / 1048576.0


@pytest.fixture(scope="module")
def channels(tune):
    def get(generator, probe, target, accuracy=1e-3, scanner_fold=False):
        """``scanner_fold``: DIS-CC as the scanner folds it over a nucleus (charm subtracted at every W)."""
        key = (generator, probe, target, accuracy, scanner_fold)
        if key not in _BUILT:
            build = dis.build_scanner_fold if scanner_fold else build_channel
            _BUILT[key] = build(tune, generator, probe, target, accuracy=accuracy)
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


def _density(channel, values, energy, eprime, cosine, chunk=4):
    """channel.spectrum in calls of ``chunk`` points (the last one padded), so a
    folded channel compiles one program whatever the number of points."""
    eprime = np.asarray(eprime, float)
    padded = np.concatenate([eprime, np.full(-len(eprime) % chunk, eprime[-1])])
    parts = [channel.spectrum(values, energy, padded[i:i + chunk], np.full(chunk, cosine)) for i in range(0, len(padded), chunk)]
    return jnp.concatenate(parts)[:len(eprime)]


def _spectrum_nb(channel, energy, eprime, cosine, values=None):
    return np.asarray(_density(channel, dict(channel.parameters) if values is None else values, energy, eprime, cosine)) * GEV2_TO_NB


def _tangent(evaluate, base, key):
    return np.asarray(jax.jvp(lambda x: evaluate({**base, key: x}), (float(base[key]),), (1.0,))[1])


def _central(evaluate, base, key, step):
    return (np.asarray(evaluate({**base, key: base[key] + step})) - np.asarray(evaluate({**base, key: base[key] - step}))) / (2 * step)


def _kinematics(reference, generator, probe, target, prefix=""):
    return reference[f"{prefix}{LIST[generator]}|{probe}|{target}"]["kinematics"]


# ---------------------------------------------------------------- check 1: the scanner

@pytest.mark.parametrize("probe, target", [(NUMU, C12), (NUMUBAR, O16), (NUMU, AR40), (NUMUBAR, FE56)])
def test_mec_cc_spectrum_is_the_scanner_point_density(probe, target, channels, reference):
    """GENIE samples the lepton from the Valencia tensor contraction: the same number, on every nucleus."""
    channel = channels("MEC-CC", probe, target)
    seen = 0.0
    for kinematic in _kinematics(reference, "MEC-CC", probe, target).values():
        port = _spectrum_nb(channel, kinematic["E"], kinematic["eprime"], kinematic["cos"])
        scan = np.asarray(kinematic["MEC-CC"])
        seen = max(seen, np.abs(scan).max())
        assert np.allclose(port, scan, rtol=1e-8, atol=1e-10 * max(np.abs(scan).max(), 1e-30)), (probe, target)
    assert seen > 0


@pytest.mark.parametrize("generator, probe, target, name", [("RES-CC", NUMU, C12, "E3_c095"), ("RES-NC", NUMUBAR, O16, "E1_c050"),
                                                            ("RES-CC", NUMUBAR, AR40, "E1_c090"), ("RES-NC", NUMU, FE56, "E3_c095")])
def test_folded_resonance_spectrum_matches_the_scanner(generator, probe, target, name, channels, reference):
    """The scanner averages 65536 nuclear states (524288 where it was refined). At 65536
    its fold is good to a few 1e-4 of the peak, and relatively worse where the spectrum is small."""
    channel = channels(generator, probe, target)
    kinematic = _kinematics(reference, generator, probe, target)[name]
    chosen = slice(1, None, 2)
    port = _spectrum_nb(channel, kinematic["E"], kinematic["eprime"][chosen], kinematic["cos"])
    scan = np.asarray(kinematic[generator])[chosen]
    peak = np.abs(kinematic[generator]).max()
    assert peak > 0
    assert np.allclose(port, scan, rtol=2e-3, atol=6e-4 * peak), (generator, probe, target, port / np.maximum(scan, 1e-30) - 1)


@pytest.mark.parametrize("generator, probe, target, name", [("DIS-CC", NUMU, C12, "E3_c095"), ("DIS-NC", NUMU, O16, "E3_c095"),
                                                            ("DIS-CC", NUMUBAR, FE56, "E6_c095"), ("DIS-NC", NUMUBAR, AR40, "E1_c050")])
def test_folded_dis_spectrum_matches_the_scanner(generator, probe, target, name, channels, reference):
    """The event chain's DIS: nuclear modification of the structure functions and the
    cached low-W spline. CC in the scanner's convention (charm subtracted at every W)."""
    channel = channels(generator, probe, target, scanner_fold=generator == "DIS-CC")
    kinematic = _kinematics(reference, generator, probe, target)[name]
    chosen = slice(1, None, 3)
    port = _spectrum_nb(channel, kinematic["E"], kinematic["eprime"][chosen], kinematic["cos"])
    scan = np.asarray(kinematic[generator])[chosen]
    peak = np.abs(kinematic[generator]).max()
    assert peak > 0
    assert np.allclose(port, scan, rtol=5e-3, atol=2e-3 * peak), (generator, probe, target, port / np.maximum(scan, 1e-30) - 1)


def test_dis_cc_keeps_the_charm_threshold_of_genie_events(channels, reference):
    """QPMDISPXSec subtracts the charm cross section. GENIE's DIS kinematics generator
    leaves the model's kinematic check on, so only above W = M_n + 1.87 GeV; the scanner's
    nuclear fold switches the check off and subtracts at every W. On a free nucleon the
    scanner keeps the threshold (next test, at 6 GeV through it). On a nucleus the library
    follows GENIE: the same as the scanner's convention where no state has charm either
    way, above it where W is between the charm-quark and the charm-hadron thresholds."""
    genie, scanner = channels("DIS-CC", NUMU, C12), channels("DIS-CC", NUMU, C12, scanner_fold=True)
    assert any("hadronic threshold" in note for note in genie.notes) and any("validation only" in note for note in scanner.notes)
    low = _kinematics(reference, "DIS-CC", NUMU, C12)["E1_c050"]            # W below 1.6 GeV: no charm either way
    eprime = low["eprime"][1:5]
    assert np.allclose(_spectrum_nb(genie, low["E"], eprime, low["cos"]), _spectrum_nb(scanner, low["E"], eprime, low["cos"]),
                       rtol=1e-6, atol=0.0)
    eprime = [0.3137, 0.7137, 2.1137, 2.5137]                                # 3 GeV: W near 2.4, 2.2, 1.3 and 1.1 GeV
    ratio = _spectrum_nb(genie, 3.0, eprime, 0.95) / _spectrum_nb(scanner, 3.0, eprime, 0.95)
    assert 1.02 < ratio[0] < 1.05 and 1.01 < ratio[1] < ratio[0] and np.allclose(ratio[2:], 1.0, atol=1e-4)


@pytest.mark.parametrize("generator, probe, target", [("RES-CC", NUMU, PROTON), ("RES-NC", NUMUBAR, NEUTRON), ("DIS-CC", NUMU, NEUTRON),
                                                      ("DIS-NC", NUMU, PROTON)])
def test_free_nucleon_spectrum_is_the_density_with_its_jacobian(generator, probe, target, channels, reference):
    """For DIS also at 6 GeV, where the charm subtraction of CC switches on at W = 2.81 GeV."""
    channel = channels(generator, probe, target)
    if generator.startswith("DIS"):
        assert "E6_c095" in _kinematics(reference, generator, probe, target)
    seen = 0.0
    for kinematic in _kinematics(reference, generator, probe, target).values():
        port = _spectrum_nb(channel, kinematic["E"], kinematic["eprime"], kinematic["cos"])
        scan = np.asarray(kinematic[generator])
        seen = max(seen, np.abs(scan).max())
        assert np.allclose(port, scan, rtol=1e-6, atol=1e-9 * max(np.abs(scan).max(), 1e-30)), (generator, probe, target)
    assert seen > 0


def test_spectra_follow_moved_parameters(channels, reference):
    """Every movable XML key of the five channels moved by up to 5% at once: the
    scanner with the moved XML against the spectra at the same values."""
    if f"moved|CCRES|{NUMU}|{C12}" not in reference:
        pytest.skip("moved-parameter scanner run not available")
    moved = reference["moved_parameters"]
    for generator in LIST:
        channel = channels(generator, NUMU, C12, scanner_fold=generator == "DIS-CC")
        values = {key: moved.get(key, value) for key, value in channel.parameters.items()}
        assert sum(values[key] != channel.parameters[key] for key in values) >= 1, generator
        kinematic = _kinematics(reference, generator, NUMU, C12, "moved|")["E3_c095"]
        nominal = _kinematics(reference, generator, NUMU, C12)["E3_c095"]
        folded = generator != "MEC-CC"
        chosen = slice(2, None, 3) if folded else slice(0, None, 1)
        port = _spectrum_nb(channel, kinematic["E"], kinematic["eprime"][chosen], kinematic["cos"], values)
        scan = np.asarray(kinematic[generator])[chosen]
        peak = np.abs(kinematic[generator]).max()
        assert np.allclose(port, scan, rtol=5e-3 if folded else 1e-8, atol=(2e-3 if folded else 1e-10) * peak), generator
        # ... and the move is visible: the nominal spectrum is somewhere else (MEC-CC has one
        # key, its scale, which this seed moves by 0.3%).
        assert np.abs(np.asarray(nominal[generator])[chosen] - scan).max() > (5e-3 if folded else 2e-3) * peak, generator


# ---------------------------------------------------------------- check 2: integrals

def test_qel_cc_bins_tile_the_total(channels):
    """The bins are the nucleon average of the total with the lepton bin as integration
    limits: one bin over the whole plane is the total, and a tiling adds up to it."""
    channel = channels("QEL-CC", NUMU, C12)
    assert channel.spectrum is None and channel.spectrum_bins is not None
    pars, energy = dict(channel.parameters), 1.0
    sigma = float(channel.sigma(pars, np.asarray([energy]))[0])
    whole = np.asarray(channel.spectrum_bins(pars, energy, np.asarray([0.0, energy]), np.asarray([-1.0, 1.0])))
    assert whole.shape == (1, 1) and float(whole[0, 0]) == pytest.approx(sigma, rel=1e-9)
    bins = np.asarray(channel.spectrum_bins(pars, energy, np.linspace(0.0, energy, 4), np.linspace(-1.0, 1.0, 4)))
    assert bins.shape == (3, 3) and np.all(bins >= 0) and bins[2, 2] == bins.max()
    assert float(bins.sum()) == pytest.approx(sigma, rel=1e-5)


def test_qel_cc_line_on_a_free_neutron_reaches_above_the_beam_energy(channels):
    """The neutron is heavier than the proton: the muon takes up to M_n - M_p more
    than the neutrino brought. Bins that stop at E' = E miss the most forward 0.5%."""
    channel = channels("QEL-CC", NUMU, NEUTRON)
    assert channel.spectrum is None and any("M_n - M_p" in note for note in channel.notes)
    pars, energy = dict(channel.parameters), 1.0
    sigma = float(channel.sigma(pars, np.asarray([energy]))[0])
    cosines = np.linspace(-1.0, 1.0, 5)
    below = np.asarray(channel.spectrum_bins(pars, energy, np.linspace(0.0, energy, 5), cosines))
    above = np.asarray(channel.spectrum_bins(pars, energy, np.asarray([energy, energy + 0.002]), cosines))
    assert float(below.sum()) == pytest.approx(0.99516 * sigma, rel=1e-4)
    assert float(below.sum() + above.sum()) == pytest.approx(sigma, rel=1e-6)
    assert np.all(above[0, :3] == 0) and above[0, 3] > 0


@pytest.mark.parametrize("probe, target, energy", [(NUMU, C12, 1.0), (NUMUBAR, PROTON, 3.0)])
def test_qel_nc_bins_tile_the_total(probe, target, energy, channels):
    """The outgoing neutrino of a nucleon at rest lies on the elastic line."""
    channel = channels("QEL-NC", probe, target)
    assert channel.spectrum is None and channel.spectrum_bins is not None
    pars = dict(channel.parameters)
    sigma = float(channel.sigma(pars, np.asarray([energy]))[0])
    bins = np.asarray(channel.spectrum_bins(pars, energy, np.linspace(0.0, energy, 7), np.linspace(-1.0, 1.0, 5)))
    assert bins.shape == (6, 4) and np.all(bins >= 0)
    assert float(bins.sum()) == pytest.approx(sigma, rel=1e-8)
    # The line E'(cos) crosses each cos bin once: the lit E' bins of a column are neighbours.
    for column in (bins > 0).T:
        lit = np.flatnonzero(column)
        assert len(lit) >= 1 and np.all(np.diff(lit) == 1)


def _plane(channel, energy, lepton_mass, panels, q2_panels, q2_floor=1e-6):
    """Integral of channel.spectrum over the lepton plane, as dE' dQ2 / (2 E p') in log Q2."""
    x, w = np.polynomial.legendre.leggauss(4)
    x, w = (x + 1) / 2, w / 2
    edges = np.linspace(lepton_mass + 1e-9, energy - 1e-9, panels + 1)
    ep = (edges[:-1, None] + np.diff(edges)[:, None] * x).ravel()
    wep = (np.diff(edges)[:, None] * w).ravel()
    p = np.sqrt(ep**2 - lepton_mass**2)
    low, high = np.maximum(q2_floor, 2 * energy * (ep - p) - lepton_mass**2), 2 * energy * (ep + p) - lepton_mass**2
    t_edges = np.log(low)[:, None] + (np.log(high) - np.log(low))[:, None] * np.linspace(0, 1, q2_panels + 1)
    q2 = np.exp((t_edges[:, :-1, None] + np.diff(t_edges, axis=1)[:, :, None] * x).reshape(len(ep), -1))
    wq = (np.diff(t_edges, axis=1)[:, :, None] * w).reshape(len(ep), -1)
    cosine = np.clip((2 * energy * ep[:, None] - lepton_mass**2 - q2) / (2 * energy * p[:, None]), -1.0, 1.0)
    density = np.asarray(channel.spectrum(dict(channel.parameters), energy, np.broadcast_to(ep[:, None], cosine.shape), cosine))
    return float(np.sum(wep[:, None] * wq * q2 / (2 * energy * p[:, None]) * density))


def test_plane_integral_of_the_mec_cc_spectrum_is_the_total(channels):
    channel = channels("MEC-CC", NUMU, C12)
    sigma = float(channel.sigma(dict(channel.parameters), np.asarray([1.0]))[0])
    assert _plane(channel, 1.0, MUON, 60, 12) == pytest.approx(sigma, rel=1e-3)


def test_plane_integral_of_the_mec_nc_spectrum_is_the_total(channels):
    """The empirical model on the cluster of two nucleons drawn at the nuclear centre: every cluster
    state normalises its own shape, so the plane holds the whole rate (30 x 8 panels: 8e-5,
    validation/g18_10a/spectra_summary.json). The model has no strength below Q2 = 0.01 GeV^2."""
    channel = channels("MEC-NC", NUMU, C12)
    assert channel.algorithm.startswith("genie::EmpiricalMECPXSec2015") and channel.spectrum_bins is None
    sigma = float(channel.sigma(dict(channel.parameters), np.asarray([1.0]))[0])
    assert _plane(channel, 1.0, 0.0, 6, 3, q2_floor=0.01) == pytest.approx(sigma, rel=2e-3)


def test_plane_integral_of_the_coherent_spectrum(channels):
    """NC: the total. CC: GENIE's lepton-mass correction switches the density on at
    Q2 = m^2 y / (1 - y), a little below the smallest Q2 a muon reaches,
    2 E (E' - p') - m^2. COHXSec integrates from the first; no lepton (E', cos) lies in
    the sliver between them, 0.4% of the total at 1 GeV on carbon
    (validation/g18_10a/spectra_summary.json)."""
    neutral = channels("COH-NC-PION", NUMUBAR, AR40)
    sigma = float(neutral.sigma(dict(neutral.parameters), np.asarray([3.0]))[0])
    assert _plane(neutral, 3.0, 0.0, 40, 12) == pytest.approx(sigma, rel=1e-3)
    charged = channels("COH-CC-PION", NUMU, C12)
    sigma = float(charged.sigma(dict(charged.parameters), np.asarray([1.0]))[0])
    assert _plane(charged, 1.0, MUON, 60, 12) == pytest.approx(0.99606 * sigma, rel=1e-3)


def test_fold_rule_is_converged(channels):
    """Coarse (2, 6, 6) against fine (4, 10, 8) nodes; RES is at 2e-6 (spectra_summary.json)."""
    energy, cosine = K3
    eprime = [0.7137, 1.1137, 1.5137, 2.1137]
    coarse = _spectrum_nb(channels("DIS-NC", NUMU, O16), energy, eprime, cosine)
    fine = _spectrum_nb(channels("DIS-NC", NUMU, O16, 1e-4), energy, eprime, cosine)
    assert np.all(fine > 0)
    assert np.allclose(coarse, fine, rtol=5e-4, atol=0.0), coarse / fine - 1


# ---------------------------------------------------------------- check 3: derivatives

@pytest.mark.parametrize("generator, probe, target, kinematic, eprime, keys, tolerance", [
    # a Breit-Wigner cap that meets another one at 1.93 GeV for MaxNWidthForN2Res = 2 (Wcut: the pole test below)
    ("RES-CC", NUMU, C12, K3, CUT, ("MaxNWidthForN2Res",), 1e-4),
    ("RES-NC", NUMUBAR, AR40, K3, CUT, ("RES-Ma",), 1e-4),
    # through the surface where the charm-producing quarks enter the CC structure functions
    ("DIS-CC", NUMU, C12, K6, CHARM, ("BY-A",), 1e-4),
    # the low-W factor is a spline between knots that move with Wcut: its own kinks limit this one
    ("DIS-NC", NUMUBAR, FE56, K3, CUT, ("Wcut",), 1e-3),
    ("DIS-NC", NUMU, PROTON, K3, CUT, ("DIS-HMultWgt-vp-NC-m2",), 1e-4),
    ("MEC-CC", NUMU, C12, K1, (0.35, 0.50, 0.65), ("MEC-CC-XSecScale",), 1e-4),
    # the shape of the empirical model, and the rate it takes from the quasi-elastic total
    ("MEC-NC", NUMUBAR, AR40, (1.0, 0.9), (0.55, 0.65, 0.75), ("EmpiricalMEC-Mq2d", "QEL-Ma"), 1e-4),
    ("COH-CC-PION", NUMU, C12, (1.0, 0.9), (0.60, 0.75, 0.85), ("COH-Ma", "CabibboAngle"), 1e-4),
])
def test_spectrum_derivative_matches_finite_differences(generator, probe, target, kinematic, eprime, keys, tolerance, channels):
    channel = channels(generator, probe, target)
    base = dict(channel.parameters)

    def evaluate(values):
        return _density(channel, values, kinematic[0], eprime, kinematic[1], chunk=len(eprime))

    for key in keys:
        assert key in channel.differentiable
        tangent = _tangent(evaluate, base, key)
        finite = _central(evaluate, base, key, 1e-4 * abs(base[key]))
        scale = max(np.abs(tangent).max(), np.abs(finite).max())
        assert scale > 0, key
        assert np.allclose(tangent, finite, atol=tolerance * scale), (key, tangent, finite)


@pytest.mark.parametrize("generator, probe, target, energy, e_edges, c_edges, key", [
    ("QEL-CC", NUMU, C12, 1.0, (0.6, 0.8), (0.5, 0.9), "QEL-Ma"),
    ("QEL-NC", NUMU, C12, 1.0, (0.7, 0.95), (0.2, 0.9), "QEL-Ma"),
])
def test_bin_derivative_matches_finite_differences(generator, probe, target, energy, e_edges, c_edges, key, channels):
    channel = channels(generator, probe, target)
    base = dict(channel.parameters)
    assert key in channel.differentiable

    def evaluate(values):
        return channel.spectrum_bins(values, energy, np.asarray(e_edges), np.asarray(c_edges))

    assert float(np.asarray(evaluate(base))[0, 0]) > 0
    tangent = _tangent(evaluate, base, key)
    finite = _central(evaluate, base, key, 1e-4 * abs(base[key]))
    assert np.allclose(tangent, finite, rtol=1e-5), (tangent, finite)


def test_wcut_derivative_with_wcut_on_a_resonance_pole(channels):
    """This tune has Wcut = 1.928 GeV, but others put it on the 1.7 GeV poles, where the
    quadrature has an edge of its own. A fixed edge on top of the moving cut loses part
    of d/dWcut exactly there: two steps against autodiff."""
    channel = channels("RES-CC", NUMU, C12)
    assert 1.9 < channel.parameters["Wcut"] < 1.96
    base = {**dict(channel.parameters), "Wcut": 1.7}
    eprime = (1.5137, 1.7137)

    def evaluate(values):
        return _density(channel, values, K3[0], eprime, K3[1], chunk=2)

    tangent = _tangent(evaluate, base, "Wcut")
    assert np.all(np.abs(tangent) > 0)
    for step in (2e-5, 1e-4):
        finite = _central(evaluate, base, "Wcut", step)
        assert np.allclose(tangent, finite, rtol=2e-4), (step, tangent, finite)


def test_quadrature_edges_on_a_moving_edge_move_with_it():
    """models.inelastic_fold.tie_to_moving: the Delta's cap is on the 1.7 GeV poles for
    MaxNWidthForGNRes = 4 (with rounding), and an edge elsewhere stays where it is."""
    helpers = jnp.asarray([1.52, 1.7, 1.7000000000000002, 1.93])

    def tied(moving):
        return inelastic_fold.tie_to_moving(helpers, moving)

    moving = jnp.asarray([1.928, 1.7, 2.07])
    assert np.array_equal(np.asarray(tied(moving)), [1.52, 1.7, 1.7, 1.93])
    jacobian = np.asarray(jax.jacfwd(tied)(moving))
    assert np.array_equal(jacobian, [[0, 0, 0], [0, 1, 0], [0, 1, 0], [0, 0, 0]])


# ---------------------------------------------------------------- the interface

def test_spectrum_is_zero_outside_the_lepton_plane(channels):
    for generator in ("MEC-CC", "RES-CC", "COH-CC-PION"):         # RES-CC stands for the folded channels
        channel = channels(generator, NUMU, C12)
        values = np.asarray(channel.spectrum(dict(channel.parameters), 3.0, np.asarray([3.2, 3.0, 0.09, 1.3]),
                                             np.asarray([0.95, 0.95, 0.95, 1.5])))
        assert np.all(values == 0.0), generator
        shaped = np.asarray(channel.spectrum(dict(channel.parameters), 3.0, np.full((2, 2), 1.3137), np.full((2, 2), 0.95)))
        assert shaped.shape == (2, 2) and np.all(np.isfinite(shaped)) and np.all(shaped == shaped[0, 0])
        # MEC-CC ends at q3 = 1.2 GeV and the coherent density is forward: this point is outside both.
        assert shaped[0, 0] > 0 or generator in ("MEC-CC", "COH-CC-PION")

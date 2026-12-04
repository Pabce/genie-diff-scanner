"""G18_02a_00_000: outgoing-lepton spectra of the neutrino generators (docs/SPECTRA.md).

The Bodek-Ritchie Fermi gas row. RES (Berger-Sehgal) and DIS are the weak
free-nucleon densities folded over the nuclear state of GENIE's event chain,
here one momentum histogram per species with its tail and FermiMover's default
binding (tunes.channels.fold_bodek_ritchie); the scanner folds the same state
(validation/g18_02a/scanner_spectra.json, 65536 fold states; DIS-CC in the
scanner's convention, tunes.channels.dis.build_scanner_fold). QEL-CC
(Llewellyn-Smith) and QEL-NC (Ahrens) give bin integrals only. MEC-CC and
MEC-NC are the empirical model folded over the two-nucleon cluster
(tunes.channels.mec_empirical_fold): the fold is checked with electrons, for
which the scanner folds the same algorithm, and against a GENIE event sample
(validation/g18_02a/mec_cc_events.json). The coherent channels are those of
G18_10a_02_11a (asserted).

Run through the memory guard:
    scripts/memguard.py --limit-gb 6 --timeout 900 -- .venv/bin/python -m pytest tests/test_spectra_g18_02a.py -q -p no:warnings
"""
import dataclasses
import gc
import json
import pathlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from genie_diff_scanner.core.contracts import Target  # noqa: E402
from genie_diff_scanner.models import inelastic_fold, mec_empirical  # noqa: E402
from genie_diff_scanner.models.tensor_em import GEV2_TO_NB  # noqa: E402
from genie_diff_scanner.tunes import Unsupported, build_channel as _build_channel, build_tune, resolve_tune  # noqa: E402
from genie_diff_scanner.tunes.channels import dis, fold_local_fgm, mec_empirical_fold  # noqa: E402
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
REFERENCE = ROOT / "validation/g18_02a/scanner_spectra.json"
EVENTS = ROOT / "validation/g18_02a/mec_cc_events.json"
TUNE = "G18_02a_00_000"
NUMU, NUMUBAR, ELECTRON = 14, -14, 11
C12, AR40, FE56 = 1000060120, 1000180400, 1000260560
PROTON, NEUTRON = 1000010010, 1000000010
MUON, ELECTRON_MASS = 0.1056583745, 0.0005109989461
LIST = {"RES-CC": "CCRES", "RES-NC": "NCRES", "DIS-CC": "CCDIS", "DIS-NC": "NCDIS"}
SHAPE = ("EmpiricalMEC-Mq2d", "EmpiricalMEC-Mass", "EmpiricalMEC-Width")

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


@pytest.fixture(scope="module")
def channels(tune):
    def get(generator, probe, target, scanner_fold=False):
        key = (generator, probe, target, scanner_fold)
        if key not in _BUILT:
            build = dis.build_scanner_fold if scanner_fold else build_channel
            _BUILT[key] = build(tune, generator, probe, target)
        return _BUILT[key]
    yield get
    _BUILT.clear()
    jax.clear_caches()
    gc.collect()


def _density(channel, values, energy, eprime, cosine, chunk=4):
    """channel.spectrum in calls of ``chunk`` points (the last one padded): one compiled program."""
    eprime = np.asarray(eprime, float)
    padded = np.concatenate([eprime, np.full(-len(eprime) % chunk, eprime[-1])])
    parts = [channel.spectrum(values, energy, padded[i:i + chunk], np.full(chunk, cosine)) for i in range(0, len(padded), chunk)]
    return jnp.concatenate(parts)[:len(eprime)]


def _tangent(evaluate, base, key):
    return np.asarray(jax.jvp(lambda x: evaluate({**base, key: x}), (float(base[key]),), (1.0,))[1])


def _central(evaluate, base, key, step):
    return (np.asarray(evaluate({**base, key: base[key] + step})) - np.asarray(evaluate({**base, key: base[key] - step}))) / (2 * step)


def _plane(channel, energy, lepton_mass, panels, q2_panels, q2_floor):
    """Integral of channel.spectrum over the lepton plane, as dE' dQ2 / (2 E p') in log Q2 from ``q2_floor``."""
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


# ---------------------------------------------------------------- the nuclear state

def test_nuclear_state_is_the_bodek_ritchie_histogram(tune):
    """One histogram per species, no radius: a Fermi sphere and the tail up to RFG-MomentumCutOff."""
    assert tune.nuclear_model(C12)[0] == "genie::FGMBodekRitchie"
    species, notes = fold_local_fgm.species(tune, "RES-CC", C12)
    assert set(species) == {False, True} and "Bodek-Ritchie" in notes[0]
    for neutron, one in species.items():
        assert isinstance(one, inelastic_fold.Species) and float(one.count) == 6.0
        weights = np.asarray(one.weights)                      # 1 MeV bins from 1 MeV
        assert float(weights.sum()) == pytest.approx(1.0, abs=1e-6)
        assert 0.01 < float(weights[230:499].sum()) < 0.2      # the tail above the Fermi momentum (0.221 GeV in carbon)
        assert weights[200] > 5 * weights[300] > 0 and not weights[502:].any()
        assert float(one.top) == pytest.approx(0.502)


# ---------------------------------------------------------------- QEL: bins

@pytest.mark.parametrize("probe, target, energy", [(NUMU, C12, 1.0), (NUMUBAR, AR40, 3.0), (NUMU, C12, 12.0)])
def test_qel_cc_bins_tile_the_total(probe, target, energy, channels):
    """Llewellyn-Smith averaged over Bodek-Ritchie nucleons; at 12 GeV, above
    IntegralNuclearInfluenceCutoffEnergy, GENIE keeps one bound nucleon at rest and the bins hold a line."""
    channel = channels("QEL-CC", probe, target)
    assert channel.algorithm.startswith("genie::LwlynSmithQELCCPXSec") and channel.spectrum is None
    pars = dict(channel.parameters)
    sigma = float(channel.sigma(pars, np.asarray([energy]))[0])
    top = energy + 0.01
    whole = np.asarray(channel.spectrum_bins(pars, energy, np.asarray([0.0, top]), np.asarray([-1.0, 1.0])))
    assert float(whole[0, 0]) == pytest.approx(sigma, rel=1e-5)
    bins = np.asarray(channel.spectrum_bins(pars, energy, np.linspace(0.0, top, 4), np.asarray([-1.0, 0.6, 0.9, 1.0])))
    assert bins.shape == (3, 3) and np.all(bins >= 0) and bins[2].sum() > bins[0].sum()
    assert float(bins.sum()) == pytest.approx(sigma, rel=1e-5)


def test_qel_cc_bin_derivative_matches_finite_differences(channels):
    channel = channels("QEL-CC", NUMU, C12)
    base = dict(channel.parameters)

    def evaluate(values):
        return channel.spectrum_bins(values, 1.0, np.asarray([0.6, 0.8]), np.asarray([0.5, 0.9]))

    for key in ("QEL-Ma", "RFG-NucRemovalE@Pdg=1000060120"):
        assert key in channel.differentiable
        tangent = _tangent(evaluate, base, key)
        finite = _central(evaluate, base, key, 1e-4 * abs(base[key]))
        assert tangent[0, 0] != 0 and np.allclose(tangent, finite, rtol=1e-6), (key, tangent, finite)


@pytest.mark.parametrize("probe, target, energy", [(NUMU, C12, 1.0), (NUMUBAR, AR40, 3.0)])
def test_qel_nc_bins_tile_the_total(probe, target, energy, channels):
    """Ahrens with the tabulated Fermi-gas suppression, for a nucleon at rest: the elastic line."""
    channel = channels("QEL-NC", probe, target)
    assert channel.spectrum is None and channel.spectrum_bins is not None
    pars = dict(channel.parameters)
    sigma = float(channel.sigma(pars, np.asarray([energy]))[0])
    bins = np.asarray(channel.spectrum_bins(pars, energy, np.linspace(0.0, energy, 7), np.linspace(-1.0, 1.0, 5)))
    assert bins.shape == (6, 4) and np.all(bins >= 0)
    assert float(bins.sum()) == pytest.approx(sigma, rel=1e-8)
    for column in (bins > 0).T:                      # the line crosses each cos bin once
        lit = np.flatnonzero(column)
        assert len(lit) >= 1 and np.all(np.diff(lit) == 1)


# ---------------------------------------------------------------- RES and DIS: the scanner

@pytest.mark.parametrize("generator, probe, target, name", [("RES-CC", NUMU, C12, "E3_c095"), ("RES-NC", NUMU, C12, "E1_c050"),
                                                            ("DIS-CC", NUMU, AR40, "E3_c095"), ("DIS-NC", NUMUBAR, AR40, "E3_c095"),
                                                            ("RES-CC", NUMUBAR, FE56, "E3_c095"), ("RES-CC", NUMU, PROTON, "E3_c095"),
                                                            ("DIS-NC", NUMUBAR, NEUTRON, "E3_c095")])
def test_folded_spectrum_matches_the_scanner(generator, probe, target, name, channels, reference):
    """The library's own spectrum: for this nuclear model GENIE's event chain and the scanner fold the same state.
    On a free nucleon it is the density with its Jacobian, no fold."""
    channel = channels(generator, probe, target, scanner_fold=generator == "DIS-CC")
    kinematic = reference[f"{LIST[generator]}|{probe}|{target}"]["kinematics"][name]
    chosen = slice(1, None, 3)
    port = np.asarray(_density(channel, dict(channel.parameters), kinematic["E"], kinematic["eprime"][chosen], kinematic["cos"])) * GEV2_TO_NB
    scan = np.asarray(kinematic[generator])[chosen]
    peak = np.abs(kinematic[generator]).max()
    rtol, atol = (1e-6, 1e-8 * peak) if target in (PROTON, NEUTRON) else (5e-3, 2e-3 * peak)
    assert peak > 0 and np.count_nonzero(scan) >= 2
    assert np.allclose(port, scan, rtol=rtol, atol=atol), (generator, probe, target, port / np.maximum(scan, 1e-30) - 1)


def test_folded_spectrum_follows_moved_parameters(channels, reference):
    """Every movable XML key of RES-NC and DIS-CC within 5% (a GXMLPATH overlay for the scanner)."""
    channel = channels("RES-NC", NUMU, C12)
    moved = reference["moved_parameters"]
    values = {**channel.parameters, **{k: v for k, v in moved.items() if k in channel.parameters}}
    assert sum(values[k] != channel.parameters[k] for k in values) >= 10
    kinematic = reference[f"moved|NCRES|{NUMU}|{C12}"]["kinematics"]["E1_c050"]
    nominal = np.asarray(reference[f"NCRES|{NUMU}|{C12}"]["kinematics"]["E1_c050"]["RES-NC"])
    chosen = slice(1, None, 3)
    port = np.asarray(_density(channel, values, kinematic["E"], kinematic["eprime"][chosen], kinematic["cos"])) * GEV2_TO_NB
    scan = np.asarray(kinematic["RES-NC"])[chosen]
    peak = np.abs(kinematic["RES-NC"]).max()
    visible = nominal[chosen] > 0.05 * peak
    assert np.abs(scan[visible] / nominal[chosen][visible] - 1).max() > 0.05      # the move is visible
    assert np.allclose(port, scan, rtol=5e-3, atol=2e-3 * peak), port / np.maximum(scan, 1e-30) - 1


def test_fold_derivative_matches_finite_differences(channels):
    channel = channels("RES-NC", NUMU, C12)
    base, eprime = dict(channel.parameters), (1.3137, 1.5137, 1.7137, 1.9137)       # W of a nucleon at rest passes Wcut = 1.7 GeV here

    def evaluate(values):
        return _density(channel, values, 3.0, eprime, 0.95)

    for key, tolerance in (("RES-Ma", 1e-6), ("Wcut", 2e-4)):
        tangent = _tangent(evaluate, base, key)
        finite = _central(evaluate, base, key, 1e-4 * abs(base[key]))
        assert np.any(np.abs(tangent) > 0) and np.allclose(tangent, finite, rtol=tolerance, atol=tolerance * np.abs(finite).max()), (key, tangent, finite)


# ---------------------------------------------------------------- empirical MEC

def _electron_fold(tune, reference, key, cluster, shape):
    """(port, scanner) in nb for one cluster of MEC-EM: the conditional fold times GENIE's rate of the cluster."""
    entry = reference[key]
    density = mec_empirical_fold.conditional(tune, C12, cluster, "EM", ELECTRON_MASS)
    floor = jnp.asarray(max(0.01, float(tune.common("Kinematics")["EM-Q2-min"])))
    out = []
    for kinematic in entry["kinematics"].values():
        eprime = np.asarray(kinematic["eprime"])
        rate = entry["cluster_total_gev2"][f"{cluster}|{kinematic['E']}"]
        port = np.asarray(density(shape, floor, jnp.asarray(kinematic["E"]), jnp.asarray(eprime), jnp.full(eprime.shape, kinematic["cos"])))
        out.append((port * rate * GEV2_TO_NB, np.asarray(kinematic[cluster])))
    return out


@pytest.mark.parametrize("cluster", ["nn", "pn", "pp"])
def test_cluster_fold_matches_the_scanner_with_electrons(cluster, tune, reference):
    """MEC-EM is the same algorithm and configuration as MEC-CC and MEC-NC, and the scanner folds it (it
    refuses neutrinos). The comparison covers the cluster momentum distribution, the cluster on its mass
    shell, the W and Q2 limits and the normalisation of the shape state by state."""
    assert tune.model("MEC-EM") == tune.model("MEC-CC") == tune.model("MEC-NC")
    settings = tune.algorithm(*tune.model("MEC-EM"))
    shape = {key: jnp.asarray(float(settings[key])) for key in SHAPE}
    for port, scan in _electron_fold(tune, reference, f"EMMEC|{ELECTRON}|{C12}", cluster, shape):
        peak = scan.max()
        body = scan > 0.05 * peak
        assert body.sum() >= 3 and np.allclose(port[body], scan[body], rtol=3e-3), port[body] / scan[body] - 1
        assert np.abs(port - scan).max() < 1e-3 * peak


def test_cluster_fold_follows_the_shape_parameters(tune, reference):
    """The three shape keys moved within 5%: the electron spectrum changes several-fold in places."""
    key = f"moved|EMMEC|{ELECTRON}|{C12}"
    moved = reference[key]["moved_parameters"]
    shape = {name: jnp.asarray(float(moved[name])) for name in SHAPE}
    nominal = reference[f"EMMEC|{ELECTRON}|{C12}"]["kinematics"]
    for (port, scan), kinematic in zip(_electron_fold(tune, reference, key, "pn", shape), nominal.values()):
        peak = scan.max()
        body = scan > 0.05 * peak
        assert np.abs(scan[body] / np.asarray(kinematic["pn"])[body] - 1).max() > 0.3
        assert np.allclose(port[body], scan[body], rtol=3e-3) and np.abs(port - scan).max() < 1e-3 * peak


@pytest.mark.parametrize("generator, lepton_mass, panels", [("MEC-CC", MUON, (8, 3)), ("MEC-NC", 0.0, (8, 3))])
def test_plane_integral_of_the_mec_spectrum_is_the_total(generator, lepton_mass, panels, channels):
    """Every cluster state normalises its own shape, so the lepton plane holds the whole rate (30 x 8 panels:
    1e-5 and 8e-5, validation/g18_02a/spectra_summary.json)."""
    channel = channels(generator, NUMU, C12)
    assert channel.algorithm.startswith("genie::EmpiricalMECPXSec2015")
    sigma = float(channel.sigma(dict(channel.parameters), np.asarray([1.0]))[0])
    assert _plane(channel, 1.0, lepton_mass, *panels, q2_floor=0.01) == pytest.approx(sigma, rel=2e-3)


def test_genie_events_follow_the_fold_with_the_sampler_bound():
    """200000 GENIE MEC-CC events (numu on carbon, 1 GeV) in a coarse (E', cos) histogram. MECGenerator's weak
    sampler bounds its rejection by the largest shape value on a 30 x 20 grid of the W, Q2 box, which clips the
    peak, and gives up on a state after 1000 tries. With both, the fold describes the events within their
    statistical error; the library's spectrum is the unclipped shape, which the events miss by up to 18% in a bin
    (chi2 3154 for 41 bins, validation/g18_02a/spectra_summary.json)."""
    if not EVENTS.is_file():
        pytest.skip("event histogram not available")
    sample = json.loads(EVENTS.read_text())
    counts = np.asarray(sample["counts"], float)
    e_edges, c_edges = np.asarray(sample["eprime_edges"]), np.asarray(sample["cosine_edges"])
    tune = resolve_tune(TUNE)
    channel = build_channel(tune, "MEC-CC", NUMU, C12)
    pars = dict(channel.parameters)
    shape = {key: jnp.asarray(float(pars[key])) for key in sorted(mec_empirical.SHAPE_KEYS)}
    rates = {key: jnp.asarray(float(pars[key])) for key in sorted(mec_empirical.rate_keys("CC"))}
    share = {c: float(mec_empirical.rate_factor(rates, target=Target(C12, 12, 6), probe=NUMU, current="CC", cluster=c).value)
             for c in ("nn", "pn")}
    x, w = np.polynomial.legendre.leggauss(3)
    x, w = (x + 1) / 2, w / 2
    grid_e, grid_c = np.broadcast_arrays((e_edges[:-1, None] + np.diff(e_edges)[:, None] * x)[:, None, :, None],
                                         (c_edges[:-1, None] + np.diff(c_edges)[:, None] * x)[None, :, None, :])
    weight = (np.diff(e_edges)[:, None] * w)[:, None, :, None] * (np.diff(c_edges)[:, None] * w)[None, :, None, :]
    total = np.zeros(grid_e.shape)
    for cluster, part in share.items():
        density = mec_empirical_fold.conditional(tune, C12, cluster, "CC", MUON, sampler_cap=True)
        total = total + part / sum(share.values()) * np.asarray(density(
            shape, jnp.asarray(0.01), jnp.asarray(1.0), jnp.asarray(grid_e.ravel()), jnp.asarray(grid_c.ravel()))).reshape(grid_e.shape)
    bins = (total * weight).sum(axis=(2, 3))
    fraction = bins / bins.sum()
    expected = fraction * counts.sum()
    used = expected > 100
    pull = (counts - expected) / np.sqrt(expected * (1 - fraction))
    assert used.sum() >= 38
    assert float((pull[used] ** 2).sum()) < 2.0 * used.sum() and np.abs(pull[used]).max() < 4.5, pull.round(1)


@pytest.mark.parametrize("generator, probe, target", [("MEC-CC", NUMU, C12), ("MEC-NC", NUMUBAR, AR40)])
def test_mec_derivative_matches_finite_differences(generator, probe, target, channels):
    channel = channels(generator, probe, target)
    base, eprime = dict(channel.parameters), np.asarray([0.55, 0.65, 0.75])

    def evaluate(values):
        return channel.spectrum(values, 1.0, eprime, np.full(3, 0.9))

    for key, tolerance in (("EmpiricalMEC-Mq2d", 1e-6), ("EmpiricalMEC-Mass", 1e-4), ("QEL-Ma", 1e-6)):
        assert key in channel.differentiable
        tangent = _tangent(evaluate, base, key)
        finite = _central(evaluate, base, key, 1e-4 * abs(base[key]))
        assert np.all(tangent != 0) and np.allclose(tangent, finite, rtol=tolerance), (generator, key, tangent, finite)


# ---------------------------------------------------------------- reuse and interface

@pytest.mark.parametrize("generator", ["RES-CC", "RES-NC", "DIS-CC", "DIS-NC"])
def test_folded_functions_are_those_of_g18_10i_on_another_nuclear_state(generator, tune):
    """The free-nucleon densities and every parameter value are shared with G18_10i_00_000; only the
    nuclear state differs (Bodek-Ritchie here, the local Fermi gas there), so the fold is validated here."""
    other = resolve_tune("G18_10i_00_000")
    mine, theirs = build_channel(tune, generator, NUMU, C12), build_channel(other, generator, NUMU, C12)
    assert mine.algorithm == theirs.algorithm and dict(mine.parameters) == dict(theirs.parameters)
    assert tune.nuclear_model(C12)[0] == "genie::FGMBodekRitchie" and other.nuclear_model(C12)[0] == "genie::LocalFGM"


@pytest.mark.parametrize("generator", ["COH-CC-PION", "COH-NC-PION"])
def test_coherent_spectra_are_those_of_g18_10a(generator, tune):
    """The same algorithm with the same value of every parameter on a nucleus at rest:
    the spectrum checked in tests/test_spectra_g18_10a.py."""
    other = resolve_tune("G18_10a_02_11a")
    for probe, target in ((NUMU, C12), (NUMUBAR, AR40)):
        mine, theirs = build_channel(tune, generator, probe, target), build_channel(other, generator, probe, target)
        assert mine.algorithm == theirs.algorithm and dict(mine.parameters) == dict(theirs.parameters), generator
        assert mine.spectrum is not None and theirs.spectrum is not None


# ---------------------------------------------------------------- the small channels and the whole tune

_FREE_PROTON, _NUEBAR = 1000010010, -12
_SMALL = [("NUE-EL", NUMU, C12), ("IMD", NUMU, C12), ("IMD-ANH", _NUEBAR, C12), ("QEL-CC-CHARM", NUMU, C12),
          ("DFR-CC", NUMU, _FREE_PROTON), ("DFR-NC", NUMUBAR, _FREE_PROTON), ("DIS-CC-CHARM", NUMU, C12)]


@pytest.mark.parametrize("generator, probe, target", _SMALL)
def test_small_channel_is_the_one_of_g18_10a(generator, probe, target, tune):
    """The same algorithm with the same value of every parameter:
    the spectrum checked in tests/test_spectra_g18_10a_small.py."""
    other = resolve_tune("G18_10a_02_11a")
    mine, theirs = build_channel(tune, generator, probe, target), build_channel(other, generator, probe, target)
    assert mine.algorithm == theirs.algorithm and dict(mine.parameters) == dict(theirs.parameters), generator
    assert (mine.spectrum is None) == (theirs.spectrum is None) and (mine.spectrum_bins is None) == (theirs.spectrum_bins is None)
    assert mine.spectrum is not None or mine.spectrum_bins is not None



def test_hyperon_line_bins_tile_the_total(tune):
    """QEL-CC-LAMBDA (Pais) on a nucleon at rest, as its total: bins on the lines of the three hyperons.
    QEL-Ma is the untuned 0.99 here."""
    channel = build_channel(tune, "QEL-CC-LAMBDA", NUMUBAR, C12)
    assert channel.spectrum is None and build_channel(tune, "QEL-CC-LAMBDA", NUMU, C12) is None
    assert channel.parameters["QEL-Ma"] == 0.99
    pars, energy = dict(channel.parameters), 0.6
    sigma = float(channel.sigma(pars, np.asarray([energy]))[0])
    bins = np.asarray(channel.spectrum_bins(pars, energy, np.linspace(0.0, energy + 0.01, 7), np.asarray([-1.0, 0.0, 0.6, 0.9, 1.0])))
    assert bins.shape == (6, 4) and np.all(bins >= 0) and sigma > 0
    assert float(bins.sum()) == pytest.approx(sigma, rel=2e-4)


def test_charm_dis_fold_matches_the_scanner(tune, reference):
    """DIS-CC-CHARM folded over this row's nuclear state (Bodek-Ritchie, the scanner's state too). The charm-hadron threshold is an event
    limit, in GENIE's chain and in the scanner's fold."""
    channel = build_channel(tune, "DIS-CC-CHARM", NUMUBAR, AR40)
    kinematic = reference["CharmCCDIS|-14|1000180400"]["kinematics"]["E10_c097"]
    chosen = slice(1, None, 3)
    eprime = np.asarray(kinematic["eprime"])[chosen]
    port = np.asarray(channel.spectrum(dict(channel.parameters), kinematic["E"], eprime, np.full(eprime.shape, kinematic["cos"]))) * GEV2_TO_NB
    scan = np.asarray(kinematic["DIS-CC-CHARM"])[chosen]
    peak = np.abs(kinematic["DIS-CC-CHARM"]).max()
    assert peak > 0 and np.count_nonzero(scan) >= 2
    assert np.allclose(port, scan, rtol=1e-2, atol=3e-3 * peak), port / np.maximum(scan, 1e-30) - 1


@pytest.mark.parametrize("probe, target", [(NUMUBAR, _FREE_PROTON)])
def test_whole_tune_bins_are_the_sum_of_the_channels(probe, target, tune):
    """Every generator of the tune's list, no ``generators=``: bins for each channel GENIE produces here, by its
    own ``spectrum_bins`` or by quadrature of its point density (bookkeeping; the physics is checked per channel).
    On carbon the same test runs for G18_01a_00_000, which shares this row's QEL, DIS and MEC channels."""
    _BUILT.clear()                                   # drop the compiled channels of the tests above
    jax.clear_caches()
    gc.collect()
    model = build_tune(tune, probe, target)
    assert not model.unsupported and set(model.channels) | set(model.absent) == set(tune.generators("Default"))
    energy, e_edges, c_edges = 3.0, np.asarray([1.0, 2.0, 2.9]), np.asarray([0.8, 1.0])
    bins = model.spectrum_bins(energy=energy, eprime_edges=e_edges, cosine_edges=c_edges, order=2, convention="raw")
    assert set(bins) == set(model.channels) and len(bins) >= 11
    for name, channel in model.channels.items():
        values = np.asarray(bins[name])
        assert values.shape == (2, 1) and np.all(np.isfinite(values)) and np.all(values >= 0), name
        if channel.spectrum_bins is not None:
            assert np.array_equal(values, np.asarray((channel.spectrum_bins_raw or channel.spectrum_bins)(dict(channel.parameters), energy, e_edges, c_edges))), name
    assert np.all(sum(np.asarray(v) for v in bins.values()) > 0)
    del model
    jax.clear_caches()
    gc.collect()


def test_tune_spectrum_of_the_built_channels(tune):
    """The tune's bins for channels with and without a point density."""
    built = ("QEL-CC", "QEL-NC", "MEC-CC", "MEC-NC", "COH-CC-PION")
    model = build_tune(tune, NUMU, C12, generators=built)
    with pytest.raises(Unsupported, match="QEL-CC.*use spectrum_bins"):
        model.spectrum(energy=1.0, eprime=[0.7], cosine=[0.8], convention="raw")
    bins = model.spectrum_bins(energy=1.0, eprime_edges=[0.55, 0.75, 0.95], cosine_edges=[0.6, 0.9], order=2, convention="raw")
    assert set(bins) == set(built)
    assert all(np.asarray(v).shape == (2, 1) and np.all(np.isfinite(np.asarray(v))) and np.all(np.asarray(v) >= 0) for v in bins.values())
    assert float(bins["QEL-CC"][1, 0]) > float(bins["MEC-CC"][1, 0]) > 0 and float(bins["MEC-CC"][0, 0]) > float(bins["MEC-NC"][0, 0]) > 0
    del model
    jax.clear_caches()
    gc.collect()

"""G18_10i_00_000: outgoing-lepton spectra of the neutrino generators (docs/SPECTRA.md).

QEL-CC is Nieves with the z-expansion axial form factor: bin integrals only,
as for G18_10a. RES and DIS have the untuned parameters of G18_02a (Wcut = 1.7
GeV, on the poles of two resonances) on the local Fermi gas of G18_10a, so
neither validated tune covers their folded spectrum: they are compared with
the scanner here (validation/g18_10i/scanner_spectra.json, 65536 fold states;
DIS-CC in the scanner's convention, tunes.channels.dis.build_scanner_fold).
MEC-CC and the coherent channels are the functions of G18_10a_02_11a (asserted),
QEL-NC gives bins, MEC-NC is the empirical cluster fold with this tune's rate,
and the channels below 1% raise Unsupported.

Run through the memory guard:
    scripts/memguard.py --limit-gb 6 --timeout 900 -- .venv/bin/python -m pytest tests/test_spectra_g18_10i.py -q -p no:warnings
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

from genie_diff_scanner.models.tensor_em import GEV2_TO_NB  # noqa: E402
from genie_diff_scanner.tunes import build_channel as _build_channel, build_tune, resolve_tune  # noqa: E402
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
REFERENCE = ROOT / "validation/g18_10i/scanner_spectra.json"
TUNE = "G18_10i_00_000"
NUMU, NUMUBAR = 14, -14
C12, AR40 = 1000060120, 1000180400
LIST = {"RES-CC": "CCRES", "RES-NC": "NCRES", "DIS-CC": "CCDIS", "DIS-NC": "NCDIS"}
K3 = (3.0, 0.95)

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


# ---------------------------------------------------------------- QEL-CC: bins

def test_qel_cc_bins_tile_the_total(channels):
    channel = channels("QEL-CC", NUMU, C12)
    assert channel.algorithm == "genie::NievesQELCCPXSec/ZExp"
    assert channel.spectrum is None and channel.spectrum_bins is not None
    pars, energy = dict(channel.parameters), 1.0
    sigma = float(channel.sigma(pars, np.asarray([energy]))[0])
    whole = np.asarray(channel.spectrum_bins(pars, energy, np.asarray([0.0, energy]), np.asarray([-1.0, 1.0])))
    assert float(whole[0, 0]) == pytest.approx(sigma, rel=1e-9)
    bins = np.asarray(channel.spectrum_bins(pars, energy, np.linspace(0.0, energy, 3), np.linspace(-1.0, 1.0, 3)))
    assert bins.shape == (2, 2) and np.all(bins >= 0) and bins[1, 1] == bins.max()
    assert float(bins.sum()) == pytest.approx(sigma, rel=1e-5)


def test_qel_cc_bin_derivative_matches_finite_differences(channels):
    """The z-expansion coefficient that carries most of the axial form factor."""
    channel = channels("QEL-CC", NUMU, C12)
    base = dict(channel.parameters)
    assert "QEL-Z_A1" in channel.differentiable

    def evaluate(values):
        return channel.spectrum_bins(values, 1.0, np.asarray([0.6, 0.8]), np.asarray([0.5, 0.9]))

    tangent = _tangent(evaluate, base, "QEL-Z_A1")
    finite = _central(evaluate, base, "QEL-Z_A1", 1e-4 * abs(base["QEL-Z_A1"]))
    assert tangent[0, 0] != 0 and np.allclose(tangent, finite, rtol=1e-6), (tangent, finite)


# ---------------------------------------------------------------- RES and DIS: the scanner

@pytest.mark.parametrize("generator, probe, target, name", [("RES-CC", NUMU, C12, "E3_c095"), ("RES-NC", NUMUBAR, C12, "E1_c050"),
                                                            ("DIS-CC", NUMU, AR40, "E3_c095"), ("DIS-NC", NUMUBAR, C12, "E3_c095")])
def test_folded_spectrum_matches_the_scanner(generator, probe, target, name, channels, reference):
    """65536 scanner states: a few 1e-4 of the peak for RES, 1e-3 for DIS."""
    channel = channels(generator, probe, target, scanner_fold=generator == "DIS-CC")
    kinematic = reference[f"{LIST[generator]}|{probe}|{target}"]["kinematics"][name]
    chosen = slice(1, None, 3)
    port = np.asarray(_density(channel, dict(channel.parameters), kinematic["E"], kinematic["eprime"][chosen], kinematic["cos"])) * GEV2_TO_NB
    scan = np.asarray(kinematic[generator])[chosen]
    peak = np.abs(kinematic[generator]).max()
    assert peak > 0
    assert np.allclose(port, scan, rtol=5e-3, atol=2e-3 * peak), (generator, probe, target, port / np.maximum(scan, 1e-30) - 1)


def test_wcut_derivative_on_the_resonance_poles(channels):
    """Wcut = 1.7 GeV is the pole of D13(1700) and D33(1700), where the fold has
    quadrature edges of its own: two steps against autodiff."""
    channel = channels("RES-CC", NUMU, C12)
    assert channel.parameters["Wcut"] == 1.7
    base, eprime = dict(channel.parameters), (1.5137, 1.7137)

    def evaluate(values):
        return _density(channel, values, K3[0], eprime, K3[1], chunk=2)

    tangent = _tangent(evaluate, base, "Wcut")
    assert np.all(np.abs(tangent) > 0)
    for step in (2e-5, 1e-4):
        assert np.allclose(tangent, _central(evaluate, base, "Wcut", step), rtol=2e-4), step


# ---------------------------------------------------------------- reuse and interface

@pytest.mark.parametrize("probe, target, energy", [(NUMU, C12, 1.0), (NUMUBAR, AR40, 3.0)])
def test_qel_nc_bins_tile_the_total(probe, target, energy, channels):
    """The outgoing neutrino of a nucleon at rest lies on the elastic line: bins only."""
    channel = channels("QEL-NC", probe, target)
    assert channel.spectrum is None and channel.spectrum_bins is not None
    pars = dict(channel.parameters)
    sigma = float(channel.sigma(pars, np.asarray([energy]))[0])
    bins = np.asarray(channel.spectrum_bins(pars, energy, np.linspace(0.0, energy, 7), np.linspace(-1.0, 1.0, 5)))
    assert bins.shape == (6, 4) and np.all(bins >= 0)
    assert float(bins.sum()) == pytest.approx(sigma, rel=1e-8)


@pytest.mark.parametrize("generator", ["MEC-CC", "COH-CC-PION", "COH-NC-PION"])
def test_other_spectra_are_those_of_g18_10a(generator, tune):
    """The same algorithm with the same value of every parameter, and no dependence on the
    event's nuclear state: the same spectrum, checked in tests/test_spectra_g18_10a.py."""
    other = resolve_tune("G18_10a_02_11a")
    for probe, target in ((NUMU, C12), (NUMUBAR, AR40)):
        mine, theirs = build_channel(tune, generator, probe, target), build_channel(other, generator, probe, target)
        assert mine.algorithm == theirs.algorithm and dict(mine.parameters) == dict(theirs.parameters), generator
        assert (mine.spectrum is None) == (theirs.spectrum is None) and (mine.spectrum_bins is None) == (theirs.spectrum_bins is None)


def _neutral_plane(channel, energy, panels=8, q2_panels=3, floor=0.01):
    """Integral of a neutral-current point density over the lepton plane, as dE' dQ2 / (2 E E') in log Q2
    from the model's own Q2 floor."""
    x, w = np.polynomial.legendre.leggauss(4)
    x, w = (x + 1) / 2, w / 2
    edges = np.linspace(1e-9, energy - 1e-9, panels + 1)
    ep = (edges[:-1, None] + np.diff(edges)[:, None] * x).ravel()
    wep = (np.diff(edges)[:, None] * w).ravel()
    low, high = np.full(ep.shape, floor), np.maximum(4 * energy * ep, floor)
    t_edges = np.log(low)[:, None] + (np.log(high) - np.log(low))[:, None] * np.linspace(0, 1, q2_panels + 1)
    q2 = np.exp((t_edges[:, :-1, None] + np.diff(t_edges, axis=1)[:, :, None] * x).reshape(len(ep), -1))
    wq = (np.diff(t_edges, axis=1)[:, :, None] * w).reshape(len(ep), -1)
    cosine = np.clip(1 - q2 / (2 * energy * ep[:, None]), -1.0, 1.0)
    density = np.asarray(channel.spectrum(dict(channel.parameters), energy, np.broadcast_to(ep[:, None], cosine.shape), cosine))
    return float(np.sum(wep[:, None] * wq * q2 / (2 * energy * ep[:, None]) * density))


def test_mec_nc_spectrum_is_the_empirical_cluster_fold(tune):
    """MEC-NC: the empirical model folded over the two-nucleon cluster (tunes.channels.mec_empirical_fold;
    the fold is checked with electrons and GENIE events in tests/test_spectra_g18_02a.py). The rate is this
    tune's own, a fraction of its NC quasi-elastic total. Every cluster state normalises its own shape,
    so the lepton plane holds the whole rate (30 x 8 panels: 1e-6, validation/g18_10i/spectra_summary.json)."""
    channel = build_channel(tune, "MEC-NC", NUMU, C12)
    assert channel.algorithm.startswith("genie::EmpiricalMECPXSec2015") and channel.spectrum_bins is None
    other = resolve_tune("G18_10a_02_11a")           # the same nucleon histograms, drawn at the nuclear centre
    assert all(np.array_equal(mec_empirical_fold.nucleon_histogram(tune, C12, neutron),
                              mec_empirical_fold.nucleon_histogram(other, C12, neutron)) for neutron in (False, True))
    base = dict(channel.parameters)
    sigma = float(channel.sigma(base, np.asarray([1.0]))[0])
    assert _neutral_plane(channel, 1.0) == pytest.approx(sigma, rel=2e-3)
    eprime = np.asarray([0.55, 0.65, 0.75])

    def evaluate(values):
        return channel.spectrum(values, 1.0, eprime, np.full(3, 0.9))

    for key in ("EmpiricalMEC-Mq2d", "EmpiricalMEC-FracNCQE"):
        assert key in channel.differentiable
        tangent = _tangent(evaluate, base, key)
        finite = _central(evaluate, base, key, 1e-4 * abs(base[key]))
        assert np.all(tangent != 0) and np.allclose(tangent, finite, rtol=1e-6), (key, tangent, finite)


# ---------------------------------------------------------------- the small channels and the whole tune

_FREE_PROTON, _NUEBAR = 1000010010, -12
_SMALL = [("NUE-EL", NUMU, C12), ("IMD", NUMU, C12), ("IMD-ANH", _NUEBAR, C12), ("QEL-CC-CHARM", NUMU, C12),
          ("DFR-CC", NUMU, _FREE_PROTON), ("DFR-NC", NUMUBAR, _FREE_PROTON), ("DIS-CC-CHARM", NUMU, C12)]


@pytest.mark.parametrize("generator, probe, target", _SMALL)
def test_small_channel_is_the_one_of_g18_10a(generator, probe, target, tune):
    """The same algorithm with the same value of every parameter, and the same nuclear state for the folded DIS-CC-CHARM:
    the spectrum checked in tests/test_spectra_g18_10a_small.py."""
    other = resolve_tune("G18_10a_02_11a")
    mine, theirs = build_channel(tune, generator, probe, target), build_channel(other, generator, probe, target)
    assert mine.algorithm == theirs.algorithm and dict(mine.parameters) == dict(theirs.parameters), generator
    assert (mine.spectrum is None) == (theirs.spectrum is None) and (mine.spectrum_bins is None) == (theirs.spectrum_bins is None)
    assert mine.spectrum is not None or mine.spectrum_bins is not None
    if generator == "DIS-CC-CHARM":                    # a fold: the nuclear state is shared as well
        mine, theirs = ([np.asarray(leaf) for one in fold_local_fgm.species(t, generator, target)[0].values() for leaf in one]
                        for t in (tune, other))
        assert all(np.array_equal(a, b) for a, b in zip(mine, theirs, strict=True))


def test_hyperon_line_bins_tile_the_total(tune):
    """QEL-CC-LAMBDA (Pais) on a nucleon at rest, as its total: bins on the lines of the three hyperons.
    QEL-Ma is the untuned 0.99 here (0.961242 in G18_10a_02_11a)."""
    channel = build_channel(tune, "QEL-CC-LAMBDA", NUMUBAR, C12)
    assert channel.spectrum is None and build_channel(tune, "QEL-CC-LAMBDA", NUMU, C12) is None
    assert channel.parameters["QEL-Ma"] == 0.99
    pars, energy = dict(channel.parameters), 0.6
    sigma = float(channel.sigma(pars, np.asarray([energy]))[0])
    bins = np.asarray(channel.spectrum_bins(pars, energy, np.linspace(0.0, energy + 0.01, 7), np.asarray([-1.0, 0.0, 0.6, 0.9, 1.0])))
    assert bins.shape == (6, 4) and np.all(bins >= 0) and sigma > 0
    assert float(bins.sum()) == pytest.approx(sigma, rel=2e-4)


@pytest.mark.parametrize("probe, target", [(NUMU, C12), (NUMUBAR, _FREE_PROTON)])
def test_whole_tune_bins_are_the_sum_of_the_channels(probe, target, tune):
    """Every generator of the tune's list, no ``generators=``: bins for each channel GENIE produces here, by its
    own ``spectrum_bins`` or by quadrature of its point density (bookkeeping; the physics is checked per channel)."""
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

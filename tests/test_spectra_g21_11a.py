"""G21_11a_00_000: outgoing-lepton spectra of the neutrino generators (docs/SPECTRA.md).

New here are the SuSAv2 tensors for neutrinos: QEL-CC on a nucleus and MEC-CC
are the tensor contraction itself, a point density, as for electrons
(tests/test_spectra_gem21_11a.py). References are scanner point densities in
validation/g21_11a/scanner_spectra.json; MEC-CC with the copy of the carbon
tensor whose one subnormal entry is zeroed (GENIE's reader on macOS stops at
it). QEL-CC on a free nucleon goes to Llewellyn-Smith, an elastic line with
bin integrals only.

RES and DIS are the same functions on the same nuclear state as in
G18_10i_00_000 (asserted here; validated there against the scanner), and
the coherent channels are those of G18_10a_02_11a and QEL-NC that of G18_10i;
MEC-NC is the empirical cluster fold with this tune's rate, and the channels
below 1% raise Unsupported as in G18_10a.

Run through the memory guard:
    scripts/memguard.py --limit-gb 6 --timeout 900 -- .venv/bin/python -m pytest tests/test_spectra_g21_11a.py -q -p no:warnings
"""
import dataclasses
import gc
import json
import pathlib

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from genie_diff_scanner.models import inelastic_fold  # noqa: E402
from genie_diff_scanner.models.tensor_em import GEV2_TO_NB  # noqa: E402
from genie_diff_scanner.tunes import build_channel as _build_channel, build_tune, resolve_tune  # noqa: E402
from genie_diff_scanner.tunes.channels import fold_local_fgm, mec_empirical_fold  # noqa: E402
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
REFERENCE = ROOT / "validation/g21_11a/scanner_spectra.json"
TUNE = "G21_11a_00_000"
NUMU, NUMUBAR = 14, -14
C12, O16, AR40, FE56 = 1000060120, 1000080160, 1000180400, 1000260560
PROTON, NEUTRON = 1000010010, 1000000010
MUON = 0.1056583745
LIST = {"QEL-CC": "CCQE", "MEC-CC": "CCMEC"}
NUCLEI = [(NUMU, C12), (NUMUBAR, O16), (NUMU, AR40), (NUMUBAR, FE56), (NUMUBAR, C12), (NUMU, FE56)]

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
    def get(generator, probe, target):
        key = (generator, probe, target)
        if key not in _BUILT:
            _BUILT[key] = build_channel(tune, generator, probe, target)
        return _BUILT[key]
    yield get
    _BUILT.clear()
    jax.clear_caches()
    gc.collect()


def _spectrum_nb(channel, energy, eprime, cosine, values=None):
    eprime = np.asarray(eprime)
    return np.asarray(channel.spectrum(dict(channel.parameters) if values is None else values, energy, eprime,
                                       np.full_like(eprime, cosine))) * GEV2_TO_NB


def _plane(channel, energy, lepton_mass, panels, q2_panels):
    """Integral of channel.spectrum over the lepton plane, as dE' dQ2 / (2 E p') in log Q2."""
    x, w = np.polynomial.legendre.leggauss(4)
    x, w = (x + 1) / 2, w / 2
    edges = np.linspace(lepton_mass + 1e-9, energy - 1e-9, panels + 1)
    ep = (edges[:-1, None] + np.diff(edges)[:, None] * x).ravel()
    wep = (np.diff(edges)[:, None] * w).ravel()
    p = np.sqrt(ep**2 - lepton_mass**2)
    low, high = np.maximum(1e-6, 2 * energy * (ep - p) - lepton_mass**2), 2 * energy * (ep + p) - lepton_mass**2
    t_edges = np.log(low)[:, None] + (np.log(high) - np.log(low))[:, None] * np.linspace(0, 1, q2_panels + 1)
    q2 = np.exp((t_edges[:, :-1, None] + np.diff(t_edges, axis=1)[:, :, None] * x).reshape(len(ep), -1))
    wq = (np.diff(t_edges, axis=1)[:, :, None] * w).reshape(len(ep), -1)
    cosine = np.clip((2 * energy * ep[:, None] - lepton_mass**2 - q2) / (2 * energy * p[:, None]), -1.0, 1.0)
    density = np.asarray(channel.spectrum(dict(channel.parameters), energy, np.broadcast_to(ep[:, None], cosine.shape), cosine))
    return float(np.sum(wep[:, None] * wq * q2 / (2 * energy * p[:, None]) * density))


# ---------------------------------------------------------------- check 1: the scanner

@pytest.mark.parametrize("probe, target", NUCLEI)
@pytest.mark.parametrize("generator", ["QEL-CC", "MEC-CC"])
def test_tensor_spectrum_is_the_scanner_point_density(generator, probe, target, channels, reference):
    """GENIE samples the lepton from the tensor contraction: the same number, on every nucleus."""
    channel = channels(generator, probe, target)
    seen = 0.0
    for kinematic in reference[f"{LIST[generator]}|{probe}|{target}"]["kinematics"].values():
        port = _spectrum_nb(channel, kinematic["E"], kinematic["eprime"], kinematic["cos"])
        scan = np.asarray(kinematic[generator])
        seen = max(seen, np.abs(scan).max())
        assert np.allclose(port, scan, rtol=1e-8, atol=1e-10 * max(np.abs(scan).max(), 1e-30)), (generator, probe, target)
    assert seen > 1e-7                       # nb / GeV: not the empty table of the unpatched MEC tensor


def test_spectra_follow_moved_parameters(channels, reference):
    """Every movable XML key of the two channels moved by up to 5% at once."""
    moved = reference["moved_parameters"]
    for generator in LIST:
        channel = channels(generator, NUMU, C12)
        values = {key: moved.get(key, value) for key, value in channel.parameters.items()}
        assert sum(values[key] != channel.parameters[key] for key in values) >= 1, generator
        for name, kinematic in reference[f"moved|{LIST[generator]}|{NUMU}|{C12}"]["kinematics"].items():
            port = _spectrum_nb(channel, kinematic["E"], kinematic["eprime"], kinematic["cos"], values)
            scan = np.asarray(kinematic[generator])
            assert np.allclose(port, scan, rtol=1e-8, atol=1e-10 * np.abs(scan).max()), (generator, name)
            nominal = np.asarray(reference[f"{LIST[generator]}|{NUMU}|{C12}"]["kinematics"][name][generator])
            assert np.abs(nominal - scan).max() > 1e-3 * np.abs(scan).max(), (generator, name)


# ---------------------------------------------------------------- check 2: integrals

@pytest.mark.parametrize("generator, probe, target, energy", [("QEL-CC", NUMU, C12, 1.0), ("MEC-CC", NUMU, C12, 1.0),
                                                              ("QEL-CC", NUMUBAR, AR40, 3.0)])
def test_plane_integral_of_the_tensor_spectrum_is_the_total(generator, probe, target, energy, channels):
    channel = channels(generator, probe, target)
    sigma = float(channel.sigma(dict(channel.parameters), np.asarray([energy]))[0])
    assert _plane(channel, energy, MUON, 120, 16) == pytest.approx(sigma, rel=1e-3)


def test_quasi_elastic_line_on_a_free_nucleon_has_bins_only(channels):
    """The hybrid sends a free nucleon to Llewellyn-Smith: an elastic line. On a neutron
    the muon takes up to M_n - M_p more than the beam energy."""
    for probe, target, top in ((NUMU, NEUTRON, 0.002), (NUMUBAR, PROTON, 0.0)):
        channel = channels("QEL-CC", probe, target)
        assert "LwlynSmith" in channel.algorithm and channel.spectrum is None and channel.spectrum_bins is not None
        pars, energy = dict(channel.parameters), 1.0
        sigma = float(channel.sigma(pars, np.asarray([energy]))[0])
        bins = np.asarray(channel.spectrum_bins(pars, energy, np.linspace(0.0, energy + top, 7), np.linspace(-1.0, 1.0, 5)))
        assert bins.shape == (6, 4) and np.all(bins >= 0)
        assert float(bins.sum()) == pytest.approx(sigma, rel=1e-6), (probe, target)
        for column in (bins > 0).T:                   # the line crosses each cos bin once
            lit = np.flatnonzero(column)
            assert len(lit) >= 1 and np.all(np.diff(lit) == 1)


# ---------------------------------------------------------------- check 3: derivatives

@pytest.mark.parametrize("generator, probe, target, energy, cosine, eprime", [
    ("QEL-CC", NUMU, AR40, 1.0, 0.5, (0.55, 0.70, 0.85)), ("QEL-CC", NUMUBAR, C12, 3.0, 0.95, (2.3, 2.6, 2.8)),
    ("MEC-CC", NUMUBAR, AR40, 3.0, 0.95, (1.9, 2.3, 2.7)), ("MEC-CC", NUMU, C12, 1.0, 0.5, (0.35, 0.50, 0.65)),
])
def test_spectrum_derivative_matches_finite_differences(generator, probe, target, energy, cosine, eprime, channels):
    """Every differentiable parameter: scales, CKM-Vud, and on argon the removal energies
    and Fermi momenta that carry the carbon tensor to another nucleus."""
    channel = channels(generator, probe, target)
    base, eprime = dict(channel.parameters), np.asarray(eprime)
    cosines = np.full_like(eprime, cosine)
    assert len(channel.differentiable) >= (5 if target == AR40 else 2)
    for key in channel.differentiable:
        tangent = np.asarray(jax.jvp(lambda x: channel.spectrum({**base, key: x}, energy, eprime, cosines),
                                     (float(base[key]),), (1.0,))[1])
        step = 1e-4 * abs(base[key])
        finite = (np.asarray(channel.spectrum({**base, key: base[key] + step}, energy, eprime, cosines)) -
                  np.asarray(channel.spectrum({**base, key: base[key] - step}, energy, eprime, cosines))) / (2 * step)
        scale = max(np.abs(tangent).max(), np.abs(finite).max())
        assert scale > 0, key
        assert np.allclose(tangent, finite, atol=1e-4 * scale), (key, tangent, finite)


# ---------------------------------------------------------------- reuse and interface

def _state(tune, generator, target):
    """The nuclear state of a folded generator as arrays."""
    species, _ = fold_local_fgm.species(tune, generator, target)
    assert not any(isinstance(one, inelastic_fold.Shells) for one in species.values())
    return [np.asarray(value) for one in species.values() for value in one]


@pytest.mark.parametrize("generator", ["RES-CC", "RES-NC", "DIS-CC", "DIS-NC"])
def test_folded_channels_are_those_of_g18_10i(generator, tune):
    """Same algorithm, same value of every parameter and the same nuclear state (species,
    FermiMover binding): the same spectrum function, validated against the scanner in
    tests/test_spectra_g18_10i.py."""
    other = resolve_tune("G18_10i_00_000")
    for probe, target in ((NUMU, C12), (NUMUBAR, AR40)):
        mine, theirs = build_channel(tune, generator, probe, target), build_channel(other, generator, probe, target)
        assert mine.algorithm == theirs.algorithm and dict(mine.parameters) == dict(theirs.parameters), generator
        assert mine.spectrum is not None and theirs.spectrum is not None
        for a, b in zip(_state(tune, generator, target), _state(other, generator, target)):
            assert np.array_equal(a, b), generator
        assert fold_local_fgm._module(tune, generator, "genie::FermiMover") == fold_local_fgm._module(other, generator, "genie::FermiMover")


@pytest.mark.parametrize("generator, name", [("COH-CC-PION", "G18_10a_02_11a"), ("COH-NC-PION", "G18_10a_02_11a"),
                                             ("QEL-NC", "G18_10i_00_000")])
def test_other_spectra_are_those_of_validated_tunes(generator, name, tune):
    """The coherent density and the elastic line of QEL-NC do not use the event's nuclear
    state: the same algorithm and parameters are the same spectrum
    (tests/test_spectra_g18_10a.py, tests/test_spectra_g18_10i.py)."""
    other = resolve_tune(name)
    mine, theirs = build_channel(tune, generator, NUMU, C12), build_channel(other, generator, NUMU, C12)
    assert mine.algorithm == theirs.algorithm and dict(mine.parameters) == dict(theirs.parameters)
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
    so the lepton plane holds the whole rate (30 x 8 panels: validation/g21_11a/spectra_summary.json)."""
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
        tangent = np.asarray(jax.jvp(lambda x: evaluate({**base, key: x}), (float(base[key]),), (1.0,))[1])
        step = 1e-4 * abs(base[key])
        finite = (np.asarray(evaluate({**base, key: base[key] + step})) - np.asarray(evaluate({**base, key: base[key] - step}))) / (2 * step)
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
    QEL-Ma is the untuned 0.99 here, as in G18_10i_00_000."""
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


def test_tune_spectrum_of_the_point_density_channels(tune):
    """Every channel with a point density at once; zero outside the lepton plane."""
    built = ("QEL-CC", "MEC-CC", "COH-CC-PION")
    model = build_tune(tune, NUMU, C12, generators=built)
    eprime, cosine = np.asarray([0.55, 0.70, 0.85, 1.2, 0.05]), np.asarray([0.8, 0.8, 0.8, 0.8, 0.8])
    parts = model.spectrum(energy=1.0, eprime=eprime, cosine=cosine, convention="raw")
    assert set(parts) == set(built)
    for name, values in parts.items():
        values = np.asarray(values)
        assert np.all(np.isfinite(values)) and np.all(values >= 0) and np.all(values[3:] == 0), name
    assert np.argmax(np.asarray(parts["QEL-CC"])) == 2 and np.asarray(parts["MEC-CC"])[1] > 0
    tangent = np.asarray(model.spectrum_jvp({"QEL-CC-XSecScale": 1.0}, energy=1.0, eprime=eprime, cosine=cosine, convention="raw"))
    assert np.allclose(tangent, np.asarray(parts["QEL-CC"]), rtol=1e-12)
    bins = model.spectrum_bins(energy=1.0, eprime_edges=[0.6, 0.8, 0.95], cosine_edges=[0.7, 0.9], order=6, convention="raw")
    assert all(np.asarray(v).shape == (2, 1) for v in bins.values()) and float(bins["QEL-CC"][0, 0]) > 0

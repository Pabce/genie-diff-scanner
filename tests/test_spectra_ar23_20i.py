"""AR23_20i_00_000 (the configuration of G24_20i_00_000): outgoing-lepton spectra (docs/SPECTRA.md).

The nuclear model is the correlated local Fermi gas. In GENIE's event chain a
nucleon at vertex radius r has the removal energy T_Fermi(r) + RFG-NucRemovalE
- T(p), one with a negative value is thrown again (which cuts the SRC tail a
little above the local Fermi momentum), and FermiMover gives it the energy
M - E_removal - p^2 / (2 (M_A - M)). RES and DIS are folded over that state,
radius by radius (models.inelastic_fold.Shells).

The scanner's nuclear fold is not that chain: it keeps the whole tail and puts
the remnant nucleus on its mass shell. The fold is validated against it in
that convention (the build_scanner_fold of tunes.channels.res and dis; same
code, two switches), and with the switches of the plain gas against the
radius-averaged fold of G18_10a. GENIE's chain itself has no reference.

QEL-CC is the correlated Nieves model with the z-expansion: bins. MEC-CC is the
SuSAv2 tensor, a point density (scanner with the carbon tensor copy whose one
subnormal entry is zeroed). MEC-NC is the empirical cluster fold on this gas.
References: validation/ar23_20i/scanner_spectra.json.

Run through the memory guard:
    scripts/memguard.py --limit-gb 6 --timeout 900 -- .venv/bin/python -m pytest tests/test_spectra_ar23_20i.py -q -p no:warnings
"""
import dataclasses
import gc
import json
import pathlib

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from genie_diff_scanner.models import inelastic_fold, nuclear_general, nuclear_map  # noqa: E402
from genie_diff_scanner.models.tensor_em import GEV2_TO_NB  # noqa: E402
from genie_diff_scanner.tunes import Unsupported, build_channel as _build_channel, build_tune, resolve_tune  # noqa: E402
from genie_diff_scanner.tunes.channels import dis, fold_local_fgm, mec_empirical_fold, qe, res  # noqa: E402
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
REFERENCE = ROOT / "validation/ar23_20i/scanner_spectra.json"
TUNE = "AR23_20i_00_000"
NUMU, NUMUBAR = 14, -14
C12, AR40 = 1000060120, 1000180400
LIST = {"MEC-CC": "CCMEC", "RES-CC": "CCRES", "RES-NC": "NCRES", "DIS-CC": "CCDIS", "DIS-NC": "NCDIS"}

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
        """``scanner_fold``: RES or DIS as the scanner folds it (whole tail, remnant on its mass shell)."""
        key = (generator, probe, target, scanner_fold)
        if key not in _BUILT:
            module = res if generator.startswith("RES") else dis
            build = module.build_scanner_fold if scanner_fold else build_channel
            _BUILT[key] = build(tune, generator, probe, target)
        return _BUILT[key]
    yield get
    _BUILT.clear()
    jax.clear_caches()
    gc.collect()


def _points(channel, energy, eprime, cosine, values=None):
    """One point per call: a single compiled program for the folded channels. nb per GeV."""
    values = dict(channel.parameters) if values is None else values
    return np.asarray([float(channel.spectrum(values, energy, np.asarray([e]), np.asarray([cosine]))[0]) for e in eprime]) * GEV2_TO_NB


def _leaves(species):
    out = []
    for one in species.values():
        out += [np.asarray(one.probability)] + [np.asarray(value) for value in one.local]
    return out


# ---------------------------------------------------------------- the configuration

def test_g24_20i_is_the_same_configuration(tune):
    """Every generator has the same algorithm and parameter values, and the folded ones
    the same nuclear state: one validation serves both names."""
    other = resolve_tune("G24_20i_00_000")
    assert tune.generators("Default") == other.generators("Default")
    assert tune.nuclear_model(AR40) == other.nuclear_model(AR40) == ("genie::LocalFGM", "SpectralFunctionLikeWithCorrelation")
    for generator in tune.generators("Default"):
        for probe, target in ((NUMU, C12), (NUMUBAR, AR40)):
            mine, theirs = build_channel(tune, generator, probe, target), build_channel(other, generator, probe, target)
            assert (mine is None) == (theirs is None), generator
            if mine is not None:
                assert mine.algorithm == theirs.algorithm and dict(mine.parameters) == dict(theirs.parameters), generator
    for a, b in zip(_leaves(fold_local_fgm.species(tune, "RES-CC", AR40)[0]), _leaves(fold_local_fgm.species(other, "RES-CC", AR40)[0])):
        assert np.array_equal(a, b)


def test_nuclear_state_follows_the_event_chain(tune):
    """Sixteen radii; at each the accepted momenta end where the removal energy
    T_Fermi + 10 MeV - T(p) turns negative, a little above the local Fermi momentum,
    and a nucleon at the Fermi surface has E_N = M - 10 MeV - kF^2 / (2 (M_A - M))."""
    species, notes = fold_local_fgm.species(tune, "RES-NC", AR40)
    neutrons = species[True]
    assert isinstance(neutrons, inelastic_fold.Shells) and neutrons.probability.shape == (16,)
    assert float(neutrons.probability.sum()) == pytest.approx(1.0, abs=1e-12)
    local = neutrons.local
    mass = float(local.nucleon_mass[0])
    fermi = np.sqrt(np.asarray(local.fermi_energy) ** 2 - mass**2)
    cap = np.asarray(local.cap)
    inner = fermi > 0.1
    assert np.all(cap[inner] > fermi[inner]) and np.all(cap[inner] - fermi[inner] < 0.06)
    assert np.allclose(np.sqrt(cap[inner] ** 2 + mass**2), np.asarray(local.fermi_energy)[inner] + 0.010, rtol=1e-12)
    for k in np.flatnonzero(inner)[:3]:
        one = inelastic_fold.LocalSpecies(*(value[k] for value in local))
        assert float(inelastic_fold.bound_energy(one, fermi[k])) == pytest.approx(
            mass - 0.010 - fermi[k] ** 2 / (2 * (float(local.target_mass[k]) - mass)), abs=1e-12)
        # the accepted momentum distribution is normalised below the cap, and most of it is the Fermi sphere
        edges = np.arange(1000) / 1000
        weights = np.asarray(local.weights[k])
        assert np.sum(weights * np.clip((cap[k] - edges) * 1000, 0.0, 1.0)) == pytest.approx(1.0, abs=1e-12)
        assert 0.80 < np.sum(weights * np.clip((fermi[k] - edges) * 1000, 0.0, 1.0)) < 0.99
    assert any("thrown again" in note for note in notes) and any("scanner" in note for note in notes)
    with pytest.raises(Unsupported, match="A = 4"):
        fold_local_fgm.species(tune, "RES-NC", 1000010020)


def test_per_radius_fold_reproduces_the_radius_averaged_fold():
    """With the switches of the plain gas (no tail, remnant on its mass shell) the sum over
    radii is the same integral as the radius-averaged fold of G18_10a, in another order."""
    plain_tune, target, generator = resolve_tune("G18_10a_02_11a"), C12, "RES-NC"
    eprime = np.asarray([1.9137])
    plain = build_channel(plain_tune, generator, NUMU, target)
    averaged = float(plain.spectrum(dict(plain.parameters), 3.0, eprime, np.asarray([0.95]))[0])
    original = fold_local_fgm.species

    def as_shells(tune, generator, target, *, order=8, scanner=None):
        _, notes = original(tune, generator, target)
        model = tune.nuclear_model(target)
        registry = tune.algorithm(*model)
        a, z = qe._ion(target)
        built = {}
        for neutron, remnant in ((False, target - 10010), (True, target - 10)):
            child = nuclear_map.resolve_child(nuclear_map.Selection(nuclear_map.Algorithm(*model), "NuclearModel"), registry,
                                              nuclear_general.Target(a, z, neutron),
                                              global_fermi_table=registry.get("FermiMomentumTable", "Default"))
            built[neutron] = fold_local_fgm._shells(a, z, neutron, qe._ion_mass(target), qe._ion_mass(remnant),
                                                    qe.NUCLEON_MASS[2112 if neutron else 2212], child, 1.4, order,
                                                    reject=False, dependent=False, by_removal=False, offset=0.0)
        return built, notes

    fold_local_fgm.species = as_shells
    try:
        summed = build_channel(plain_tune, generator, NUMU, target)
        value = float(summed.spectrum(dict(summed.parameters), 3.0, eprime, np.asarray([0.95]))[0])
    finally:
        fold_local_fgm.species = original
    assert averaged > 0 and value == pytest.approx(averaged, rel=3e-4)


# ---------------------------------------------------------------- check 1: the scanner

@pytest.mark.parametrize("probe, target", [(NUMU, C12), (NUMUBAR, C12), (NUMU, AR40), (NUMUBAR, AR40)])
def test_mec_cc_spectrum_is_the_scanner_point_density(probe, target, channels, reference):
    channel = channels("MEC-CC", probe, target)
    assert channel.algorithm == "genie::SuSAv2MECPXSec/Default"
    seen = 0.0
    for kinematic in reference[f"CCMEC|{probe}|{target}"]["kinematics"].values():
        eprime = np.asarray(kinematic["eprime"])
        port = np.asarray(channel.spectrum(dict(channel.parameters), kinematic["E"], eprime, np.full_like(eprime, kinematic["cos"]))) * GEV2_TO_NB
        scan = np.asarray(kinematic["MEC-CC"])
        seen = max(seen, np.abs(scan).max())
        assert np.allclose(port, scan, rtol=1e-8, atol=1e-10 * max(np.abs(scan).max(), 1e-30)), (probe, target)
    assert seen > 1e-7


@pytest.mark.parametrize("generator, probe, target, picks", [
    ("RES-NC", NUMU, C12, (("E1_c050", 4), ("E3_c095", 8), ("E3_c095", 11))),
    ("DIS-CC", NUMUBAR, AR40, (("E3_c095", 4), ("E3_c095", 9))),
])
def test_fold_in_the_scanner_convention_matches_the_scanner(generator, probe, target, picks, channels, reference):
    """The whole SRC tail up to LFG-MomentumCutOff and the remnant on its mass shell, 65536
    scanner states. The same radial sum, histograms and kernels as GENIE's chain."""
    channel = channels(generator, probe, target, scanner_fold=True)
    assert any("scanner's convention" in note for note in channel.notes)
    for name, index in picks:
        kinematic = reference[f"{LIST[generator]}|{probe}|{target}"]["kinematics"][name]
        port = _points(channel, kinematic["E"], [kinematic["eprime"][index]], kinematic["cos"])[0]
        scan, peak = kinematic[generator][index], np.abs(kinematic[generator]).max()
        assert scan > 0.02 * peak
        assert port == pytest.approx(scan, rel=3e-3), (generator, name, index, port / scan - 1)


def test_event_chain_differs_from_the_scanner_fold(channels, reference):
    """GENIE's chain against the scanner's on the same points: different by a few percent where
    the bulk of the Fermi sea contributes, and nothing where only the SRC tail reaches,
    because the nucleons of that tail have a negative removal energy and are thrown again."""
    genie, scanner = channels("RES-NC", NUMU, C12), channels("RES-NC", NUMU, C12, scanner_fold=True)
    kinematic = reference[f"NCRES|{NUMU}|{C12}"]["kinematics"]["E1_c050"]
    bulk, tail = kinematic["eprime"][4], kinematic["eprime"][9]
    ratio = _points(genie, 1.0, [bulk], 0.5)[0] / _points(scanner, 1.0, [bulk], 0.5)[0]
    assert 0.01 < abs(ratio - 1) < 0.10
    assert _points(scanner, 1.0, [tail], 0.5)[0] > 0 and _points(genie, 1.0, [tail], 0.5)[0] == 0.0


# ---------------------------------------------------------------- checks 2 and 3

def test_correlated_qel_cc_bins_tile_the_total(channels):
    """Sphere and tail, each with the lepton bin as integration limits."""
    channel = channels("QEL-CC", NUMU, C12)
    assert channel.algorithm == "genie::NievesQELCCPXSec/ZExp" and channel.spectrum is None
    pars, energy = dict(channel.parameters), 1.0
    sigma = float(channel.sigma(pars, np.asarray([energy]))[0])
    bins = np.asarray(channel.spectrum_bins(pars, energy, np.linspace(0.0, energy, 3), np.linspace(-1.0, 1.0, 3)))
    assert bins.shape == (2, 2) and np.all(bins >= 0) and bins[1, 1] == bins.max()
    assert float(bins.sum()) == pytest.approx(sigma, rel=1e-5)


def test_event_chain_spectrum_derivative_matches_finite_differences(channels):
    channel = channels("RES-NC", NUMU, C12)
    base = dict(channel.parameters)

    def evaluate(values):
        return channel.spectrum(values, 3.0, np.asarray([1.5137]), np.asarray([0.95]))

    for key in ("RES-Ma", "Wcut"):                  # Wcut: a boundary that moves through the bound states
        tangent = np.asarray(jax.jvp(lambda x: evaluate({**base, key: x}), (float(base[key]),), (1.0,))[1])
        step = 1e-4 * abs(base[key])
        finite = (np.asarray(evaluate({**base, key: base[key] + step})) - np.asarray(evaluate({**base, key: base[key] - step}))) / (2 * step)
        assert tangent[0] != 0 and np.allclose(tangent, finite, rtol=1e-4), (key, tangent, finite)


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


@pytest.mark.parametrize("generator", ["COH-CC-PION", "COH-NC-PION"])
def test_other_spectra_are_those_of_g18_10a(generator, tune):
    """No dependence on the event's nuclear state: the same algorithm and parameters are the
    same spectrum (tests/test_spectra_g18_10a.py)."""
    other = resolve_tune("G18_10a_02_11a")
    mine, theirs = build_channel(tune, generator, NUMU, AR40), build_channel(other, generator, NUMU, AR40)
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
    the fold is checked with electrons and GENIE events in tests/test_spectra_g18_02a.py). MECGenerator
    draws the two nucleons without a radius, which is the nuclear centre; in this correlated gas a momentum
    with a negative removal energy is thrown again, so the nucleon histogram ends a little above the central
    Fermi momentum. Every cluster state normalises its own shape, so the lepton plane holds the whole rate
    (30 x 8 panels: 8e-5, validation/ar23_20i/spectra_summary.json)."""
    channel = build_channel(tune, "MEC-NC", NUMU, C12)
    assert channel.algorithm.startswith("genie::EmpiricalMECPXSec2015") and channel.spectrum_bins is None
    mine = mec_empirical_fold.nucleon_histogram(tune, C12, True)
    plain = mec_empirical_fold.nucleon_histogram(resolve_tune("G18_10a_02_11a"), C12, True)
    assert float(mine.sum()) == pytest.approx(1.0, abs=1e-9) and not np.array_equal(mine, plain)
    assert np.flatnonzero(mine).max() < 400                 # MeV: almost none of the correlated tail survives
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
    """The same algorithm with the same value of every parameter:
    the spectrum checked in tests/test_spectra_g18_10a_small.py."""
    other = resolve_tune("G18_10a_02_11a")
    mine, theirs = build_channel(tune, generator, probe, target), build_channel(other, generator, probe, target)
    assert mine.algorithm == theirs.algorithm and dict(mine.parameters) == dict(theirs.parameters), generator
    assert (mine.spectrum is None) == (theirs.spectrum is None) and (mine.spectrum_bins is None) == (theirs.spectrum_bins is None)
    assert mine.spectrum is not None or mine.spectrum_bins is not None



def test_hyperon_line_bins_tile_the_total(tune):
    """QEL-CC-LAMBDA (Pais) on a nucleon at rest, as its total: bins on the lines of the three hyperons.
    QEL-Ma is 0.994989 in this tune."""
    channel = build_channel(tune, "QEL-CC-LAMBDA", NUMUBAR, C12)
    assert channel.spectrum is None and build_channel(tune, "QEL-CC-LAMBDA", NUMU, C12) is None
    assert channel.parameters["QEL-Ma"] == 0.994989
    pars, energy = dict(channel.parameters), 0.6
    sigma = float(channel.sigma(pars, np.asarray([energy]))[0])
    bins = np.asarray(channel.spectrum_bins(pars, energy, np.linspace(0.0, energy + 0.01, 7), np.asarray([-1.0, 0.0, 0.6, 0.9, 1.0])))
    assert bins.shape == (6, 4) and np.all(bins >= 0) and sigma > 0
    assert float(bins.sum()) == pytest.approx(sigma, rel=2e-4)


def test_charm_dis_fold_matches_the_scanner(tune, reference):
    """DIS-CC-CHARM folded over this row's nuclear state, in the scanner's convention (whole SRC tail, remnant on its mass shell). The charm-hadron threshold is an event
    limit, in GENIE's chain and in the scanner's fold."""
    channel = dis.build_scanner_fold(tune, "DIS-CC-CHARM", NUMU, C12)
    kinematic = reference["CharmCCDIS|14|1000060120"]["kinematics"]["E10_c097"]
    chosen = [3, 6, 8]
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
    On a nucleus this row's folds run radius by radius and the whole tune takes minutes; the nucleus is left to the
    tests of each channel."""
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

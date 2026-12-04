"""Electron neutrinos and antineutrinos: lepton spectra per kernel family and nuclear state (docs/SPECTRA.md).

Every spectrum was validated with muon neutrinos, row by row. The charged
current with nu_e and anti-nu_e is the same code with the electron mass: here
it is compared with the scanner once per distinct kernel and nuclear state
(validation/scanner_spectra_nue.json; 65536 fold states on nuclei; DIS-CC in
the scanner's charm convention, the correlated gas in the scanner's fold), the
bin channels are checked against their own nu_e totals, and the neutral
current is asserted to be the muon-neutrino function. The numbers of the full
comparison are in validation/spectra_nue_summary.json.

Run through the memory guard:
    scripts/memguard.py --limit-gb 6 --timeout 900 -- .venv/bin/python -m pytest tests/test_spectra_nue.py -q -p no:warnings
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
from genie_diff_scanner.tunes import build_channel as _build_channel, resolve_tune  # noqa: E402
from genie_diff_scanner.tunes.channels import dis, res  # noqa: E402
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
REFERENCE = ROOT / "validation/scanner_spectra_nue.json"
NUE, NUEBAR, NUMU, NUMUBAR = 12, -12, 14, -14
C12, AR40, PROTON, NEUTRON = 1000060120, 1000180400, 1000010010, 1000000010
ELECTRON, MUON = 0.0005109989461, 0.1056583745
G18_10A, G18_10I, G21, AR23, G18_02A, G18_01A = ("G18_10a_02_11a", "G18_10i_00_000", "G21_11a_00_000", "AR23_20i_00_000",
                                                 "G18_02a_00_000", "G18_01a_00_000")
ROWS = (G18_10A, G18_10I, G21, AR23, "G24_20i_00_000", G18_02A, G18_01A)
GENERATOR = {"CCQE": "QEL-CC", "CCMEC": "MEC-CC", "CCRES": "RES-CC", "CCDIS": "DIS-CC", "CharmCCDIS": "DIS-CC-CHARM"}

pytestmark = pytest.mark.skipif(not DEFAULT_CONFIG_ROOT.is_dir(), reason="GENIE config tree not available")


@pytest.fixture(scope="module")
def reference():
    if not REFERENCE.is_file():
        pytest.skip("scanner reference not available")
    return json.loads(REFERENCE.read_text())


_BUILT = {}


@pytest.fixture(scope="module")
def channels():
    def get(name, generator, probe, target, scanner_fold=False):
        """``scanner_fold``: RES or DIS on a nucleus as the scanner folds it (tunes.channels.res/dis.build_scanner_fold)."""
        key = (name, generator, probe, target, scanner_fold)
        if key not in _BUILT:
            module = res if generator.startswith("RES") else dis
            build = module.build_scanner_fold if scanner_fold else build_channel
            _BUILT[key] = build(resolve_tune(name), generator, probe, target)
        return _BUILT[key]
    yield get
    _BUILT.clear()
    jax.clear_caches()
    gc.collect()


def _density(channel, values, energy, eprime, cosine, chunk=4):
    """channel.spectrum in calls of ``chunk`` points (the last one padded): one compiled program per channel."""
    eprime = np.asarray(eprime, float)
    padded = np.concatenate([eprime, np.full(-len(eprime) % chunk, eprime[-1])])
    parts = [channel.spectrum(values, energy, padded[i:i + chunk], np.full(chunk, cosine)) for i in range(0, len(padded), chunk)]
    return jnp.concatenate(parts)[:len(eprime)]


def _tangent(evaluate, base, key):
    return np.asarray(jax.jvp(lambda x: evaluate({**base, key: x}), (float(base[key]),), (1.0,))[1])


def _central(evaluate, base, key, step):
    return (np.asarray(evaluate({**base, key: base[key] + step})) - np.asarray(evaluate({**base, key: base[key] - step}))) / (2 * step)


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


# ---------------------------------------------------------------- neutral current: the muon-neutrino function

@pytest.mark.parametrize("name", ROWS)
def test_neutral_current_channels_do_not_know_the_flavour(name):
    tune = resolve_tune(name)
    for generator, target in (("QEL-NC", C12), ("RES-NC", C12), ("DIS-NC", C12), ("COH-NC-PION", C12), ("MEC-NC", C12), ("DFR-NC", PROTON)):
        electron, muon = build_channel(tune, generator, NUE, target), build_channel(tune, generator, NUMU, target)
        assert electron.algorithm == muon.algorithm and dict(electron.parameters) == dict(muon.parameters), (name, generator)
        assert electron.differentiable == muon.differentiable


@pytest.mark.parametrize("name, generator, probes, target", [(G18_10A, "QEL-NC", (NUE, NUMU), C12), (G18_10A, "COH-NC-PION", (NUEBAR, NUMUBAR), AR40),
                                                            (G18_10A, "MEC-NC", (NUEBAR, NUMUBAR), C12), (G18_10A, "DFR-NC", (NUE, NUMU), PROTON),
                                                            (G18_02A, "RES-NC", (NUEBAR, NUMUBAR), C12)])
def test_neutral_current_spectrum_is_the_muon_neutrino_one(name, generator, probes, target, channels):
    electron, muon = (channels(name, generator, probe, target) for probe in probes)
    eprime, cosine = np.asarray([0.35, 0.60, 0.85]), np.full(3, 0.9 if generator == "COH-NC-PION" else 0.5)
    if electron.spectrum is None:
        edges = (np.linspace(0.0, 1.0, 5), np.asarray([-1.0, 0.0, 0.8, 1.0]))
        a, b = (np.asarray(c.spectrum_bins(dict(c.parameters), 1.0, *edges)) for c in (electron, muon))
    else:
        a, b = (np.asarray(c.spectrum(dict(c.parameters), 1.0, eprime, cosine)) for c in (electron, muon))
    assert np.abs(b).max() > 0 and np.array_equal(a, b)


# ---------------------------------------------------------------- check 1: the scanner

CASES = [
    # the hadron tensors, direct
    (G18_10A, "CCMEC", NUE, C12, "E1_c090", "direct"), (G21, "CCQE", NUEBAR, AR40, "E05_c090", "direct"), (G21, "CCMEC", NUE, C12, "E1_c050", "direct"),
    # free nucleons: the density with its Jacobian
    (G18_10A, "CCRES", NUE, NEUTRON, "E05_c090", "direct"), (G18_10A, "CCDIS", NUEBAR, PROTON, "E3_c095", "direct"),
    (G18_01A, "CCRES", NUEBAR, NEUTRON, "E1_c050", "direct"),
    # folds: local Fermi gas, Bodek-Ritchie, Rein-Sehgal, charm; the correlated gas in the scanner's convention
    (G18_10A, "CCRES", NUE, C12, "E05_c050", "fold"), (G18_10A, "CCDIS", NUEBAR, AR40, "E3_c095", "scanner"),
    (G18_02A, "CCRES", NUEBAR, C12, "E1_c090", "fold"), (G18_01A, "CCRES", NUE, AR40, "E05_c090", "fold"),
    (G18_02A, "CharmCCDIS", NUE, C12, "E10_c097", "fold"), (AR23, "CCRES", NUE, C12, "E1_c090", "scanner"),
]


@pytest.mark.parametrize("name, lists, probe, target, kinematic, kind", CASES)
def test_electron_neutrino_spectrum_matches_the_scanner(name, lists, probe, target, kinematic, kind, channels, reference):
    generator = GENERATOR[lists]
    channel = channels(name, generator, probe, target, scanner_fold=kind == "scanner")
    entry = reference[f"{name}|{lists}|{probe}|{target}"][kinematic]
    eprime, scan, peak = np.asarray(entry["eprime"]), np.asarray(entry["scanner_nb"]), entry["peak_nb"]
    chosen = np.flatnonzero(scan > 0.02 * peak)
    if kind != "direct":             # a fold costs 0.5 to 2 s per point, and 17 s on the correlated gas
        chosen = chosen[:2] if name == AR23 else chosen[::2][:4]
    assert len(chosen) >= 2
    port = np.asarray(_density(channel, dict(channel.parameters), entry["E"], eprime[chosen], entry["cos"])) * GEV2_TO_NB
    rtol, atol = (1e-6, 1e-8 * peak) if kind == "direct" else (5e-3, 2e-3 * peak)
    assert np.allclose(port, scan[chosen], rtol=rtol, atol=atol), (name, lists, probe, target, port / scan[chosen] - 1)


def test_the_electron_reaches_where_the_muon_cannot(channels):
    """No muon mass in the support: an electron of 80 MeV is allowed, a muon of that total energy is not."""
    electron, muon = channels(G18_10A, "MEC-CC", NUE, C12), channels(G18_10A, "MEC-CC", NUMU, C12)
    eprime, cosine = np.asarray([0.08, 0.60]), np.full(2, 0.9)
    a = np.asarray(electron.spectrum(dict(electron.parameters), 1.0, eprime, cosine))
    b = np.asarray(muon.spectrum(dict(muon.parameters), 1.0, eprime, cosine))
    assert a[0] > 0 and b[0] == 0 and a[1] > 0 and b[1] > 0 and a[1] != b[1]


# ---------------------------------------------------------------- check 2: against the nu_e totals

@pytest.mark.parametrize("name, generator, probe, target, energy, tolerance", [
    (G18_10A, "QEL-CC", NUE, C12, 0.5, 1e-4),             # Nieves, dipole
    (G18_02A, "QEL-CC", NUEBAR, AR40, 1.0, 1e-5),         # Llewellyn-Smith on Bodek-Ritchie
    (G18_10A, "QEL-CC", NUEBAR, PROTON, 0.5, 1e-6),       # the free-nucleon line
    (G18_10A, "QEL-CC-LAMBDA", NUEBAR, C12, 0.5, 2e-4), (G18_10A, "QEL-CC-CHARM", NUE, C12, 2.6, 2e-4),
])
def test_bins_tile_the_electron_neutrino_total(name, generator, probe, target, energy, tolerance, channels):
    channel = channels(name, generator, probe, target)
    assert channel.spectrum is None and channel.spectrum_bins is not None
    pars = dict(channel.parameters)
    sigma = float(channel.sigma(pars, np.asarray([energy]))[0])
    bins = np.asarray(channel.spectrum_bins(pars, energy, np.linspace(0.0, energy + 0.01, 5), np.asarray([-1.0, 0.0, 0.6, 0.9, 1.0])))
    assert sigma > 0 and bins.shape == (4, 4) and np.all(np.isfinite(bins)) and np.all(bins >= 0)
    assert float(bins.sum()) == pytest.approx(sigma, rel=tolerance)


@pytest.mark.parametrize("name, generator, probe, target, energy, panels, floor, tolerance, share", [
    (G21, "QEL-CC", NUE, C12, 0.5, (120, 16), 1e-6, 2e-3, 1.0),                    # SuSAv2 tensor
    (G18_10A, "MEC-CC", NUEBAR, AR40, 0.5, (60, 12), 1e-6, 2e-3, 1.0),             # Valencia tensor
    (G18_10A, "COH-CC-PION", NUE, C12, 1.0, (200, 24), 1e-6, 1e-4, 1.0),           # Berger-Sehgal
    (G18_01A, "COH-CC-PION", NUEBAR, AR40, 0.5, (200, 24), 1e-6, 5e-4, 0.99106),   # Rein-Sehgal
    (G18_02A, "MEC-CC", NUE, C12, 1.0, (8, 3), 0.01, 2e-3, 1.0),                   # empirical cluster fold
])
def test_plane_integral_is_the_electron_neutrino_total(name, generator, probe, target, energy, panels, floor, tolerance, share, channels):
    """With an electron the Berger-Sehgal coherent plane integral is the total: the sliver of the model's range below
    the smallest Q2 of a muon (0.4% of the total at 1 GeV on carbon) is gone. The Rein-Sehgal one stays below it:
    COHXSec integrates the model's whole x, y rectangle, and its part with Q2 = 2 M_N E x y above the largest Q2
    the lepton reaches holds no lepton (E', cos) whatever its mass, 0.89% of the total here; plane plus that part
    is the total to 1e-5 (validation/spectra_nue_summary.json)."""
    channel = channels(name, generator, probe, target)
    sigma = float(channel.sigma(dict(channel.parameters), np.asarray([energy]))[0])
    assert _plane(channel, energy, ELECTRON, *panels, q2_floor=floor) == pytest.approx(share * sigma, rel=tolerance)


# ---------------------------------------------------------------- check 3: derivatives

@pytest.mark.parametrize("name, generator, probe, target, energy, cosine, eprime, key, tolerance", [
    (G18_10A, "MEC-CC", NUE, C12, 1.0, 0.9, (0.45, 0.60, 0.75), "MEC-CC-XSecScale", 1e-9),
    (G21, "QEL-CC", NUEBAR, AR40, 0.5, 0.9, (0.30, 0.38, 0.44), "QEL-CC-XSecScale", 1e-9),
    (G18_10A, "RES-CC", NUE, C12, 0.5, 0.5, (0.10, 0.16, 0.21), "RES-Ma", 1e-6),
    (G18_02A, "MEC-CC", NUE, C12, 1.0, 0.9, (0.55, 0.65, 0.75), "EmpiricalMEC-Mq2d", 1e-6),
])
def test_electron_neutrino_derivative_matches_finite_differences(name, generator, probe, target, energy, cosine, eprime, key, tolerance, channels):
    channel = channels(name, generator, probe, target)
    base = dict(channel.parameters)
    assert key in channel.differentiable

    def evaluate(values):
        return _density(channel, values, energy, eprime, cosine)

    tangent = _tangent(evaluate, base, key)
    finite = _central(evaluate, base, key, 1e-4 * abs(base[key]))
    assert np.all(tangent != 0) and np.allclose(tangent, finite, rtol=max(tolerance, 1e-7)), (name, generator, tangent, finite)

"""G18_10a_02_11a: lepton spectra of the eight small generators, and the whole tune (docs/SPECTRA.md).

NUE-EL, IMD and IMD-ANH scatter on an atomic electron at rest, QEL-CC-CHARM
(Kovalenko) and QEL-CC-LAMBDA (Pais) on a nucleon at rest as their totals do:
the lepton lies on a two-body line and the channel gives bin integrals that
add up to the total. DFR-CC and DFR-NC (Rein, free protons only) are the
model's (x, y, |t|) density with |t| integrated, by the Jacobian. DIS-CC-CHARM
(Aivazis) is folded over the nuclear state like DIS-CC; its charm-hadron
threshold is an event limit, which the scanner's fold applies too
(validation/g18_10a/scanner_spectra.json, 65536 fold states).

Every one of these but QEL-CC-LAMBDA is the same function in all mainstream
neutrino tunes; the other rows assert that and test what is their own.

Run through the memory guard:
    scripts/memguard.py --limit-gb 6 --timeout 900 -- .venv/bin/python -m pytest tests/test_spectra_g18_10a_small.py -q -p no:warnings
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
from genie_diff_scanner.tunes import Unsupported, build_channel as _build_channel, build_tune, resolve_tune  # noqa: E402
from genie_diff_scanner.tunes.channels import spectra_unbuilt  # noqa: E402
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
NUMU, NUMUBAR, NUE, NUEBAR = 14, -14, 12, -12
C12, AR40, PROTON, NEUTRON = 1000060120, 1000180400, 1000010010, 1000000010
MUON = 0.1056583745
SMALL = ("DIS-CC-CHARM", "QEL-CC-CHARM", "QEL-CC-LAMBDA", "NUE-EL", "IMD", "IMD-ANH", "DFR-CC", "DFR-NC")
FORWARD = np.asarray([-1.0, 0.0, 0.99, 0.9999, 0.999999, 1.0])        # the electron channels are within a degree of the beam
WIDE = np.asarray([-1.0, 0.0, 0.6, 0.9, 0.99, 1.0])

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


def _tangent(evaluate, base, key):
    return np.asarray(jax.jvp(lambda x: evaluate({**base, key: x}), (float(base[key]),), (1.0,))[1])


def _central(evaluate, base, key, step):
    return (np.asarray(evaluate({**base, key: base[key] + step})) - np.asarray(evaluate({**base, key: base[key] - step}))) / (2 * step)


def _plane(channel, energy, lepton_mass, panels, q2_panels, q2_floor=1e-4):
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


def test_no_generator_is_left_without_a_spectrum(tune):
    assert set(SMALL) <= set(tune.generators("Default")) and not spectra_unbuilt.REASONS


# ---------------------------------------------------------------- lines: bins that add up to the total

@pytest.mark.parametrize("generator, probe, target, energy, cosines, tolerance", [
    ("NUE-EL", NUMU, C12, 1.0, FORWARD, 1e-12), ("NUE-EL", NUMUBAR, AR40, 3.0, FORWARD, 1e-12), ("NUE-EL", NUE, C12, 1.0, FORWARD, 1e-12),
    ("IMD", NUMU, C12, 12.0, FORWARD, 1e-6), ("IMD", NUMU, AR40, 19.0, FORWARD, 1e-6), ("IMD-ANH", NUEBAR, C12, 15.0, FORWARD, 1e-10),
    # at 2.65 GeV the muon of charm production is slower in the centre of mass than the centre of mass: two pieces of the line per angle
    ("QEL-CC-CHARM", NUMU, C12, 2.65, WIDE, 2e-4), ("QEL-CC-CHARM", NUMU, C12, 5.0, WIDE, 2e-4), ("QEL-CC-CHARM", NUMU, PROTON, 15.0, WIDE, 2e-4),
    ("QEL-CC-LAMBDA", NUMUBAR, C12, 0.6, WIDE, 2e-4), ("QEL-CC-LAMBDA", NUMUBAR, PROTON, 2.0, WIDE, 2e-4),
])
def test_line_bins_tile_the_total(generator, probe, target, energy, cosines, tolerance, channels):
    channel = channels(generator, probe, target)
    assert channel.spectrum is None and channel.spectrum_bins is not None
    assert any(note.startswith("Spectrum: bin integrals only") for note in channel.notes)
    pars = dict(channel.parameters)
    sigma = float(channel.sigma(pars, np.asarray([energy]))[0])
    top = energy + 0.01
    whole = np.asarray(channel.spectrum_bins(pars, energy, np.asarray([0.0, top]), np.asarray([-1.0, 1.0])))
    assert sigma > 0 and float(whole[0, 0]) == pytest.approx(sigma, rel=1e-12)
    bins = np.asarray(channel.spectrum_bins(pars, energy, np.linspace(0.0, top, 7), cosines))
    assert bins.shape == (6, len(cosines) - 1) and np.all(np.isfinite(bins)) and np.all(bins >= 0)
    assert float(bins.sum()) == pytest.approx(sigma, rel=tolerance)
    if generator in ("NUE-EL", "IMD", "IMD-ANH"):
        assert not bins[:, 0].any() and bins[:, 2:].sum() > 0.5 * sigma         # on an electron everything goes forward


def test_electron_recoil_line_of_nue_el(channels):
    """GENIE's primary lepton of NUE-EL is the recoil electron, with cos = (1 + m/E) sqrt(T / (T + 2m))."""
    channel = channels("NUE-EL", NUMU, C12)
    pars, energy, electron = dict(channel.parameters), 1.0, 0.0005109989461
    kinetic = np.asarray([0.2, 0.5])
    cosine = (1 + electron / energy) * np.sqrt(kinetic / (kinetic + 2 * electron))
    low, high = np.asarray(channel.spectrum_bins(pars, energy, kinetic + electron, np.asarray([cosine[0] - 1e-9, cosine[1] + 1e-9])))[0, 0], \
        np.asarray(channel.spectrum_bins(pars, energy, kinetic + electron, np.asarray([-1.0, 1.0])))[0, 0]
    assert low == pytest.approx(high, rel=1e-9) and high > 0
    outside = np.asarray(channel.spectrum_bins(pars, energy, kinetic + electron, np.asarray([-1.0, cosine[0] - 1e-9])))[0, 0]
    assert outside == 0.0


def test_inverse_muon_decay_starts_at_its_threshold(channels):
    channel = channels("IMD", NUMU, C12)
    below = np.asarray(channel.spectrum_bins({}, 10.5, np.asarray([0.0, 10.6]), np.asarray([-1.0, 1.0])))
    assert below.shape == (1, 1) and below[0, 0] == 0.0 and float(channel.sigma({}, np.asarray([10.5]))[0]) == 0.0
    assert channels("IMD", NUMUBAR, C12) is None and channels("IMD-ANH", NUMU, C12) is None


@pytest.mark.parametrize("generator, probe, energy, e_edges, c_edges, keys", [
    ("NUE-EL", NUMU, 1.0, (0.2, 0.6), (0.99, 1.0), ("WeinbergAngle",)),
    ("QEL-CC-CHARM", NUMU, 5.0, (1.0, 2.5), (0.6, 0.95), ("Mo", "Scale-LambdaP")),
    ("QEL-CC-LAMBDA", NUMUBAR, 1.0, (0.3, 0.7), (0.3, 0.9), ("QEL-Ma", "CabibboAngle")),
])
def test_line_bin_derivative_matches_finite_differences(generator, probe, energy, e_edges, c_edges, keys, channels):
    channel = channels(generator, probe, C12)
    base = dict(channel.parameters)

    def evaluate(values):
        return channel.spectrum_bins(values, energy, np.asarray(e_edges), np.asarray(c_edges))

    for key in keys:
        name = next(k for k in base if k == key or k.endswith(":" + key))
        assert name in channel.differentiable
        tangent = _tangent(evaluate, base, name)
        finite = _central(evaluate, base, name, 1e-4 * abs(base[name]))
        assert tangent[0, 0] != 0 and np.allclose(tangent, finite, rtol=1e-6), (generator, key, tangent, finite)


# ---------------------------------------------------------------- DFR: point density on the free proton

@pytest.mark.parametrize("generator, probe, energy, lepton_mass", [("DFR-CC", NUMU, 3.0, MUON), ("DFR-NC", NUMUBAR, 5.0, 0.0)])
def test_plane_integral_of_the_diffractive_spectrum_is_the_total(generator, probe, energy, lepton_mass, channels):
    """GENIE lists diffraction for a free proton only, which stays at rest; |t| is integrated at fixed x, y."""
    channel = channels(generator, probe, PROTON)
    assert channels(generator, probe, C12) is None and channels(generator, probe, NEUTRON) is None
    sigma = float(channel.sigma(dict(channel.parameters), np.asarray([energy]))[0])
    assert _plane(channel, energy, lepton_mass, 100, 16) == pytest.approx(sigma, rel=5e-4)
    outside = np.asarray(channel.spectrum(dict(channel.parameters), energy, np.asarray([energy + 0.2, energy]), np.asarray([0.9, 0.9])))
    assert np.all(outside == 0.0)


def test_diffractive_derivative_matches_finite_differences(channels):
    channel = channels("DFR-CC", NUMU, PROTON)
    base, eprime = dict(channel.parameters), np.asarray([1.5137, 2.1137, 2.5137])

    def evaluate(values):
        return channel.spectrum(values, 3.0, eprime, np.full(3, 0.95))

    for key in ("DFR-Ma", "DFR-Beta", "DFR-t-max"):
        name = next(k for k in base if k.endswith(key))
        tangent = _tangent(evaluate, base, name)
        finite = _central(evaluate, base, name, 1e-4 * abs(base[name]))
        assert np.any(tangent != 0) and np.allclose(tangent, finite, rtol=1e-5, atol=1e-6 * np.abs(finite).max()), (key, tangent, finite)


# ---------------------------------------------------------------- DIS-CC-CHARM: the fold

@pytest.mark.parametrize("probe, target, name", [(NUMUBAR, PROTON, "E10_c097"), (NUMU, C12, "E10_c097"), (NUMUBAR, AR40, "E6_c095")])
def test_charm_dis_spectrum_matches_the_scanner(probe, target, name, channels, reference):
    """Free nucleon: the Aivazis density with its Jacobian. Nucleus: folded over the local Fermi gas of GENIE's
    event chain, with the charm-hadron threshold as an event limit, as the scanner has it."""
    channel = channels("DIS-CC-CHARM", probe, target)
    kinematic = reference[f"CharmCCDIS|{probe}|{target}"]["kinematics"][name]
    chosen = slice(1, None, 3)
    eprime = np.asarray(kinematic["eprime"])[chosen]
    port = np.asarray(channel.spectrum(dict(channel.parameters), kinematic["E"], eprime, np.full(eprime.shape, kinematic["cos"]))) * GEV2_TO_NB
    scan = np.asarray(kinematic["DIS-CC-CHARM"])[chosen]
    peak = np.abs(kinematic["DIS-CC-CHARM"]).max()
    rtol, atol = (1e-6, 1e-8 * peak) if target == PROTON else (1e-2, 3e-3 * peak)
    assert peak > 0 and np.count_nonzero(scan) >= 2
    assert np.allclose(port, scan, rtol=rtol, atol=atol), (probe, target, port / np.maximum(scan, 1e-30) - 1)


def test_plane_integral_of_charm_dis_on_a_free_neutron_is_the_total(channels):
    """The density has an edge at the charm-hadron threshold, W = M_n + 1.87 GeV, which limits this
    quadrature (400 x 48 panels: 1e-4, validation/g18_10a/spectra_summary.json)."""
    channel = channels("DIS-CC-CHARM", NUMU, NEUTRON)
    sigma = float(channel.sigma(dict(channel.parameters), np.asarray([10.0]))[0])
    assert _plane(channel, 10.0, MUON, 100, 16) == pytest.approx(sigma, rel=2e-3)


# ---------------------------------------------------------------- the whole tune

@pytest.mark.parametrize("probe, target", [(NUMU, C12), (NUMUBAR, PROTON)])
def test_whole_tune_bins_are_the_sum_of_the_channels(probe, target, tune):
    """Every generator of the tune's list, no ``generators=``: bins for each channel GENIE produces here, by its
    own ``spectrum_bins`` or by quadrature of its point density (bookkeeping; the physics is checked per channel)."""
    _BUILT.clear()                                   # the compiled channels of the tests above
    jax.clear_caches()
    gc.collect()
    model = build_tune(tune, probe, target)
    assert not model.unsupported and set(model.channels) | set(model.absent) == set(tune.generators("Default"))
    energy, e_edges, c_edges = 3.0, np.asarray([1.0, 2.0, 2.9]), np.asarray([0.8, 1.0])
    bins = model.spectrum_bins(energy=energy, eprime_edges=e_edges, cosine_edges=c_edges, order=2, convention="raw")
    assert set(bins) == set(model.channels)
    for name, channel in model.channels.items():
        values = np.asarray(bins[name])
        assert values.shape == (2, 1) and np.all(np.isfinite(values)) and np.all(values >= 0), name
        if channel.spectrum_bins is not None:
            assert np.array_equal(values, np.asarray((channel.spectrum_bins_raw or channel.spectrum_bins)(dict(channel.parameters), energy, e_edges, c_edges))), name
    assert np.all(sum(np.asarray(v) for v in bins.values()) > 0)
    if target == C12:
        # point densities: a channel with bins only says so, and a derivative of the tune is that of the channel
        with pytest.raises(Unsupported, match="QEL-CC.*use spectrum_bins"):
            model.spectrum(energy=1.0, eprime=[0.7], cosine=[0.8], convention="raw")
        eprime, cosine = np.asarray([0.45, 0.60]), np.full(2, 0.6)
        meson = model.channels["MEC-CC"]
        tangent = np.asarray(model.spectrum_jvp({"MEC-CC-XSecScale": 1.0}, energy=1.0, eprime=eprime, cosine=cosine, convention="raw"))
        assert np.all(tangent > 0) and np.allclose(tangent, np.asarray(meson.spectrum(dict(meson.parameters), 1.0, eprime, cosine)), rtol=1e-12)
        with pytest.raises(ValueError, match="DIS-CC-CHARM.*no derivative"):
            model.spectrum_jvp({"CKM-Vcs": 1.0}, energy=10.0, eprime=[4.0], cosine=[0.97], convention="raw")
    del model
    jax.clear_caches()
    gc.collect()

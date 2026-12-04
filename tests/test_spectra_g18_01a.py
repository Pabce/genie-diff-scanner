"""G18_01a_00_000: outgoing-lepton spectra of the neutrino generators (docs/SPECTRA.md).

The row differs from G18_02a_00_000 in two models. RES is Rein-Sehgal: the
free-nucleon density folded over the Bodek-Ritchie state of GENIE's event
chain, compared with the scanner (validation/g18_01a/scanner_spectra.json,
65536 fold states). COH is Rein-Sehgal on the nucleus at rest: the model's
d2sigma/dx dy with its Jacobian. QEL, DIS and MEC are the functions of
G18_02a with the same parameter values and nuclear state (asserted; checked in
tests/test_spectra_g18_02a.py).

Run through the memory guard:
    scripts/memguard.py --limit-gb 6 --timeout 900 -- .venv/bin/python -m pytest tests/test_spectra_g18_01a.py -q -p no:warnings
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
REFERENCE = ROOT / "validation/g18_01a/scanner_spectra.json"
TUNE = "G18_01a_00_000"
NUMU, NUMUBAR = 14, -14
C12, O16, AR40 = 1000060120, 1000080160, 1000180400
PROTON, NEUTRON = 1000010010, 1000000010
MUON = 0.1056583745
LIST = {"RES-CC": "CCRES", "RES-NC": "NCRES"}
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
    def get(generator, probe, target):
        key = (generator, probe, target)
        if key not in _BUILT:
            _BUILT[key] = build_channel(tune, generator, probe, target)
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


# ---------------------------------------------------------------- what is shared with G18_02a

def _state(tune, generator, target):
    return [np.asarray(leaf) for one in fold_local_fgm.species(tune, generator, target)[0].values() for leaf in one]


@pytest.mark.parametrize("generator", ["QEL-CC", "QEL-NC", "DIS-CC", "DIS-NC", "MEC-CC", "MEC-NC"])
def test_channel_is_the_one_of_g18_02a(generator, tune):
    """The same algorithm, the same value of every parameter and the same nuclear state:
    the spectrum checked in tests/test_spectra_g18_02a.py."""
    other = resolve_tune("G18_02a_00_000")
    assert tune.nuclear_model(C12) == other.nuclear_model(C12)
    for probe, target in ((NUMU, C12), (NUMUBAR, AR40)):
        mine, theirs = build_channel(tune, generator, probe, target), build_channel(other, generator, probe, target)
        assert mine.algorithm == theirs.algorithm and dict(mine.parameters) == dict(theirs.parameters), generator
        assert (mine.spectrum is None) == (theirs.spectrum is None) and (mine.spectrum_bins is None) == (theirs.spectrum_bins is None)
        if generator.startswith("DIS"):
            assert all(np.array_equal(a, b) for a, b in zip(_state(tune, generator, target), _state(other, generator, target), strict=True))
        if generator.startswith("MEC"):
            assert all(np.array_equal(mec_empirical_fold.nucleon_histogram(tune, target, neutron),
                                      mec_empirical_fold.nucleon_histogram(other, target, neutron)) for neutron in (False, True))


def test_qel_cc_bins_tile_the_total(channels):
    channel = channels("QEL-CC", NUMUBAR, C12)
    pars, energy = dict(channel.parameters), 1.0
    sigma = float(channel.sigma(pars, np.asarray([energy]))[0])
    bins = np.asarray(channel.spectrum_bins(pars, energy, np.linspace(0.0, energy + 0.01, 4), np.asarray([-1.0, 0.6, 0.9, 1.0])))
    assert bins.shape == (3, 3) and np.all(bins >= 0)
    assert float(bins.sum()) == pytest.approx(sigma, rel=1e-5)


# ---------------------------------------------------------------- RES: Rein-Sehgal, against the scanner

def test_resonance_model_is_rein_sehgal(channels):
    channel = channels("RES-CC", NUMU, C12)
    assert channel.algorithm.startswith("genie::ReinSehgalRESPXSec")
    assert {"RES-Omega", "RES-Zeta", "RES-Ma", "RES-Mv", "Wcut"} <= set(channel.parameters)
    assert channel.algorithm != build_channel(resolve_tune("G18_02a_00_000"), "RES-CC", NUMU, C12).algorithm


@pytest.mark.parametrize("generator, probe, target, name", [("RES-CC", NUMU, C12, "E3_c095"), ("RES-NC", NUMUBAR, AR40, "E1_c050"),
                                                            ("RES-NC", NUMU, O16, "E1_c090"), ("RES-CC", NUMU, PROTON, "E3_c095"),
                                                            ("RES-CC", NUMU, NEUTRON, "E1_c050"), ("RES-NC", NUMUBAR, PROTON, "E3_c095")])
def test_folded_resonance_spectrum_matches_the_scanner(generator, probe, target, name, channels, reference):
    """Nuclei: 65536 scanner states. Free nucleons: the density with its Jacobian, no fold."""
    channel = channels(generator, probe, target)
    kinematic = reference[f"{LIST[generator]}|{probe}|{target}"]["kinematics"][name]
    chosen = slice(1, None, 3)
    port = np.asarray(_density(channel, dict(channel.parameters), kinematic["E"], kinematic["eprime"][chosen], kinematic["cos"])) * GEV2_TO_NB
    scan = np.asarray(kinematic[generator])[chosen]
    peak = np.abs(kinematic[generator]).max()
    rtol, atol = (1e-6, 1e-8 * peak) if target in (PROTON, NEUTRON) else (5e-3, 2e-3 * peak)
    assert peak > 0 and np.count_nonzero(scan) >= 2
    assert np.allclose(port, scan, rtol=rtol, atol=atol), (generator, probe, target, port / np.maximum(scan, 1e-30) - 1)


def test_folded_resonance_spectrum_follows_moved_parameters(channels, reference):
    """The ten XML keys of RES-CC within 5% (a GXMLPATH overlay for the scanner), the three
    resonance-width cuts among them."""
    channel = channels("RES-CC", NUMU, C12)
    moved = reference["moved_parameters"]
    assert set(moved) <= set(channel.parameters) and len(moved) == 10
    values = {**channel.parameters, **moved}
    kinematic = reference[f"moved|CCRES|{NUMU}|{C12}"]["kinematics"]["E3_c095"]
    nominal = np.asarray(reference[f"CCRES|{NUMU}|{C12}"]["kinematics"]["E3_c095"]["RES-CC"])
    chosen = slice(1, None, 3)
    port = np.asarray(_density(channel, values, kinematic["E"], kinematic["eprime"][chosen], kinematic["cos"])) * GEV2_TO_NB
    scan = np.asarray(kinematic["RES-CC"])[chosen]
    peak = np.abs(kinematic["RES-CC"]).max()
    visible = nominal[chosen] > 0.05 * peak
    assert np.abs(scan[visible] / nominal[chosen][visible] - 1).max() > 0.05        # the move is visible
    assert np.allclose(port, scan, rtol=5e-3, atol=2e-3 * peak), port / np.maximum(scan, 1e-30) - 1


def test_resonance_derivative_matches_finite_differences(channels):
    channel = channels("RES-CC", NUMU, C12)
    base, eprime = dict(channel.parameters), (1.3137, 1.5137, 1.7137, 1.9137)       # W of a nucleon at rest passes Wcut = 1.7 GeV here

    def evaluate(values):
        return _density(channel, values, K3[0], eprime, K3[1])

    for key, tolerance in (("RES-Omega", 1e-6), ("RES-Zeta", 1e-6), ("Wcut", 2e-4)):
        tangent = _tangent(evaluate, base, key)
        finite = _central(evaluate, base, key, 1e-4 * abs(base[key]))
        assert np.all(np.abs(tangent) > 0) and np.allclose(tangent, finite, rtol=tolerance, atol=tolerance * np.abs(finite).max()), (key, tangent, finite)


def test_pauli_blocking_in_the_fold_follows_the_scanner(tune, channels, reference, tmp_path):
    """Not a configuration of this tune: UsePauliBlockingForRES switched on in an XML overlay (GXMLPATH for
    the scanner). The library multiplies the density of each nuclear state by the Pauli factor, as GENIE's
    XSec does on a moved nucleon: about half a percent less at 1 GeV and cos 0.9, the scanner's factor to 1e-5."""
    source = DEFAULT_CONFIG_ROOT / "ReinSehgalRESXSecFast.xml"
    text = source.read_text(encoding="latin-1")
    start = text.index('<param_set name="NoPauliBlock">')
    stop = text.index("</param_set>", start)
    assert text[start:stop].count("false") == 1
    (tmp_path / source.name).write_text(text[:start] + text[start:stop].replace("false", "true") + text[stop:], encoding="latin-1")
    blocked = build_channel(dataclasses.replace(tune, search_path=(tmp_path, *tune.search_path)), "RES-CC", NUMU, C12)
    plain = channels("RES-CC", NUMU, C12)
    assert any("Pauli factor" in note for note in blocked.notes) and not any("Pauli factor" in note for note in plain.notes)
    kinematic = reference[f"pauli|CCRES|{NUMU}|{C12}"]["kinematics"]["E1_c090"]
    nominal = reference[f"CCRES|{NUMU}|{C12}"]["kinematics"]["E1_c090"]
    chosen = slice(4, 8)                                        # the bulk of the spectrum
    eprime = kinematic["eprime"][chosen]
    scanner = np.asarray(kinematic["RES-CC"])[chosen] / np.asarray(nominal["RES-CC"])[chosen]
    port = (np.asarray(_density(blocked, dict(blocked.parameters), kinematic["E"], eprime, kinematic["cos"]))
            / np.asarray(_density(plain, dict(plain.parameters), kinematic["E"], eprime, kinematic["cos"])))
    assert np.all(scanner < 0.997) and np.all(scanner > 0.99)
    assert np.allclose(port, scanner, atol=5e-5), port - scanner


def test_fold_rule_is_converged(tune, channels):
    """Coarse (2, 6, 6) against fine (4, 10, 8) nodes of the fold."""
    eprime = (0.36, 0.50, 0.65, 0.80)
    coarse = np.asarray(_density(channels("RES-NC", NUMUBAR, AR40), dict(channels("RES-NC", NUMUBAR, AR40).parameters), 1.0, eprime, 0.5))
    fine_channel = build_channel(tune, "RES-NC", NUMUBAR, AR40, accuracy=1e-4)
    fine = np.asarray(_density(fine_channel, dict(fine_channel.parameters), 1.0, eprime, 0.5))
    assert np.all(fine > 0) and np.allclose(coarse, fine, rtol=1e-4, atol=0.0), coarse / fine - 1


# ---------------------------------------------------------------- COH: Rein-Sehgal

def test_plane_integral_of_the_coherent_spectrum(channels):
    """COHXSec integrates the model's whole x, y rectangle, and the part of it with Q2 = 2 M_N E x y
    outside [2E(E'-p') - m^2, 2E(E'+p') - m^2] holds no lepton (E', cos). At 3 GeV the neutral current
    loses 7e-5 of the total that way (1.7% at 0.5 GeV, validation/spectra_nue_summary.json); the charged
    current with a muon 0.36% at 1 GeV on carbon (validation/g18_01a/spectra_summary.json)."""
    neutral = channels("COH-NC-PION", NUMUBAR, AR40)
    assert neutral.algorithm.startswith("genie::ReinSehgalCOHPiPXSec")
    sigma = float(neutral.sigma(dict(neutral.parameters), np.asarray([3.0]))[0])
    assert _plane(neutral, 3.0, 0.0, 200, 24) == pytest.approx(sigma, rel=5e-4)
    charged = channels("COH-CC-PION", NUMU, C12)
    sigma = float(charged.sigma(dict(charged.parameters), np.asarray([1.0]))[0])
    assert _plane(charged, 1.0, MUON, 200, 24) == pytest.approx(0.99649 * sigma, rel=5e-4)


def test_coherent_derivative_matches_finite_differences(channels):
    channel = channels("COH-CC-PION", NUMU, C12)
    base, eprime = dict(channel.parameters), np.asarray([0.60, 0.75, 0.85])

    def evaluate(values):
        return channel.spectrum(values, 1.0, eprime, np.full(3, 0.9))

    for key in ("COH-Ma", "COH-Ro", "COH-ReImAmpl"):
        name = next(k for k in base if k.endswith(key))
        tangent = _tangent(evaluate, base, name)
        finite = _central(evaluate, base, name, 1e-4 * abs(base[name]))
        assert np.all(tangent != 0) and np.allclose(tangent, finite, rtol=1e-6), (key, tangent, finite)


# ---------------------------------------------------------------- the interface

# ---------------------------------------------------------------- the small channels and the whole tune

_FREE_PROTON, _NUEBAR = 1000010010, -12
_SMALL = [("NUE-EL", NUMU, C12), ("IMD", NUMU, C12), ("IMD-ANH", _NUEBAR, C12), ("QEL-CC-CHARM", NUMU, C12),
          ("DFR-CC", NUMU, _FREE_PROTON), ("DFR-NC", NUMUBAR, _FREE_PROTON), ("DIS-CC-CHARM", NUMU, C12), ("QEL-CC-LAMBDA", NUMUBAR, C12)]


@pytest.mark.parametrize("generator, probe, target", _SMALL)
def test_small_channel_is_the_one_of_g18_02a(generator, probe, target, tune):
    """The same algorithm with the same value of every parameter, and the same nuclear state for the folded DIS-CC-CHARM:
    the spectrum checked in tests/test_spectra_g18_02a.py and tests/test_spectra_g18_10a_small.py."""
    other = resolve_tune("G18_02a_00_000")
    mine, theirs = build_channel(tune, generator, probe, target), build_channel(other, generator, probe, target)
    assert mine.algorithm == theirs.algorithm and dict(mine.parameters) == dict(theirs.parameters), generator
    assert (mine.spectrum is None) == (theirs.spectrum is None) and (mine.spectrum_bins is None) == (theirs.spectrum_bins is None)
    assert mine.spectrum is not None or mine.spectrum_bins is not None
    if generator == "DIS-CC-CHARM":                    # a fold: the nuclear state is shared as well
        mine, theirs = ([np.asarray(leaf) for one in fold_local_fgm.species(t, generator, target)[0].values() for leaf in one]
                        for t in (tune, other))
        assert all(np.array_equal(a, b) for a, b in zip(mine, theirs, strict=True))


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


def test_spectrum_is_zero_outside_the_lepton_plane(channels):
    for generator in ("RES-CC", "COH-CC-PION"):
        channel = channels(generator, NUMU, C12)
        values = np.asarray(channel.spectrum(dict(channel.parameters), 3.0, np.asarray([3.2, 3.0, 0.09, 1.3]),
                                             np.asarray([0.95, 0.95, 0.95, 1.5])))
        assert np.all(values == 0.0), generator

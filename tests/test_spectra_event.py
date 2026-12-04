"""GENIE's event convention for the folded spectra (docs/OBSERVABLES.md).

For resonance production and deep inelastic scattering on a nucleus GENIE moves the struck nucleon and then
samples W, Q2 for that one nuclear state, so every state gives one event whatever its cross section.
``Channel.spectrum`` follows that (models.event_fold): each interaction's density is divided by its integral
over the state's limits and multiplied by its spline. ``Channel.spectrum_raw`` keeps the plain state average,
the scanner's convention, which the other spectra files test.

- the event spectrum integrates to the channel's total over the lepton plane; the raw one does not;
- coarse lepton histograms of two GENIE event samples, bins stored in validation/event_convention_summary.json;
- pinned values of both conventions at the Sealock kinematics and for a neutrino;
- jax.jvp against central differences;
- the interface: spectrum_raw, TuneModel(..., convention=);
- nucleon-averaged QE on a nucleus: events normalised radius by radius (spectrum_bins against spectrum_bins_raw).

Run through the memory guard:
    scripts/memguard.py --limit-gb 6 --timeout 900 -- .venv/bin/python -m pytest tests/test_spectra_event.py -q -p no:warnings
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

ROOT = pathlib.Path(__file__).resolve().parents[1]
SUMMARY = json.loads((ROOT / "validation/event_convention_summary.json").read_text())
TUNES = {"gem21_11a": "GEM21_11a_00_000", "g18_10a": "G18_10a_02_11a"}
TARGETS = {"C12": 1000060120, "Ar40": 1000180400, "p": 1000010010}
ELECTRON, NUMU = 11, 14
ELECTRON_MASS, MUON_MASS = 0.0005109989461, 0.1056583745

_BUILT = {}


@pytest.fixture(scope="module")
def channels():
    def get(short, generator, probe, label):
        key = (short, generator, probe, label)
        if key not in _BUILT:
            _BUILT[key] = build_channel(resolve_tune(TUNES[short]), generator, probe, TARGETS[label])
        return _BUILT[key]
    yield get
    _BUILT.clear()
    jax.clear_caches()
    gc.collect()


@pytest.fixture(autouse=True)
def bounded_memory():
    """Drop compiled programs, and the built channels that hold them, whenever the process passes 3 GB;
    the next test rebuilds what it needs."""
    yield
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True, text=True).stdout
    if int(out.strip() or 0) / 1048576.0 > 3.0:
        _BUILT.clear()
        jax.clear_caches()
        gc.collect()


def _nodes(order):
    x, w = np.polynomial.legendre.leggauss(order)
    return (x + 1) / 2, w / 2


def _electron_grid(energy, e_edges, v_edges, order=4):
    """Gauss-Legendre nodes in (E', ln Q2) cells: E', cos, and the weight of dE' dcos at each node."""
    x, w = _nodes(order)
    e_edges, v_edges = np.asarray(e_edges), np.asarray(v_edges)
    ep = (e_edges[:-1, None] + np.diff(e_edges)[:, None] * x).ravel()
    wep = (np.diff(e_edges)[:, None] * w).ravel()
    v = (v_edges[:-1, None] + np.diff(v_edges)[:, None] * x).ravel()
    wv = (np.diff(v_edges)[:, None] * w).ravel()
    grid_e, grid_v = np.meshgrid(ep, v, indexing="ij")
    beam, k = np.sqrt(energy**2 - ELECTRON_MASS**2), np.sqrt(grid_e**2 - ELECTRON_MASS**2)
    q2 = np.exp(grid_v)
    cosine = (2 * energy * grid_e - 2 * ELECTRON_MASS**2 - q2) / (2 * beam * k)
    inside = np.abs(cosine) < 1
    weight = np.where(inside, wep[:, None] * wv[None, :] * q2 / (2 * beam * k), 0.0)
    return grid_e, np.where(inside, cosine, 0.0), weight, (len(e_edges) - 1, order, len(v_edges) - 1, order)


# ---------------------------------------------------------------- the plane integral is the total

def test_event_spectrum_integrates_to_the_total(channels):
    """RES-EM on carbon at 1.108 GeV: every nuclear state gives one event, so the lepton plane holds the whole
    spline rate. The raw state average holds 4% less: it weights a state by its cross section."""
    channel, energy = channels("gem21_11a", "RES-EM", ELECTRON, "C12"), 1.108
    pars = dict(channel.parameters)
    sigma = float(channel.sigma(pars, np.asarray([energy]))[0])
    e_edges = np.linspace(ELECTRON_MASS + 1e-9, energy - 1e-9, 7)
    eprime, cosine, weight, _ = _electron_grid(energy, e_edges, np.linspace(np.log(0.02), np.log(4 * energy**2), 4), order=3)
    event = float(np.sum(weight * np.asarray(channel.spectrum(pars, energy, eprime, cosine))))
    assert event == pytest.approx(sigma, rel=5e-3)                  # 162 points here; 512 in the summary, within 1e-3
    entry = SUMMARY["plane_integral_over_sigma"]["gem21_11a|RES-EM|11|C12|E=1.108|8x4"]
    assert entry["event_over_sigma"] == pytest.approx(1.0, abs=1e-3)
    assert SUMMARY["genie_samples"]["res_em"]["raw"]["sum_over_sigma"] < 0.97          # the same plane, in the sample's bins


def test_summary_plane_integrals_and_table():
    """The checks kept in the summary: every plane integral within 1e-3 of the total except where a share of
    the nuclear states has no phase space (recorded with it), and the table converged."""
    for key, entry in SUMMARY["plane_integral_over_sigma"].items():
        expected = entry.get("allowed_share", 1.0)
        assert entry["event_over_sigma"] == pytest.approx(expected, abs=entry.get("tolerance", 1e-3)), key
    for key, entry in SUMMARY["table_convergence"].items():
        assert all(value < 1e-3 for name, value in entry.items() if name.startswith("default over")), key


# ---------------------------------------------------------------- GENIE event samples

def test_genie_electron_sample(channels):
    """200000 RES-EM events of gevgen (GEM21_11a, e- on C12 at 1.108 GeV): the share of events in each bin of one
    E' slice, each interaction weighted to the library's share of the total (the sample's mix of resonances comes
    from a 12-knot spline). The event convention is within statistics; the summary has the whole plane."""
    sample = SUMMARY["genie_samples"]["res_em"]
    row = sample["test_slice"]
    channel, energy = channels("gem21_11a", "RES-EM", ELECTRON, "C12"), sample["energy"]
    pars = dict(channel.parameters)
    sigma = float(channel.sigma(pars, np.asarray([energy]))[0])
    eprime, cosine, weight, shape = _electron_grid(energy, row["e_edges"], row["lnq2_edges"])
    counts, errors = np.asarray(row["weighted_counts"]), np.asarray(row["errors"])
    chi2 = {}
    for name, function in (("event", channel.spectrum), ("raw", channel.spectrum_raw)):
        bins = (weight * np.asarray(function(pars, energy, eprime, cosine))).reshape(shape).sum(axis=(1, 3))[0]
        expected = sample["weighted_events"] * bins / sigma
        chi2[name] = float(np.sum(((counts - expected) / errors) ** 2))
    assert chi2["event"] < 3 * len(counts) and chi2["raw"] > 3 * chi2["event"]
    assert sample["composition_weighted"]["event"]["chi2"][0] < sample["composition_weighted"]["raw"]["chi2"][0] / 5


def test_genie_neutrino_sample(channels):
    """200000 RES-CC events of gevgen (G18_10a, numu on C12 at 1 GeV), two bins where the conventions differ by
    20%: the events follow the event convention."""
    sample = SUMMARY["genie_samples"]["res_cc"]
    cell = sample["test_bins"]
    channel, energy = channels("g18_10a", "RES-CC", NUMU, "C12"), sample["energy"]
    pars = dict(channel.parameters)
    sigma = float(channel.sigma(pars, np.asarray([energy]))[0])
    x, w = _nodes(4)
    e_edges, c_edges = np.asarray(cell["e_edges"]), np.asarray(cell["cos_edges"])
    ep = (e_edges[:-1, None] + np.diff(e_edges)[:, None] * x).ravel()
    wep = (np.diff(e_edges)[:, None] * w).ravel()
    cos = (c_edges[:-1, None] + np.diff(c_edges)[:, None] * x).ravel()
    wcos = (np.diff(c_edges)[:, None] * w).ravel()
    grid_e, grid_c = np.meshgrid(ep, cos, indexing="ij")
    counts = np.asarray(cell["counts"], float)
    ratio = {}
    for name, function in (("event", channel.spectrum), ("raw", channel.spectrum_raw)):
        density = np.asarray(function(pars, energy, grid_e, grid_c))
        bins = (density * wep[:, None] * wcos[None, :]).reshape(len(e_edges) - 1, 4, len(c_edges) - 1, 4).sum(axis=(1, 3))
        ratio[name] = counts / (sample["events"] * bins / sigma)
    assert np.all(np.abs(ratio["event"] - 1) < 0.06) and np.all(ratio["raw"] > 1.15)
    assert sample["event"]["chi2"][0] < sample["raw"]["chi2"][0] / 20


# ---------------------------------------------------------------- pinned values

@pytest.mark.parametrize("key", sorted(SUMMARY["pins"]))
def test_pinned_values(key, channels):
    """Both conventions at a few lepton points (the Sealock kinematics for electrons), as recorded with the checks."""
    pin = SUMMARY["pins"][key]
    short, generator, probe, label = key.split("|")
    channel = channels(short, generator, int(probe), label)
    pars, eprime = dict(channel.parameters), np.asarray(pin["eprime"])
    cosine = np.full_like(eprime, pin["cosine"])
    event = np.asarray(channel.spectrum(pars, pin["energy"], eprime, cosine))
    raw = np.asarray(channel.spectrum_raw(pars, pin["energy"], eprime, cosine))
    assert np.allclose(event, pin["event"], rtol=1e-6, atol=0) and np.allclose(raw, pin["raw"], rtol=1e-6, atol=0)
    live = raw > 0
    assert np.all(event[~live] == 0) and np.any(np.abs(event[live] / raw[live] - 1) > 0.01)


# ---------------------------------------------------------------- derivatives

@pytest.mark.parametrize("short, generator, probe, energy, cosine, eprime, keys", [
    ("gem21_11a", "RES-EM", ELECTRON, 1.108, 0.7934, (0.55, 0.70), ("Wcut=1.68", "MaxNWidthForN2Res", "RES-Mv")),
])
def test_jvp_against_finite_differences(short, generator, probe, energy, cosine, eprime, keys, channels):
    """The table of state integrals is rebuilt from the parameters inside the call: nothing is frozen. The summary
    has the neutrino and DIS channels (one parameter per process: each derivative of a weak fold holds about 2 GB).
    Wcut is moved off its nominal 1.7 GeV, the pole of two resonances, where the event spectrum has a kink in Wcut
    and the derivative is one-sided (as at 1.713 GeV, the Delta's normalisation cap)."""
    channel = channels(short, generator, probe, "C12")
    base, eprime = dict(channel.parameters), np.asarray(eprime)

    def evaluate(values):
        return channel.spectrum(values, energy, eprime, np.full_like(eprime, cosine))

    for key in keys:
        key, _, moved = key.partition("=")
        name = next(k for k in base if k == key or k.endswith(":" + key))
        assert name in channel.differentiable
        value = float(moved) if moved else float(base[name])
        step = 1e-4 * abs(value)
        tangent = np.asarray(jax.jvp(lambda v: evaluate({**base, name: v}), (value,), (1.0,))[1])
        finite = (np.asarray(evaluate({**base, name: value + step})) - np.asarray(evaluate({**base, name: value - step}))) / (2 * step)
        scale = max(np.abs(tangent).max(), np.abs(finite).max())
        assert scale > 0 and np.abs(tangent - finite).max() < 2e-5 * scale, (name, tangent, finite)


# ---------------------------------------------------------------- interface

def test_conventions_of_the_tune_model(channels):
    tune = resolve_tune(TUNES["gem21_11a"])
    model = build_tune(tune, ELECTRON, TARGETS["C12"], generators=("RES-EM", "MEC-EM"))
    channel = model.channels["RES-EM"]
    energy, eprime, cosine = 1.108, np.asarray([0.55, 0.70]), np.full(2, 0.7934)
    pars = dict(channel.parameters)
    event = model.spectrum(energy=energy, eprime=eprime, cosine=cosine)
    raw = model.spectrum(energy=energy, eprime=eprime, cosine=cosine, convention="raw")
    assert np.array_equal(np.asarray(event["RES-EM"]), np.asarray(channel.spectrum(pars, energy, eprime, cosine)))
    assert np.array_equal(np.asarray(raw["RES-EM"]), np.asarray(channel.spectrum_raw(pars, energy, eprime, cosine)))
    assert not np.allclose(np.asarray(event["RES-EM"]), np.asarray(raw["RES-EM"]), rtol=5e-3)
    # a channel whose events are its point density has one spectrum, whatever the convention
    assert model.channels["MEC-EM"].spectrum_raw is None and np.array_equal(np.asarray(event["MEC-EM"]), np.asarray(raw["MEC-EM"]))
    bins = {name: model.spectrum_bins(energy=energy, eprime_edges=[0.5, 0.6], cosine_edges=[0.75, 0.8], order=2, convention=name)
            for name in ("event", "raw")}
    assert float(bins["event"]["RES-EM"][0, 0]) != float(bins["raw"]["RES-EM"][0, 0]) > 0
    scale = next(key for key in channel.parameters if key.endswith("RES-EM-XSecScale"))
    tangent = {name: np.asarray(model.spectrum_jvp({scale: 1.0}, energy=energy, eprime=eprime, cosine=cosine, convention=name))
               for name in ("event", "raw")}
    assert np.allclose(tangent["event"] * pars[scale], np.asarray(event["RES-EM"]), rtol=1e-10)
    assert np.allclose(tangent["raw"] * pars[scale], np.asarray(raw["RES-EM"]), rtol=1e-10)
    with pytest.raises(ValueError, match="convention"):
        model.spectrum(energy=energy, eprime=eprime, cosine=cosine, convention="scanner")
    del model
    jax.clear_caches()
    gc.collect()


def test_free_nucleon_has_one_convention(channels):
    """On a nucleon at rest there is one state: the spectrum is the density times its Jacobian in both."""
    channel = channels("gem21_11a", "RES-EM", ELECTRON, "p")
    assert channel.spectrum is not None and channel.spectrum_raw is None
    with pytest.raises(Unsupported):
        build_tune(resolve_tune(TUNES["gem21_11a"]), ELECTRON, TARGETS["p"], generators=("QEL-EM",)).spectrum(
            energy=1.0, eprime=[0.9], cosine=[0.8], convention="raw")


# Nieves QE on C12 at 0.8 GeV, backward muons (cos -1..0, p 0.15..0.7 GeV): event over raw, bin by bin
# (out/neutrino-observables/qe_radius_check.py, from the integral's radial slices directly)
QE_EVENT_OVER_RAW = [1.0562, 1.0339, 1.0141, 1.0024, 1.0025, 1.0212, 1.0589]


def test_qe_event_convention_by_radius(channels):
    """QELEventGenerator keeps the vertex radius it was given and rethrows only the nucleon momentum and the lepton
    angles, so in GENIE's events each radius's spectrum enters normalised: spectrum_bins is sigma x sum_r w_r bin_r /
    sigma_r, spectrum_bins_raw the plain average sum_r w_r bin_r. Both tile sigma; their ratio is pinned; the tune
    model's raw convention takes the plain one."""
    from genie_diff_scanner.tunes.api import TuneModel
    channel = channels("g18_10a", "QEL-CC", NUMU, "C12")
    values = dict(channel.parameters)
    edges = np.sqrt(np.array([0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.7]) ** 2 + MUON_MASS ** 2)
    event = np.asarray(channel.spectrum_bins(values, 0.8, edges, np.array([-1.0, 0.0]))).ravel()
    raw = np.asarray(channel.spectrum_bins_raw(values, 0.8, edges, np.array([-1.0, 0.0]))).ravel()
    assert np.allclose(event / raw, QE_EVENT_OVER_RAW, atol=2e-4)
    e_edges, c_edges = np.linspace(MUON_MASS + 1e-6, 0.802, 9), np.linspace(-1.0, 1.0, 6)
    sigma = float(np.asarray(channel.sigma(values, np.array([0.8])))[0])
    for bins in (channel.spectrum_bins, channel.spectrum_bins_raw):
        assert float(np.asarray(bins(values, 0.8, e_edges, c_edges)).sum()) == pytest.approx(sigma, rel=1e-6)
    model = TuneModel(None, NUMU, TARGETS["C12"], {"QEL-CC": channel})
    plain = model.spectrum_bins(None, 0.8, edges, np.array([-1.0, 0.0]), convention="raw")["QEL-CC"]
    assert np.allclose(np.asarray(plain).ravel(), raw, rtol=1e-12)


def test_qe_event_bins_derivative(channels):
    """jax.jvp of the QE event bins (a ratio of radial terms) against central differences in QEL-Ma."""
    import jax.numpy as jnp
    channel = channels("g18_10a", "QEL-CC", NUMU, "C12")
    assert "QEL-Ma" in channel.differentiable
    values = dict(channel.parameters)
    edges = np.sqrt(np.array([0.3, 0.4, 0.6]) ** 2 + MUON_MASS ** 2)
    cosines = np.array([0.5, 0.9])

    def bins(ma):
        return jnp.ravel(channel.spectrum_bins({**values, "QEL-Ma": ma}, 0.9, edges, cosines))

    _, tangent = jax.jvp(bins, (jnp.asarray(values["QEL-Ma"]),), (jnp.asarray(1.0),))
    h = 1e-4
    central = (np.asarray(bins(values["QEL-Ma"] + h)) - np.asarray(bins(values["QEL-Ma"] - h))) / (2 * h)
    assert np.allclose(np.asarray(tangent), central, rtol=1e-5, atol=1e-8 * np.max(np.abs(central)))

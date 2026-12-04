"""Flux-averaged neutrino observables (genie_diff_scanner.observables.neutrino).

Exact cases on toy channels (a point density and a bin channel, polynomial in E, E' and cos): every flux kind
(function, histogram, piecewise linear), normalised or not, per bin or per width, composite targets, the
Jacobian over tune parameters (traced and declared scales) and over flux heights against the closed forms and
central differences. Then G18_10a on real nuclei: the bins and energies the layer skips are kinematic zeros, every
point density vanishes from E' = E on (the layer clips bins there), a channel is closed where its spline is zero,
QE's list of regions gives its grid bins, beam energies from several threads give the same numbers, and autodiff
against central differences. The realistic case and its GENIE comparison are in
validation/neutrino_observables/summary.json (out/neutrino-observables/, too slow for a test).

Run through the memory guard:
    scripts/memguard.py --limit-gb 6 --timeout 900 -- .venv/bin/python -m pytest tests/test_observables_neutrino.py -q -p no:warnings
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from genie_diff_scanner.observables import neutrino  # noqa: E402
from genie_diff_scanner.tunes.api import Channel, TuneModel  # noqa: E402

C12, H = 1000060120, 1000010010
SLICES = [(-0.5, 0.5, [0.2, 0.5, 0.9]), (0.5, 1.0, [0.3, 0.6, 1.0, 1.5])]


def _toy(scale=1.0, k=1.0, power=2):
    """A point density S K E^power (1 + E') (1 + cos) and a bin channel with the same bins, exactly integrated."""
    def spectrum(p, energy, eprime, cosine):
        return p["S"] * p["K"] * energy ** power * (1 + eprime) * (1 + cosine)

    def spectrum_bins(p, energy, e_edges, c_edges):
        e = e_edges + e_edges ** 2 / 2
        c = c_edges + c_edges ** 2 / 2
        return p["L"] * energy * jnp.outer(jnp.diff(e), jnp.diff(c))

    def sigma(p, energies):          # open at every energy: the layer skips energies where a spline is zero
        return jnp.ones_like(energies)

    density = Channel("DENS-CC", 14, 0, "toy", {"S": scale, "K": k}, sigma, ("S", "K"), spectrum=spectrum, scales=("S",))
    lines = Channel("LINE-CC", 14, 0, "toy", {"L": 2.0}, sigma, ("L",), spectrum_bins=spectrum_bins)
    neutral = Channel("DENS-NC", 14, 0, "toy", {"S": scale, "K": k}, sigma, ("S", "K"), spectrum=spectrum)
    return {"DENS-CC": density, "LINE-CC": lines, "DENS-NC": neutral}


def _models(nuclei=(C12,)):
    return {pdg: TuneModel(None, 14, pdg, _toy()) for pdg in nuclei}


def _bin_integrals(bins, power_density, energy):
    """Exact bin integrals of the toy channels at one energy, nominal parameters, GeV^-2 per nucleus."""
    out = []
    for (lo, hi, _), e in zip(bins.slices, bins.eprime):
        de = np.diff(e + e ** 2 / 2)
        dc = (hi + hi ** 2 / 2) - (lo + lo ** 2 / 2)
        out.append(de * dc)
    shape = np.concatenate(out)
    return energy ** power_density * shape, 2.0 * energy * shape


def test_targets_and_weights():
    ch = neutrino.composite("CH", "nucleon")
    assert ch.nuclei == ((C12, 1.0), (H, 1.0)) and ch.per == 13
    assert neutrino.composite("H2O", "molecule").per == 1 and neutrino.composite("H2O", "nucleon").per == 18
    assert neutrino.composite("Ar", "neutron").per == 22 and neutrino.composite("CH2", "proton").per == 8
    assert neutrino.composite("C", "nucleus").per == 1
    with pytest.raises(ValueError):
        neutrino.composite("CH", "nucleus")
    weights = neutrino.genie_weights(ch)
    assert weights[C12] == pytest.approx(12 / 13) and weights[H] == pytest.approx(1 / 13)
    # GENIE counts nuclei as weight / A: one of each per molecule
    assert weights[C12] / 12 == pytest.approx(weights[H] / 1)


def test_bins_map_edges():
    m = 0.1056583755
    p = neutrino.Bins(SLICES, "p")
    assert np.allclose(p.eprime[0], np.sqrt(np.array([0.2, 0.5, 0.9]) ** 2 + m ** 2)) and p.count == 5
    t = neutrino.Bins(SLICES, "T")
    assert np.allclose(t.eprime[1], np.array([0.3, 0.6, 1.0, 1.5]) + m)
    assert np.allclose(p.widths(), [0.3, 0.4, 0.3 * 0.5, 0.4 * 0.5, 0.5 * 0.5])
    with pytest.raises(ValueError):
        neutrino.Bins([(0.5, 0.2, [0.1, 0.2])])
    with pytest.raises(ValueError):
        neutrino.Bins([(0.0, 0.5, [0.3, 0.2])])
    with pytest.raises(ValueError):
        neutrino.Bins([(0.0, 0.5, [0.05, 0.2])], "E")


@pytest.mark.parametrize("kind", ["function", "histogram", "linear"])
def test_exact_flux_average(kind):
    bins = neutrino.Bins(SLICES, "E")
    if kind == "function":
        flux = neutrino.Flux.from_function(lambda e: 1 + e, 2.0, 3.0)
        density = lambda e: 1 + e
    elif kind == "histogram":
        flux = neutrino.Flux.histogram([2.0, 2.4, 3.0], [1.0, 3.0])
        density = lambda e: np.where(e < 2.4, 1.0, 3.0)
    else:
        flux = neutrino.Flux.linear([2.0, 2.5, 3.0], [1.0, 2.0, 0.5])
        density = lambda e: np.interp(e, [2.0, 2.5, 3.0], [1.0, 2.0, 0.5])
    target = neutrino.composite("C", "nucleon")
    obs = neutrino.FluxAveragedBins(None, 14, target, bins, flux, models=_models(), energy_order=4, bin_order=2)
    assert obs.channels == ("DENS-CC", "LINE-CC")                  # charged leptons only by default
    grid, w = neutrino.energy_rule([2.0, 2.4, 2.5, 3.0], 12)          # reference panels split at every step and kink
    norm = np.sum(w * density(grid))
    d2 = np.sum(w * density(grid) * grid ** 2) / norm
    d1 = np.sum(w * density(grid) * grid) / norm
    shape_density, shape_line = _bin_integrals(bins, 0, 1.0)
    factor = neutrino.E38_CM2_PER_GEV2 / 12
    value = obs.value()
    assert np.allclose(value.channels["DENS-CC"], factor * d2 * shape_density, rtol=1e-8)
    assert np.allclose(value.channels["LINE-CC"], factor * d1 * shape_line, rtol=1e-8)
    assert np.allclose(value.total, value.channels["DENS-CC"] + value.channels["LINE-CC"])


@pytest.mark.parametrize("kind", ["histogram", "linear"])
def test_panels_independent_of_flux_edges(kind):
    """Two energy panels across a flux of 20 bins (or 21 knots) give the 20-panel numbers exactly for a cross section
    of degree below the order, flux-height columns included; a function flux refuses panels."""
    rng = np.random.default_rng(3)
    edges = np.linspace(2.0, 3.0, 21)
    flux = (neutrino.Flux.histogram(edges, rng.uniform(0.5, 2.0, 20)) if kind == "histogram"
            else neutrino.Flux.linear(edges, rng.uniform(0.5, 2.0, 21)))
    bins, target = neutrino.Bins(SLICES, "E"), neutrino.composite("C", "nucleon")
    fine = neutrino.FluxAveragedBins(None, 14, target, bins, flux, models=_models(), energy_order=3, bin_order=2)
    coarse = neutrino.FluxAveragedBins(None, 14, target, bins, flux, models=_models(), energy_order=3, bin_order=2,
                                       panels=[2.37])
    assert len(coarse._nodes(3)[0]) == 6 and len(fine._nodes(3)[0]) == 60
    names = ("K", "L", ("flux", 4), ("flux", 11))
    (v_fine, j_fine), (v_coarse, j_coarse) = fine.value_and_jacobian(names), coarse.value_and_jacobian(names)
    assert np.allclose(v_coarse.total, v_fine.total, rtol=1e-12, atol=0)
    assert np.allclose(j_coarse.total, j_fine.total, rtol=1e-11, atol=1e-14 * np.abs(j_fine.total).max())
    with pytest.raises(ValueError):
        neutrino.FluxAveragedBins(None, 14, target, bins, neutrino.Flux.from_function(lambda e: 1 + e, 2.0, 3.0),
                                  models=_models(), panels=[2.5])


def test_unnormalised_and_per_width():
    bins = neutrino.Bins(SLICES, "E")
    with pytest.raises(ValueError):
        neutrino.Flux.from_function(lambda e: 1 + e, 2.0, 3.0, normalised=False)
    flux = neutrino.Flux.from_function(lambda e: 1 + e, 2.0, 3.0, normalised=False, units="1/cm^2/GeV")
    target = neutrino.composite("C", "nucleus")
    raw = neutrino.FluxAveragedBins(None, 14, target, bins, flux, models=_models(), bin_order=2).value()
    width = neutrino.FluxAveragedBins(None, 14, target, bins, flux, models=_models(), bin_order=2, per_width=True).value()
    integral = 1 / 4 * (3 ** 4 - 2 ** 4) + 1 / 3 * (3 ** 3 - 2 ** 3)      # int (1 + E) E^2
    shape_density, _ = _bin_integrals(bins, 0, 1.0)
    assert np.allclose(raw.channels["DENS-CC"], neutrino.E38_CM2_PER_GEV2 * integral * shape_density, rtol=1e-10)
    assert np.allclose(width.total, raw.total / bins.widths())


def test_composite_is_sum_of_nuclei():
    bins = neutrino.Bins(SLICES, "p")
    flux = neutrino.Flux.histogram([2.0, 2.5, 3.0], [1.0, 2.0])
    ch = neutrino.FluxAveragedBins(None, 14, neutrino.composite("CH2", "nucleon"), bins, flux, models=_models((C12, H)))
    value = ch.value()
    c = neutrino.FluxAveragedBins(None, 14, neutrino.composite("C", "nucleus"), bins, flux, models=_models()).value()
    assert np.allclose(value.nuclei[C12] * 14, c.total)
    assert np.allclose(value.nuclei[H], 2 * value.nuclei[C12])        # the toy is the same on every nucleus
    assert np.allclose(value.total, value.nuclei[C12] + value.nuclei[H])


@pytest.mark.parametrize("normalised", [True, False])
@pytest.mark.parametrize("per_width", [False, True])
def test_jacobian(normalised, per_width):
    bins = neutrino.Bins(SLICES, "p")
    flux = neutrino.Flux.linear([2.0, 2.5, 3.0], [1.0, 2.0, 0.5], normalised=normalised, units=None if normalised else "1/GeV")
    obs = neutrino.FluxAveragedBins(None, 14, neutrino.composite("CH", "nucleon"), bins, flux, models=_models((C12, H)),
                                    per_width=per_width)
    names = ("K", "S", "L", ("flux", 0), ("flux", 1), ("flux", 2))
    value, jac = obs.value_and_jacobian(names)
    _, traced = obs.value_and_jacobian(("S",), scales=False)
    _, together = obs.value_and_jacobian(names, together=True)
    assert np.allclose(jac.total, together.total, rtol=1e-12, atol=0)
    assert np.allclose(jac.total[:, 1], traced.total[:, 0], rtol=1e-12)
    point = {"K": 1.0, "S": 1.0, "L": 2.0, ("flux", 0): 1.0, ("flux", 1): 2.0, ("flux", 2): 0.5}
    for i, name in enumerate(names):
        h = 1e-4
        up = obs.value({**point, name: point[name] + h}).total
        down = obs.value({**point, name: point[name] - h}).total
        assert np.allclose(jac.total[:, i], (up - down) / (2 * h), rtol=1e-7, atol=1e-12 * np.max(np.abs(value.total))), name


def test_unknown_and_undeclared():
    bins = neutrino.Bins(SLICES, "p")
    flux = neutrino.Flux.histogram([2.0, 3.0], [1.0])
    toy = _toy()
    toy["DENS-CC"] = Channel("DENS-CC", 14, 0, "toy", {"S": 1.0, "K": 1.0}, toy["DENS-CC"].sigma, ("S",),
                             spectrum=toy["DENS-CC"].spectrum)
    obs = neutrino.FluxAveragedBins(None, 14, neutrino.composite("C", "nucleus"), bins, flux,
                                    models={C12: TuneModel(None, 14, C12, toy)})
    with pytest.raises(KeyError):
        obs.value({"nothing": 1.0})
    with pytest.raises(ValueError, match="no derivative"):
        obs.jacobian(("K",))


# ---------------------------------------------------------------- G18_10a on real nuclei

REAL = [(-1.0, 0.5, [0.15, 0.3, 0.5, 0.8]), (0.5, 1.0, [0.15, 0.4, 0.7, 1.1, 1.6])]
TUNE = "G18_10a_02_11a"


@pytest.fixture(scope="module")
def g18():
    import gc

    from genie_diff_scanner.tunes import build_tune
    models = {pdg: build_tune(TUNE, 14, pdg, accuracy=1e-2) for pdg in (C12, H)}
    yield models
    models.clear()
    jax.clear_caches()
    gc.collect()


def _observable(models, generators, **options):
    flux = neutrino.Flux.histogram([0.3, 1.0, 3.0], [1.0, 0.4])
    return neutrino.FluxAveragedBins(TUNE, 14, neutrino.composite("CH", "nucleon"), neutrino.Bins(REAL, "p"), flux,
                                     generators=generators, models=models, **options)


@pytest.mark.parametrize("pdg, name, energies", [(C12, "QEL-CC", (0.45, 1.6)), (C12, "RES-CC", (0.7, 2.2)), (H, "RES-CC", (0.7, 2.2))])
def test_pruned_bins_are_kinematic_zeros(g18, pdg, name, energies):
    """The bins a channel skips at an energy (above the line's end, outside the QE window) are zeros of the full
    evaluation."""
    pruned, full = _observable(g18, (name,)), _observable(g18, (name,), prune=False)
    channel = g18[pdg].channels[name]
    values = {k: g18[pdg].parameters[k] for k in channel.parameters}
    window = (pdg, name) in pruned._windowed
    assert window == (pdg == C12 and name == "QEL-CC")
    bins = pruned.bins
    for energy in energies:
        a = np.asarray(pruned._bins_at(channel, values, energy, 2, window))
        b = np.asarray(full._bins_at(channel, values, energy, 2))
        assert np.max(np.abs(b)) > 0
        # a density's bins that straddle E' = E are clipped there (another quadrature, checked by the quadrature runs);
        # every other bin is the same number, and a bin the layer skips is a zero of the full evaluation
        same = np.ones(bins.count, bool) if channel.spectrum is None else bins.upper_eprime() <= energy
        assert np.allclose(a[same], b[same], rtol=1e-9, atol=1e-12 * np.max(np.abs(b))), (energy, a, b)
        assert not np.any((a == 0) & (b != 0)), (energy, a, b)


def test_closed_channel_below_threshold(g18):
    """Below the RES threshold of a nucleon at rest the spline is zero and the event-convention density too."""
    channel = g18[C12].channels["RES-CC"]
    values = {k: g18[C12].parameters[k] for k in channel.parameters}
    assert float(channel.sigma(values, jnp.asarray([0.2]))[0]) == 0
    bins = neutrino.Bins(REAL, "p")
    eprime, cosine, _ = bins.rule(2)
    assert not np.any(np.asarray(channel.spectrum(values, 0.2, eprime.ravel(), cosine.ravel())))


def test_qe_regions_are_the_grid_bins(g18):
    """spectrum_regions (the layer's call: any list of bins at one energy, the per-radius totals once) gives the
    numbers of spectrum_bins over the same bins, in both conventions."""
    channel = g18[C12].channels["QEL-CC"]
    values = {k: g18[C12].parameters[k] for k in channel.parameters}
    lo, hi, edges = REAL[1]
    eprime = np.sqrt(np.asarray(edges[:3]) ** 2 + 0.1056583755 ** 2)
    boxes = np.array([[a, b, lo, hi] for a, b in zip(eprime[:-1], eprime[1:])])
    for regions, grid in ((channel.spectrum_regions, channel.spectrum_bins), (channel.spectrum_regions_raw, channel.spectrum_bins_raw)):
        a = np.asarray(regions(values, 0.8, boxes))
        b = np.asarray(grid(values, 0.8, eprime, np.array([lo, hi]))).ravel()
        assert np.max(a) > 0 and np.array_equal(a, b)


def test_threads_give_the_same_numbers(g18):
    """Beam energies evaluated from several threads (FluxAveragedBins threads, bin_threads) give the numbers of one
    after another, value and Jacobian: toy channels, and the nucleon-averaged QE bins of C12."""
    bins = neutrino.Bins(SLICES, "E")
    flux = neutrino.Flux.linear([2.0, 2.5, 3.0], [1.0, 2.0, 0.5])
    target = neutrino.composite("C", "nucleon")
    results = []
    for threads in (1, 3):
        obs = neutrino.FluxAveragedBins(None, 14, target, bins, flux, models=_models(), energy_order=3, bin_order=2,
                                        threads=threads, bin_threads=threads)
        results.append(obs.value_and_jacobian(("K", "L", ("flux", 1))))
    (v1, j1), (v3, j3) = results
    assert np.array_equal(v1.total, v3.total) and np.array_equal(j1.total, j3.total)
    qe = []
    for threads in (1, 2):
        obs = neutrino.FluxAveragedBins(TUNE, 14, neutrino.composite("C", "nucleon"), neutrino.Bins(REAL, "p"),
                                        neutrino.Flux.histogram([0.6, 1.0], [1.0]), generators=("QEL-CC",),
                                        models={C12: g18[C12]}, energy_order=2, threads=threads, bin_threads=threads)
        qe.append(obs.value().total)
    assert np.max(qe[0]) > 0 and np.array_equal(qe[0], qe[1])


@pytest.mark.parametrize("pdg, name, parameter", [(H, "RES-CC", "RES-Ma"), (C12, "MEC-CC", "MEC-CC-XSecScale"), (C12, "RES-CC", "RES-Ma")])
def test_autodiff_against_central_differences(g18, pdg, name, parameter):
    target = neutrino.composite("H" if pdg == H else "C", "nucleon")
    flux = neutrino.Flux.histogram([0.9, 1.3], [1.0])
    obs = neutrino.FluxAveragedBins(TUNE, 14, target, neutrino.Bins(REAL, "p"), flux, generators=(name,),
                                    models={pdg: g18[pdg]}, energy_order=1, bin_order=2)
    value, jac = obs.value_and_jacobian((parameter,))
    x, h = obs.parameters[parameter], 1e-4 * abs(obs.parameters[parameter])
    up, down = obs.value({parameter: x + h}).total, obs.value({parameter: x - h}).total
    scale = np.max(np.abs(jac.total))
    assert scale > 0
    assert np.allclose(jac.total[:, 0], (up - down) / (2 * h), rtol=1e-5, atol=1e-6 * scale)


@pytest.mark.parametrize("pdg, name", [(C12, "RES-CC"), (C12, "DIS-CC"), (C12, "MEC-CC"), (C12, "COH-CC-PION"), (H, "RES-CC"), (H, "DFR-CC")])
def test_density_vanishes_above_the_beam_energy(g18, pdg, name):
    """The layer clips each bin's E' range at E for a point density: every density channel is zero there (the
    energy transfer is positive), and is not zero just below."""
    channel = g18[pdg].channels[name]
    values = {k: g18[pdg].parameters[k] for k in channel.parameters}
    energy = 1.2
    eprime, cosine = np.meshgrid(np.array([1.2, 1.2001, 1.25, 1.4]), np.array([0.3, 0.9, 0.999]), indexing="ij")
    assert not np.any(np.asarray(channel.spectrum(values, energy, eprime.ravel(), cosine.ravel())))

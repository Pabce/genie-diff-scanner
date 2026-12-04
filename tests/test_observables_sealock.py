"""The electron point observable (genie_diff_scanner.observables.lepton) on the Sealock C12 kinematics, GEM21_11a.

- units and normalisation: nb/(sr GeV) per nucleus is the tune's d2sigma/dE' dcos times GEV2_TO_NB / (2 pi);
  per nucleon is that over A;
- pinned predictions at a few of the 250 points, both conventions, with the channel breakdown
  (validation/sealock/observable_summary.json; the measured values are not stored there);
- the Jacobian: one pass per parameter against all together, against the directional derivative, and against
  central differences;
- a parameter without a declared derivative raises; an unknown one raises;
- the grouped fold of accuracy 1e-2 against the full rule, its window of W panels, and its error when the
  window is too small;
- the summary's regression against the older C12 path and its quadrature check stay inside their bounds.

Run through the memory guard:
    scripts/memguard.py --limit-gb 6 --timeout 900 -- .venv/bin/python -m pytest tests/test_observables_sealock.py -q -p no:warnings
"""
import gc
import json
import pathlib

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from genie_diff_scanner.models.tensor_em import GEV2_TO_NB  # noqa: E402
from genie_diff_scanner.observables import lepton  # noqa: E402
from genie_diff_scanner.tunes import build_tune  # noqa: E402
from genie_diff_scanner.tunes.channels import res_berger_sehgal_em  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
SUMMARY = json.loads((ROOT / "validation/sealock/observable_summary.json").read_text())
TUNE, ELECTRON, C12 = "GEM21_11a_00_000", 11, 1000060120
PINS = SUMMARY["pins"]
ACCURACY = SUMMARY["working_accuracy"]


def _points():
    return lepton.Points.from_energy_transfer(PINS["energy"], PINS["theta_degrees"], PINS["omega"])


@pytest.fixture(scope="module")
def observables():
    built = {}

    def get(convention):
        if convention not in built:
            built[convention] = lepton.PointSpectrum(TUNE, ELECTRON, lepton.Target.nucleus(C12), _points(),
                                                     convention=convention, accuracy=ACCURACY)
        return built[convention]
    yield get
    built.clear()
    jax.clear_caches()
    gc.collect()


def test_points_and_target():
    points = lepton.Points.from_energy_transfer([0.961, 1.501], 37.5, [0.2, 0.5])
    assert np.allclose(points.eprime, [0.761, 1.001]) and np.allclose(points.cosine, np.cos(np.radians(37.5)))
    assert lepton.Target.nucleus(C12) == lepton.Target(((C12, 1.0),), 1.0, "nucleus")
    assert lepton.Target.per_nucleon(C12).per == 12.0
    assert lepton.NB_PER_SR_GEV == pytest.approx(GEV2_TO_NB / (2 * np.pi), rel=1e-15)


@pytest.mark.parametrize("convention", ["event", "raw"])
def test_pinned_predictions(convention, observables):
    """The prediction at eight of the 250 points, channel by channel, as recorded with the checks."""
    prediction = observables(convention).value()
    pin = PINS[convention]
    assert set(prediction.channels) == {"QEL-EM", "MEC-EM", "RES-EM", "DIS-EM"}
    for name, values in prediction.channels.items():
        assert np.allclose(values, pin[name], rtol=1e-6, atol=1e-9 * np.max(pin["total"])), name
    assert np.allclose(prediction.total, pin["total"], rtol=1e-6)
    assert np.allclose(prediction.total, sum(prediction.channels.values()), rtol=1e-13)


def test_units_and_normalisation(observables):
    """The observable is the tune's point density times GEV2_TO_NB / (2 pi), per nucleus; per nucleon is that over 12."""
    points = _points()
    keep = np.flatnonzero(np.asarray(points.energy) == points.energy[0])[:2]
    model = build_tune(TUNE, ELECTRON, C12, generators=("QEL-EM", "MEC-EM"), accuracy=ACCURACY)
    density = model.spectrum(energy=points.energy[0], eprime=points.eprime[keep], cosine=points.cosine[keep])
    subset = lepton.Points(points.energy[keep], points.cosine[keep], points.eprime[keep])
    per_nucleus = lepton.PointSpectrum(TUNE, ELECTRON, lepton.Target.nucleus(C12), subset, generators=("QEL-EM", "MEC-EM"),
                                       accuracy=ACCURACY).value()
    per_nucleon = lepton.PointSpectrum(TUNE, ELECTRON, lepton.Target.per_nucleon(C12), subset, generators=("QEL-EM", "MEC-EM"),
                                       accuracy=ACCURACY).value()
    for name in ("QEL-EM", "MEC-EM"):
        assert np.allclose(per_nucleus.channels[name], np.asarray(density[name]) * GEV2_TO_NB / (2 * np.pi), rtol=1e-13)
    assert np.allclose(per_nucleon.total * 12.0, per_nucleus.total, rtol=1e-13)
    assert np.allclose(per_nucleus.total, np.asarray(PINS["event"]["QEL-EM"])[keep] + np.asarray(PINS["event"]["MEC-EM"])[keep], rtol=1e-6)


def test_jacobian(observables):
    """One pass per parameter, all in one pass, the directional derivative and central differences agree; the
    scale of a channel is that channel."""
    observable = observables("event")
    names = ("RES-Mv", "Wcut", "MEC-EM-XSecScale")
    one_by_one = observable.jacobian(names)
    together = observable.jacobian(names, together=True)
    assert one_by_one.names == names and one_by_one.total.shape == (len(PINS["energy"]), 3)
    assert np.allclose(one_by_one.total, together.total, rtol=1e-10, atol=1e-12 * np.abs(together.total).max())
    for name in observable.channels:
        assert np.allclose(one_by_one.channels[name], together.channels[name], rtol=1e-10, atol=1e-12 * np.abs(together.total).max())
    prediction = observable.value()
    # the scale of MEC is MEC; RES-Mv reaches RES only; Wcut reaches RES and DIS and nothing else
    assert np.allclose(together.channels["MEC-EM"][:, 2] * observable.parameters["MEC-EM-XSecScale"], prediction.channels["MEC-EM"], rtol=1e-12)
    assert np.all(together.channels["QEL-EM"] == 0) and np.all(together.channels["DIS-EM"][:, 0] == 0)
    assert np.any(together.channels["RES-EM"][:, 1] != 0) and np.any(together.channels["DIS-EM"][:, 1] != 0)
    tangent = observable.jvp({"RES-Mv": 0.3, "Wcut": -2.0})
    assert np.allclose(tangent.total, 0.3 * together.total[:, 0] - 2.0 * together.total[:, 1], rtol=1e-10)
    assert np.allclose(tangent.channels["DIS-EM"], -2.0 * together.channels["DIS-EM"][:, 1], rtol=1e-10)
    # a Jacobian comes with its value; the declared scales of the four channels are what differentiation gives
    value, _ = observable.value_and_jacobian(names, together=True)
    assert np.allclose(value.total, prediction.total, rtol=1e-13)
    overall = ("QEL-EM-XSecScale", "MEC-EM-XSecScale", "RES-EM-XSecScale", "DIS-EM-XSecScale")
    declared = observable.jacobian(overall, together=True)
    differentiated = observable.jacobian(overall, together=True, scales=False)
    assert np.allclose(declared.total, differentiated.total, rtol=1e-10, atol=1e-12 * np.abs(declared.total).max())
    for column, name in enumerate(overall):
        channel = name[:-len("-XSecScale")]
        assert np.allclose(declared.channels[channel][:, column] * observable.parameters[name], prediction.channels[channel], rtol=1e-12)
    # central differences in RES-Mv
    value, step = observable.parameters["RES-Mv"], 1e-5 * observable.parameters["RES-Mv"]
    finite = (observable.value({"RES-Mv": value + step}).total - observable.value({"RES-Mv": value - step}).total) / (2 * step)
    assert np.allclose(finite, together.total[:, 0], rtol=2e-6, atol=1e-8 * np.abs(finite).max())


def test_undeclared_and_unknown_parameters_raise(observables):
    observable = observables("event")
    undeclared = [name for name in observable.parameters if name not in observable.differentiable]
    assert undeclared and "PDF-Q2min" not in undeclared
    with pytest.raises(ValueError, match="no derivative"):
        observable.jacobian((undeclared[0],))
    with pytest.raises(KeyError, match="Unknown"):
        observable.jacobian(("NUCL-R0",))
    with pytest.raises(KeyError, match="Unknown"):
        observable.value({"no-such-parameter": 1.0})
    with pytest.raises(ValueError, match="distinct"):
        observable.jacobian(("Wcut", "Wcut"))


@pytest.mark.parametrize("convention", ["raw", "event"])
def test_pdf_floor_is_differentiated_on_its_smooth_branch_only(convention, observables):
    """PDF-Q2min (0.8 GeV^2, the first Q2 knot of GRV98): GENIE reads the PDFs at 0.80001 for every Q2 <= 0.8, and
    every point here has Q2 < 0.8. So 0.80001 gives the nominal prediction, above 0.8 the Jacobian column is the
    slope of the prediction, and at 0.8 itself the derivative is refused: neither side's slope, and not zero."""
    observable = observables(convention)
    assert "PDF-Q2min" in observable.differentiable and observable.parameters["PDF-Q2min"] == 0.8
    nominal = observable.value().total
    assert np.allclose(observable.value({"PDF-Q2min": 0.80001}).total, nominal, rtol=1e-11)
    at, step = 0.9, 1e-4
    column = observable.jacobian(("PDF-Q2min",), {"PDF-Q2min": at}, together=True).total[:, 0]
    finite = (observable.value({"PDF-Q2min": at + step}).total - observable.value({"PDF-Q2min": at - step}).total) / (2 * step)
    assert np.abs(finite).max() > 1e-3 * np.abs(nominal).max()         # the points do depend on it
    assert np.allclose(column, finite, rtol=2e-3, atol=1e-5 * np.abs(finite).max())
    with pytest.raises(FloatingPointError, match="PDF-Q2min"):
        observable.jacobian(("PDF-Q2min", "BY-A"), together=True)
    with pytest.raises(FloatingPointError, match="PDF-Q2min"):
        observable.jacobian(("PDF-Q2min",), {"PDF-Q2min": 0.7})
    assert np.all(np.isfinite(observable.jacobian(("BY-A",), together=True).total))      # the others are untouched at nominal


def _few(generator, accuracy):
    points = lepton.Points.from_energy_transfer(1.108, 37.5, [0.25, 0.40, 0.55])
    return lepton.PointSpectrum(TUNE, ELECTRON, lepton.Target.nucleus(C12), points, generators=(generator,), accuracy=accuracy).value().total


@pytest.mark.parametrize("generator", ["RES-EM", "DIS-EM"])
def test_grouped_fold_against_the_full_rule(generator):
    """Accuracy 1e-2 folds on fixed momentum nodes (inelastic_fold.Grouped: four native bins per node, only the W
    panels a node reaches); accuracy 1e-3 cuts the momentum panels at every boundary. A few points of the 1.108 GeV
    spectrum agree to 1e-3 of the largest (the first is in the resonance tail, 1e-5 of it); the summary has all
    250 against the data's budget."""
    grouped, full = _few(generator, 1e-2), _few(generator, 1e-3)
    assert np.all(full > 0) and np.allclose(grouped, full, rtol=0, atol=1e-3 * full.max())
    assert np.allclose(grouped[1:], full[1:], rtol=1e-3)
    jax.clear_caches()
    gc.collect()


def test_window_of_w_panels(monkeypatch):
    """The window drops only W panels without width: every panel or the first 32 in reach give the same numbers.
    A window that is too small is an error, not a smaller cross section."""
    nominal = _few("RES-EM", 1e-2)
    bins, w, phi, _ = res_berger_sehgal_em.COARSE_ORDERS
    monkeypatch.setattr(res_berger_sehgal_em, "COARSE_ORDERS", (bins, w, phi, 1000))
    assert np.allclose(_few("RES-EM", 1e-2), nominal, rtol=1e-12)
    monkeypatch.setattr(res_berger_sehgal_em, "COARSE_ORDERS", (bins, w, phi, 4))
    with pytest.raises(FloatingPointError, match="RES-EM"):
        _few("RES-EM", 1e-2)


def test_grouped_rule_on_a_species_it_does_not_cover():
    """The grouped fold needs a radius-averaged histogram. On one radius of the correlated local Fermi gas, whose
    accepted momenta end inside a bin, the same rule folds as the full rule with one node per momentum panel."""
    from genie_diff_scanner.models import inelastic_fold
    from genie_diff_scanner.tunes import resolve_tune
    from genie_diff_scanner.tunes.channels import fold_local_fgm
    nuclear, _ = fold_local_fgm.species(resolve_tune("AR23_20i_00_000"), "RES-CC", C12)
    shells = nuclear[False]
    assert isinstance(shells, inelastic_fold.Shells)
    middle = int(shells.probability.shape[0]) // 2
    species = jax.tree.map(lambda leaf: leaf[middle], shells.local)
    kernel = inelastic_fold.Kernel(
        densities=(lambda er, m, w, q2: jax.numpy.exp(-(w - 1.3) ** 2 / 0.02) / (1 + q2),),
        minimum_energy=lambda m, w, q2: jax.numpy.zeros(1),
        boundaries=lambda q2: (jax.numpy.zeros(1), jax.numpy.zeros(1), jax.numpy.asarray([1.3**2])),
        w_floor=1.08, q2_floor=1e-4)
    lab = inelastic_fold.Lab(jax.numpy.asarray(1.0), jax.numpy.asarray(0.6), jax.numpy.asarray(0.8), 0.0, 0.0)
    grouped =jax.jit(lambda: inelastic_fold.spectrum(species, lab, kernel, inelastic_fold.rules(4, 4, 4, panels=8)))()
    full = jax.jit(lambda: inelastic_fold.spectrum(species, lab, kernel, inelastic_fold.rules(1, 4, 4)))()
    assert float(full[0]) > 0 and np.array_equal(np.asarray(grouped), np.asarray(full))


def test_summary_bounds():
    """The checks recorded with the observable: raw convention against the older C12 path, the working fold
    orders against the fine ones, and the fit parameters."""
    regression = SUMMARY["regression"]
    for name, row in regression["channels"].items():
        assert row["largest_difference_over_random_error"] < regression["bound_in_random_errors"], name
    for label, row in SUMMARY["quadrature"]["vectors"].items():
        assert row["total_over_budget"] < 1.0, label
    for name, row in SUMMARY["derivative_quadrature"]["parameters"].items():
        assert row["over_budget"] < 1.0, name
    fit = SUMMARY["fit_parameters"]
    assert set(fit["declared_and_moving"]) <= set(SUMMARY["parameters"])
    # the eight controls of the first C12 fit are all there
    assert {"DIS-EM-XSecScale", "NRB-EM-XSecScale", "RES-EM-XSecScale", "RES-Mv", "RES-Omega", "Wcut", "QEL-EM-XSecScale",
            "MEC-EM-XSecScale"} <= set(fit["declared_and_moving"])
    assert set(fit["not_fittable"]) == {"PDF-Q2min", "NUCL-R0"}

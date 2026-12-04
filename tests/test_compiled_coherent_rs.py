"""Focused public Rein–Sehgal adapter status and selection contracts."""

import copy
import json
from pathlib import Path

import jax
import numpy as np
import pytest

from genie_diff_scanner.core.compiled import compile_model
from genie_diff_scanner.core.coherent_rs import (
    ASSET_SHA256, CONSTANTS, POINT_OBSERVABLE, TOTAL_OBSERVABLE, CoherentRSNumerics,
)
from genie_diff_scanner.core.composition import compile_sum
from genie_diff_scanner.core.contracts import Current, Interaction, Status, Target
from genie_diff_scanner.models.coherent_rs import PARAMETER_KEYS

jax.config.update('jax_enable_x64', True)
ROOT = Path(__file__).resolve().parents[1]
CARBON = Target(1000060120, 12, 6)
ARGON = Target(1000180400, 40, 18)
CC = Interaction(14, Current.CC, CARBON, 'COH')
NC = Interaction(-14, Current.NC, ARGON, 'COH')
REGULAR = [[1., .02, .4]]


def manifest(pcac=True):
    name = 'coherent-rs-pcac-on.json' if pcac else 'coherent-rs-pcac-off.json'
    spec = json.loads((ROOT/'config'/name).read_text())
    spec['assets'][0]['path'] = str(ROOT/spec['assets'][0]['path'])
    return spec


def build(spec=None, *, interaction=CC, observable=POINT_OBSERVABLE, **options):
    return compile_model(manifest() if spec is None else spec, interaction=interaction,
                         observable=observable, **options)


def test_manifest_requires_exact_asset_and_explicit_selectors(tmp_path):
    spec = manifest()
    path = tmp_path/'wrong.json'
    path.write_text('{}')
    spec['assets'][0] = {'path': str(path), 'sha256': ASSET_SHA256, 'kind': 'rein_sehgal_pion_table'}
    with pytest.raises(ValueError, match='hash mismatch'):
        build(spec)
    spec['assets'][0]['path'] = str(tmp_path/'missing.json')
    with pytest.raises(FileNotFoundError):
        build(spec)
    spec = manifest()
    spec['selectors']['COH-UseModifiedPCAC'] = 1
    with pytest.raises(NotImplementedError, match='PCAC'):
        build(spec)
    with pytest.raises(NotImplementedError, match='support-split'):
        build(observable='native_integral')


def test_bounded_total_and_inactive_integrator_reads():
    spec = manifest()
    with pytest.raises(NotImplementedError, match='bounded'):
        build(manifest(False), observable=TOTAL_OBSERVABLE)
    with pytest.raises(NotImplementedError, match='bounded'):
        build(interaction=Interaction(14, Current.CC, ARGON, 'COH'), observable=TOTAL_OBSERVABLE)
    with pytest.raises(ValueError, match='active model XML'):
        build(observable=TOTAL_OBSERVABLE, free_parameters=('COH-Q2-max',))
    total = build(spec, observable=TOTAL_OBSERVABLE)
    assert total.measure.kind == 'total' and total.measure.coordinates == ()
    assert total.parameter_names == PARAMETER_KEYS
    assert {p.key for p in total.parameter_registry if p.activity == 'inactive'} == set(spec['integrator_reads'])
    assert dict(total.integrator_reads) == spec['integrator_reads']
    modified = copy.deepcopy(spec)
    modified['integrator_reads']['COH-Q2-max'] = .02
    alternate = build(modified, observable=TOTAL_OBSERVABLE)
    np.testing.assert_array_equal(total.evaluate(spec['parameters'], [[1.]]).values,
                                  alternate.evaluate(spec['parameters'], [[1.]]).values)


def test_point_raw_invalid_zero_and_checked_composition():
    spec = manifest()
    p = spec['parameters']
    model = build(spec, free_parameters=('COH-ReImAmpl',))
    assert model.measure.coordinates == ('x', 'y') and model.measure.units == 'GeV^-2'
    assert model.measure.normalization == 'per_nucleus'
    points = [[.01, .02, .4], [1., CONSTANTS.epsilon, .4], REGULAR[0]]
    raw = model.raw_prediction(p, points)
    np.testing.assert_array_equal(raw.value_status[0], [Status.PHYSICAL_ZERO, Status.PHYSICAL_ZERO, Status.OK])
    np.testing.assert_array_equal(raw.gradient_status[0], [Status.PHYSICAL_ZERO, Status.UNDEFINED_DERIVATIVE, Status.OK])
    assert np.all(np.isnan(raw.errors))
    invalid = model.evaluate({**p, 'COH-Ma': -1.}, [points[0]])
    assert invalid.value_status[0, 0] == invalid.gradient_status[0, 0] == Status.INVALID_INPUT
    assert np.isnan(invalid.values[0, 0])
    assert model.evaluate(p, [[1., np.nan, .4]]).value_status[0, 0] == Status.INVALID_INPUT
    np.testing.assert_array_equal(model.jacobian(p, [points[0]]), [[0.]])
    sum_model = compile_sum({'rs': model}, required_components=('rs',))
    bound = {('rs', key): value for key, value in p.items()}
    assert sum_model.free_parameters == (('rs', 'COH-ReImAmpl'),)
    np.testing.assert_array_equal(sum_model.evaluate(bound, points).gradient_status, raw.gradient_status)
    np.testing.assert_array_equal(sum_model.jacobian(bound, REGULAR), model.jacobian(p, REGULAR))
    with pytest.raises(ValueError, match='Derivative unavailable'):
        sum_model.jvp(bound, points, [1.])


def test_table_and_pcac_ties_preserve_values_and_refuse_operators():
    spec = manifest()
    p = spec['parameters']
    model = build(spec)
    mass = spec['constants']['charged_lepton_masses_GeV']['14']
    y = .4
    edge = mass**2/(2*CONSTANTS.nucleon_mass*(1-y))
    table = json.loads(Path(spec['assets'][0]['path']).read_text())['header']['table']
    first_energy = np.hypot(CONSTANTS.pion_mass, 10**table['log10_min'])
    knot_y = first_energy/1.
    pts = [[1., x, y] for x in (np.nextafter(edge, 0.), edge, np.nextafter(edge, np.inf))]
    pts += [[1., .1, yy] for yy in (np.nextafter(knot_y, 0.), knot_y, np.nextafter(knot_y, np.inf))]
    checked = model.evaluate(p, pts)
    np.testing.assert_array_equal(checked.values, model.raw_prediction(p, pts).values)
    np.testing.assert_array_equal(checked.gradient_status, Status.UNDEFINED_DERIVATIVE)
    with pytest.raises(ValueError, match='Derivative unavailable'):
        model.vjp(p, pts, np.ones(len(pts)))
    off = build(manifest(False))
    assert off.evaluate(p, [pts[1]]).gradient_status[0, 0] == Status.OK
    safe = model.evaluate(p, [[1., .9*edge, y], [1., 1.1*edge, y]])
    np.testing.assert_array_equal(safe.gradient_status[0], [Status.PHYSICAL_ZERO, Status.OK])


def test_total_raw_opening_and_table_endpoint_ties():
    spec = manifest()
    p = spec['parameters']
    model = build(spec, interaction=NC, observable=TOTAL_OBSERVABLE)
    table = json.loads(Path(spec['assets'][0]['path']).read_text())['header']['table']
    energies = [CONSTANTS.pion_mass/(1-2*CONSTANTS.epsilon),
                np.hypot(CONSTANTS.pion_mass, 10**table['log10_min'])/(1-CONSTANTS.epsilon)]
    pts = [[e] for opening in energies for e in (np.nextafter(opening, 0.), opening, np.nextafter(opening, np.inf))]
    raw = model.raw_prediction(p, pts)
    assert np.all(raw.value_status <= Status.PHYSICAL_ZERO)
    np.testing.assert_array_equal(raw.gradient_status, Status.UNDEFINED_DERIVATIVE)
    assert np.all(np.isnan(raw.errors))
    with pytest.raises(ValueError, match='Derivative unavailable'):
        model.jacobian(p, pts)
    good = model.evaluate(p, [[.01], [5.]])
    np.testing.assert_array_equal(good.gradient_status[0], [Status.PHYSICAL_ZERO, Status.OK])
    assert np.all(np.isfinite(good.errors))


@pytest.mark.parametrize('observable,points', [(POINT_OBSERVABLE, REGULAR), (TOTAL_OBSERVABLE, [[1.]])])
def test_empty_operator_selection(observable, points):
    spec = manifest()
    p = spec['parameters']
    model = build(spec, observable=observable, free_parameters=())
    assert model.jacobian(p, points).shape == (1, 0)
    value, tangent = model.jvp(p, points, [])
    np.testing.assert_array_equal(value, model.evaluate(p, points).total)
    np.testing.assert_array_equal(tangent, [0.])
    value, pullback = model.vjp(p, points, [1.])
    np.testing.assert_array_equal(value, model.evaluate(p, points).total)
    assert pullback.shape == (0,)


def test_refinement_failure_does_not_overwrite_raw_status():
    policy = CoherentRSNumerics(order=2, fine_order=3, relative_tolerance=1e-14)
    p = manifest()['parameters']
    total = build(observable=TOTAL_OBSERVABLE, numerics=policy)
    point = [[1.]]
    assert total.raw_prediction(p, point).gradient_status[0, 0] == Status.OK
    assert total.evaluate(p, point).gradient_status[0, 0] == Status.NONCONVERGED
    with pytest.raises(ValueError, match='Derivative unavailable'):
        total.jvp(p, point, [1., 0., 0.])

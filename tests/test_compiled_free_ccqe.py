"""Compiled interface checked against the saved owning COM reference."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
import pytest

from genie_diff_scanner.core.compiled import compile_model, Numerics
from genie_diff_scanner.core.contracts import Current, Interaction, Target, Status
from genie_diff_scanner.models import free_weak_com as com

ROOT = Path(__file__).resolve().parents[1]
SPEC = json.loads((ROOT / 'config/free-ccqe-com.json').read_text())
FIX = json.loads((ROOT / 'audit/full-port-execution-2026-10-31/weak-com/qualified/fixtures.json').read_text())
P = SPEC['parameters']


def interaction(probe=14):
    hit = 2112 if probe > 0 else 2212
    return Interaction(probe, Current.CC, Target(hit, 1, int(hit == 2212), 'nucleon'), 'QEL', hit)


def compile(observable='support_split_total', probe=14, **options):
    return compile_model(SPEC, interaction=interaction(probe), observable=observable, **options)


@pytest.mark.parametrize('probe', [12, -12, 14, -14, 16, -16])
def test_saved_native_values_and_measures(probe):
    rows = [r for r in FIX['rows'] if r['probe'] == probe]
    density = compile('d2Sigma_dcostheta_star_dphi_star', probe)
    points = np.array([[r['energy'], r['cosine']] for r in rows])
    result = density.evaluate(P, points)
    np.testing.assert_allclose(result.total, [r['value'] for r in rows], rtol=2e-10, atol=1e-24)
    assert density.measure.coordinates == ('costheta_star', 'phi_star')
    assert density.measure.units == 'GeV^-2' and density.measure.normalization == 'per_nucleon'
    masses = FIX['metadata']['masses']
    mi, mf = [masses[str(p)] for p in ((2112, 2212) if probe > 0 else (2212, 2112))]
    kine = com.com_kinematics(points[:, 0], points[:, 1], mi, mf, masses[str(abs(probe)-1)])
    # Transform the independent native density by the exact two-body Jacobian.
    active = np.array([r['value'] > 1e-22 for r in rows])
    q2 = compile('dSigma_dQ2', probe)
    pred = q2.evaluate(P, np.column_stack((points[active, 0], np.asarray(kine.q2)[active])))
    np.testing.assert_allclose(pred.total, np.array([r['value'] for r in rows])[active] *
                               2*np.pi / np.asarray(kine.abs_dq2_dcosine)[active], rtol=2e-10, atol=1e-24)
    assert q2.measure.units == 'GeV^-4'
    totals = [r for r in FIX['totals'] if r['probe'] == probe]
    model = compile(probe=probe)
    result = model.evaluate(P, [[r['energy']] for r in totals])
    np.testing.assert_allclose(result.total, [r['value'] for r in totals], rtol=2e-8, atol=1e-23)
    assert model.measure.kind == 'total' and model.point_coordinates == ('energy_GeV',)


def test_selected_and_empty_derivative_operators():
    names = ('BBA07-Gep-a1', 'QEL-Ma', 'QEL-CC-XSecScale')
    model = compile(free_parameters=names)
    p = dict(P, **{'QEL-Ma': 1})  # Integer spelling must remain differentiable.
    points = [[1.], [5.]]
    jac = model.jacobian(p, points)
    direction, cotangent = np.array([.1, -.2, .3]), np.array([.4, .8])
    value, tangent = model.jvp(p, points, direction)
    other, pull = model.vjp(p, points, cotangent)
    np.testing.assert_allclose(value, other, rtol=2e-14)
    np.testing.assert_allclose(tangent, jac @ direction, rtol=2e-12)
    np.testing.assert_allclose(pull, jac.T @ cotangent, rtol=2e-12)
    for h in (1e-4, 3e-5):
        plus, minus = dict(p), dict(p)
        plus['QEL-Ma'] += h; minus['QEL-Ma'] -= h
        fd = (model.evaluate(plus, points).total-model.evaluate(minus, points).total)/(2*h)
        np.testing.assert_allclose(fd, jac[:, 1], rtol=2e-7)
    empty = compile(free_parameters=())
    assert empty.jacobian(P, points).shape == (2, 0)
    assert empty.vjp(P, points, [1., 1.])[1].shape == (0,)
    np.testing.assert_array_equal(empty.jvp(P, points, [])[1], [0., 0.])


def test_status_precedence_and_refinement_guards():
    model = compile(probe=16)
    result = model.evaluate(P, [[.1]])
    assert result.value_status[0, 0] == Status.PHYSICAL_ZERO
    np.testing.assert_array_equal(model.jacobian(P, [[.1]]), np.zeros((1, 42)))
    invalid = model.evaluate(dict(P, **{'AnomMagnMoment-P': 0.}), [[.1]])
    assert invalid.value_status[0, 0] == Status.INVALID_INPUT and np.isnan(invalid.total[0])
    c = SPEC['constants']; mi, mf, ml = [c[k] for k in ('neutron_mass_GeV', 'proton_mass_GeV', 'tau_mass_GeV')]
    threshold = ((mf+ml)**2-mi**2)/(2*mi)
    assert model.evaluate(P, [[threshold]]).gradient_status[0, 0] == Status.UNDEFINED_DERIVATIVE
    with pytest.raises(ValueError): model.jacobian(P, [[threshold]])
    point = compile('dSigma_dQ2')
    assert point.evaluate(P, [[5., c['q2_min_GeV2']]]).gradient_status[0, 0] == Status.UNDEFINED_DERIVATIVE
    with pytest.raises(ValueError): point.jvp(P, [[5., c['q2_min_GeV2']]], np.ones(42))
    coarse = compile(numerics=Numerics(2, 1e-12, 1e-40))
    result = coarse.evaluate(P, [[5.]])
    assert result.value_status[0, 0] == Status.NONCONVERGED and np.isnan(result.total[0])
    assert coarse.raw_prediction(P, [[5.]]).gradient_status[0, 0] == Status.UNQUALIFIED
    with pytest.raises(ValueError): coarse.jacobian(P, [[5.]])
    zero_scale = dict(P, **{'QEL-CC-XSecScale': 0.})
    zero = model.evaluate(zero_scale, [[5.]])
    assert zero.value_status[0, 0] == Status.PHYSICAL_ZERO
    assert zero.gradient_status[0, 0] == Status.UNDEFINED_DERIVATIVE
    with pytest.raises(ValueError): model.jacobian(zero_scale, [[5.]])


def test_manifest_interaction_and_operator_rejections():
    for observable in ('total', 'native_total', 'd2Sigma_dEprime_dcostheta'):
        with pytest.raises(NotImplementedError): compile(observable)
    bad = deepcopy(SPEC); bad['selectors']['UseElFFTransverseEnhancement'] = True
    with pytest.raises(NotImplementedError): compile_model(bad, interaction=interaction(), observable='support_split_total')
    for mutate in (lambda s: s['constants'].pop('q2_min_GeV2'),
                   lambda s: s['parameters'].pop('QEL-Ma'),
                   lambda s: s.update(unknown='ignored')):
        bad = deepcopy(SPEC); mutate(bad)
        with pytest.raises(ValueError): compile_model(bad, interaction=interaction(), observable='support_split_total')
    nuclear = replace(interaction(), target=Target(1000060120, 12, 6))
    with pytest.raises(NotImplementedError): compile_model(SPEC, interaction=nuclear, observable='support_split_total')
    with pytest.raises(ValueError): compile(free_parameters=('q2_min_GeV2',))
    with pytest.raises(ValueError): compile(free_parameters=('QEL-Ma', 'QEL-Ma'))
    model = compile()
    for p in ({}, dict(P, invented=1.), dict(P, **{'QEL-Ma': np.nan})):
        with pytest.raises(ValueError): model.evaluate(p, [[1.]])
    for points in ([[1., .2]], []):
        with pytest.raises(ValueError): model.evaluate(P, points)
    result = model.evaluate(P, [[-1.], [np.inf]])
    np.testing.assert_array_equal(result.value_status, [[Status.INVALID_INPUT, Status.INVALID_INPUT]])
    with pytest.raises(ValueError): model.jvp(P, [[1.]], np.ones(41))
    with pytest.raises(ValueError): model.vjp(P, [[1.]], [np.inf])


def test_component_sum_preserves_boundary_status_and_operators():
    from genie_diff_scanner.core.composition import compile_sum
    from genie_diff_scanner.core.checked_composition import CheckedCompiledSum
    model = compile('dSigma_dQ2', free_parameters=('QEL-Ma',))
    recipe = compile_sum({'qe': model}, required_components=('qe',),
                         free_parameters=(('qe', 'QEL-Ma'),))
    assert isinstance(recipe, CheckedCompiledSum)
    parameters = {('qe', key): value for key, value in P.items()}
    boundary = [[5., SPEC['constants']['q2_min_GeV2']]]
    assert recipe.evaluate(parameters, boundary).gradient_status[0, 0] == Status.UNDEFINED_DERIVATIVE
    for call in (lambda: recipe.jacobian(parameters, boundary),
                 lambda: recipe.jvp(parameters, boundary, [1.]),
                 lambda: recipe.vjp(parameters, boundary, [1.])):
        with pytest.raises(ValueError): call()
    interior = [[5., .3]]
    np.testing.assert_allclose(recipe.jacobian(parameters, interior), model.jacobian(P, interior), rtol=1e-14)
    np.testing.assert_allclose(recipe.jvp(parameters, interior, [.2])[1], model.jvp(P, interior, [.2])[1], rtol=1e-14)
    np.testing.assert_allclose(recipe.vjp(parameters, interior, [.4])[1], model.vjp(P, interior, [.4])[1], rtol=1e-14)

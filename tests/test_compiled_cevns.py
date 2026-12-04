import copy
import json
from pathlib import Path

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
import pytest

from genie_diff_scanner.core.compiled import compile_model, Numerics
from genie_diff_scanner.core.cevns import CEvNSNumerics, UPPER
from genie_diff_scanner.core.contracts import Current, Interaction, Status, Target
from genie_diff_scanner.models import cevns as raw, cevns_integrals as checked
from genie_diff_scanner.models.nuclear_general import Target as NuclearTarget

ROOT = Path(__file__).resolve().parents[1]


def model(observable='support_split_total', a=12, **kw):
    z = {4: 2, 12: 6, 40: 18, 208: 82}[a]
    spec = json.loads((ROOT/f'config/cevns-patton-{a}.json').read_text())
    interaction = Interaction(14, Current.NC, Target(1000000000+z*10000+a*10, a, z), 'CEvNS')
    return compile_model(spec, interaction=interaction, observable=observable, **kw), spec


def test_total_matches_existing_checked_derivative_and_operators():
    m, s = model()
    p, x = s['parameters'], jnp.array([[.01], [.03], [.2]])
    pred = m.evaluate(p, x)
    expected = jax.vmap(lambda e: checked.checked_upper_derivative(
        raw.Parameters(upper_multiplier=.2, **s['constants']), NuclearTarget(12, 6), s['target_mass_GeV'], e))(x[:, 0])
    np.testing.assert_allclose(pred.total, expected.prediction.values[:, 0], rtol=2e-13)
    jac = m.jacobian(p, x)
    np.testing.assert_allclose(jac[:, 0], expected.derivative[:, 0], rtol=2e-12)
    np.testing.assert_allclose(m.jvp(p, x, [2.])[1], jac[:, 0]*2, rtol=1e-14)
    np.testing.assert_allclose(m.vjp(p, x, [1., -2., .5])[1], np.array([1., -2., .5])@jac, rtol=1e-14)
    assert np.all(np.asarray(pred.gradient_status) == Status.OK)
    assert np.all(np.isnan(np.asarray(m.raw_prediction(p, x).errors)))


def test_empty_selection_and_bad_direction():
    m, s = model(free_parameters=[])
    x = [[.03]]
    assert m.jacobian(s['parameters'], x).shape == (1, 0)
    np.testing.assert_array_equal(m.jvp(s['parameters'], x, [])[1], [0.])
    assert m.vjp(s['parameters'], x, [1.])[1].shape == (0,)
    with pytest.raises(ValueError): m.jvp(s['parameters'], x, [1.])
    with pytest.raises(ValueError): m.vjp(s['parameters'], x, [float('nan')])
    with pytest.raises(ValueError): model(free_parameters=['WeinbergAngle'])


def test_density_coordinate_jacobian_and_native_zero_guard():
    q, s = model('dSigma_dQ2')
    t, _ = model('native_dSigma_dTA')
    x = np.array([[.03, .00072], [.2, .01]])
    jacobian = raw.recoil_jacobian(x[:, 0], x[:, 1], s['target_mass_GeV'])
    np.testing.assert_allclose(q.evaluate(s['parameters'], x).total,
                               t.evaluate(s['parameters'], x).total*jacobian, rtol=2e-14)
    zero = q.evaluate(s['parameters'], [[.03, 0.]])
    assert zero.value_status[0, 0] == Status.PHYSICAL_ZERO
    assert zero.gradient_status[0, 0] == Status.UNDEFINED_DERIVATIVE
    with pytest.raises(ValueError): q.jacobian(s['parameters'], [[.03, 0.]])
    assert q.evaluate(s['parameters'], [[.03, -1.]]).value_status[0, 0] == Status.INVALID_INPUT


def test_finite_bins_recoil_pushforward_and_live_boundaries():
    q, s = model('Q2_bin')
    t, _ = model('recoil_bin')
    energy, lower, upper = .2, .0001, .01
    ta = raw.recoil_from_q2(energy, np.array([lower, upper]), s['target_mass_GeV'])
    xq, xt = [[energy, lower, upper]], [[energy, *ta]]
    np.testing.assert_allclose(q.evaluate(s['parameters'], xq).total,
                               t.evaluate(s['parameters'], xt).total, rtol=2e-13)
    np.testing.assert_allclose(q.jacobian(s['parameters'], xq), t.jacobian(s['parameters'], xt), rtol=2e-12)
    h = 3e-5
    fd = (q.evaluate({UPPER:.2+h}, xq).total-q.evaluate({UPPER:.2-h}, xq).total)/(2*h)
    np.testing.assert_allclose(q.jacobian(s['parameters'], xq)[:, 0], fd, rtol=2e-6)
    assert q.evaluate(s['parameters'], [[.03, .1, .2]]).value_status[0, 0] == Status.PHYSICAL_ZERO
    assert q.evaluate(s['parameters'], [[.03, .2, .1]]).value_status[0, 0] == Status.INVALID_INPUT


def test_underresolved_moments_reject_clamped_zero():
    m, s = model('dSigma_dQ2', a=208, numerics=CEvNSNumerics(moment_order=16))
    p = {UPPER:10.}
    pred = m.evaluate(p, [[.2, 100.]])
    assert pred.values[0, 0] == 0.
    assert pred.value_status[0, 0] == Status.NONCONVERGED
    assert np.isnan(pred.total[0])
    with pytest.raises(ValueError): m.jacobian(p, [[.2, 100.]])


def test_manifest_numerics_and_unsupported_contexts():
    m, spec = model()
    for altered in ({**spec, 'schema_version':True}, {**spec, 'target_mass_GeV':12.}):
        with pytest.raises(ValueError): compile_model(altered, interaction=m.interaction, observable=m.observable)
    bad = copy.deepcopy(spec);bad['parameters'][UPPER] = True
    with pytest.raises(ValueError): compile_model(bad, interaction=m.interaction, observable=m.observable)
    with pytest.raises(TypeError): model(numerics=Numerics())
    with pytest.raises(ValueError): CEvNSNumerics(moment_order=True)
    with pytest.raises(ValueError): CEvNSNumerics(derivative_tolerance=0.)
    with pytest.raises(NotImplementedError): model('total')
    with pytest.raises(ValueError): m.evaluate({UPPER:.2, 'unknown':1.}, [[.03]])
    assert m.evaluate({UPPER:-1.}, [[.03]]).value_status[0, 0] == Status.INVALID_INPUT
    assert m.evaluate(spec['parameters'], [[1e-9]]).value_status[0, 0] == Status.INVALID_INPUT


def test_checked_composition_keeps_child_acceptance_and_selection():
    from genie_diff_scanner.core.composition import compile_sum
    from genie_diff_scanner.core.checked_composition import CheckedCompiledSum
    m, s = model()
    total = compile_sum({'cevns':m}, required_components=('cevns',),
                        parameter_bindings={'cevns':{UPPER:'shared_upper'}})
    assert isinstance(total, CheckedCompiledSum)
    p, x = {'shared_upper':.2}, [[.03], [.2]]
    for actual, expected in zip(total.evaluate(p, x), m.evaluate(s['parameters'], x)):
        np.testing.assert_array_equal(actual, expected)
    np.testing.assert_allclose(total.jacobian(p, x), m.jacobian(s['parameters'], x), rtol=2e-13)
    np.testing.assert_allclose(total.jvp(p, x, [2.])[1], m.jvp(s['parameters'], x, [2.])[1], rtol=2e-13)
    np.testing.assert_allclose(total.vjp(p, x, [.5, -.3])[1], m.vjp(s['parameters'], x, [.5, -.3])[1], rtol=2e-13)
    with pytest.raises(ValueError): total.jacobian(p, [[1e-9]])

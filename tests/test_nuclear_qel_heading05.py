import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from genie_diff_scanner.core.contracts import Prediction, Status
from genie_diff_scanner.models import free_weak as weak
from genie_diff_scanner.models import nuclear_general as n
from genie_diff_scanner.models import nuclear_local_mb as mb
from genie_diff_scanner.models import nuclear_qel_bba07 as bba
from genie_diff_scanner.models import nuclear_qel_com as com
from genie_diff_scanner.models import nuclear_qel_high_energy as high
from genie_diff_scanner.models import nuclear_qel_invariants as angular
from genie_diff_scanner.models import nuclear_qel_local as local
from genie_diff_scanner.models import nuclear_qel_radial as fold
from genie_diff_scanner.models import nuclear_qel_radial_boundary as boundary
from genie_diff_scanner.models import nuclear_qel_total as total
from genie_diff_scanner.models import nuclear_qel_total_operators as operators
from genie_diff_scanner.models.nuclear_qel_boundaries import Boundary
from genie_diff_scanner.models import nuclear_radial as radial

jax.config.update('jax_enable_x64', True)

FIXTURE = (Path(__file__).resolve().parents[1] /
           'audit/full-port-execution-2026-10-31/nuclear-qel-local/standalone-v1/fixture.json')


def _prediction(value):
    return Prediction(jnp.asarray([value]), jnp.array([Status.OK]),
                      jnp.array([Status.OK]), jnp.array([jnp.nan]))


def test_shifted_azimuth_linear_cut_and_tangency_are_retained():
    linear = jnp.array([[-.25, 1., 0.], [1., 0., 0.]])
    edges, degenerate = angular._panels(linear, -1.)
    assert .25 in edges and not bool(degenerate)
    moment, cosine = angular._azimuth_moments(jnp.array([0., .5]), linear)
    np.testing.assert_allclose(moment, [0., 2 * np.pi])
    np.testing.assert_allclose(cosine, [0., 0.], atol=1e-15)
    tangent = jnp.array([[1., .6, .8], [1., 0., 0.]])
    edges, degenerate = angular._panels(tangent, -1.)
    assert bool(degenerate)
    assert np.count_nonzero(np.isclose(edges, -.6)) == 2


def test_live_bba07_basis_change_preserves_all_form_factor_columns():
    parameters = json.loads(FIXTURE.read_text())['parameters']
    q2 = jnp.array([1e-6, .1, 1., 10., 50.])

    def exact(p):
        return jnp.stack(bba.evaluate(bba.prepare(p), q2, weak.NEUTRON_MASS,
                                      weak.CHARGED_PION_MASS), axis=-1)

    def cardinal(p):
        return weak.ls_cc_form_factors(p, q2, weak.NEUTRON_MASS)

    np.testing.assert_allclose(exact(parameters), cardinal(parameters), rtol=2e-11, atol=1e-14)
    a, b = jax.jacfwd(exact)(parameters), jax.jacfwd(cardinal)(parameters)
    for key in parameters:
        np.testing.assert_allclose(a[key], b[key], rtol=2e-11, atol=1e-14)


def test_owning_branch_switch_and_continuous_boundary_ad(monkeypatch):
    target = n.Target(12, 6, True)
    interaction = com.Spec(target, 14)
    spec = total.Spec(interaction, radial.RadialSpec(n.HistogramSpec.at(1.0005), 'uniform_volume'))
    local_parameters = n.LocalParameters(1.0005, .70037, .2)
    medium = local.Medium(11.1748631, 10.2540193, 11.1916902, .1973269804, .1973269804)
    coarse, fine = total.Rule(2, 2, 2, 2, 2), total.Rule(3, 3, 3, 3, 3)
    parameters = {'scale': 2.}
    cutoff = .8

    def ordinary(p, l, rp, m, s, rs, energy, **opts):
        radius = radial.radius_limit(rp, target, rs)
        value = p['scale'] + jax.lax.stop_gradient(3 * radius**2 / 5)
        result = fold.RadialAverage(_prediction(value), value, 0., 1., 1)
        return (result, jnp.int32(0)) if opts.get('_boundary_details') else result

    def endpoint(p, l, rp, m, s, rs, e, radius, **opts):
        return _prediction(p['scale'] + radius**2)

    def retained(p, l, removal, m, s, rs, e, **opts):
        value = 10 * p['scale'] + removal.removal
        result = high.RetainedExpectation(_prediction(value), value, 0., 1.)
        return (result, jnp.int32(0)) if opts.get('_boundary_details') else result

    monkeypatch.setattr(total.fold, 'average', ordinary)
    monkeypatch.setattr(total.local_qel, 'fixed_radius', endpoint)
    monkeypatch.setattr(total.high, 'expectation', retained)
    rp = radial.RadialParameters(.7, .0317)
    radius = .7 * target.a**(1/3)
    expected = 2 + 3 * radius**2 / 5
    at_cutoff = total.predict_rule(parameters, local_parameters, rp, medium,
                                   spec, cutoff, cutoff, rule=fine)
    assert float(at_cutoff.total) == pytest.approx(expected)
    assert int(at_cutoff.gradient_status[0]) == Status.UNDEFINED_DERIVATIVE
    above = total.predict_rule(parameters, local_parameters, rp, medium,
                               spec, np.nextafter(cutoff, 1.), cutoff, rule=fine)
    assert float(above.total) == pytest.approx(20 + rp.removal)

    def value(r0):
        return total.predict_rule(parameters, local_parameters, rp._replace(r0=r0), medium,
                                  spec, .7, cutoff, rule=fine).total

    analytic = 6 * radius * target.a**(1/3) / 5
    assert float(jax.jit(jax.grad(value))(rp.r0)) == pytest.approx(analytic)
    assert float(jax.jvp(value, (rp.r0,), (1.,))[1]) == pytest.approx(analytic)
    checked = operators.checked_jacobian(parameters, local_parameters, rp, medium,
        spec, .7, cutoff, coarse=coarse, fine=fine, names=('r0', 'influence_cutoff'))
    np.testing.assert_array_equal(checked.status, [Status.OK, Status.OK])
    np.testing.assert_allclose(checked.derivative, [analytic, 0.])
    assert float(checked.jvp([.5, 1.])[1]) == pytest.approx(analytic / 2)
    np.testing.assert_allclose(checked.vjp(2.)[1], [2 * analytic, 0.])
    empty = operators.checked_jacobian(parameters, local_parameters, rp, medium,
        spec, .7, cutoff, coarse=coarse, fine=fine, names=())
    assert empty.derivative.shape == (0,)
    assert float(empty.jvp([])[1]) == 0.


def test_checked_boundary_causes_preserve_independent_columns(monkeypatch):
    target = n.Target(12, 6, True)
    interaction = com.Spec(target, 14)
    lp = n.LocalParameters(.3005, .28037, .2)
    rp = radial.RadialParameters(.7, .0317)
    medium = local.Medium(11.1748631, 10.2540193, 11.1916902, .1973269804, .1973269804)
    spec = total.Spec(interaction, radial.RadialSpec(n.HistogramSpec.at(lp.pmax),
        momentum_dependent=True), use_maxwell_boltzmann=True)
    coarse, fine = total.Rule(2, 2, 2, 2, 2), total.Rule(3, 3, 3, 3, 3)
    parameters = {'QEL-Ma': 2.}

    def ordinary(p, l, rp, m, s, rs, e, **opts):
        value = p['QEL-Ma'] + 2*e + l.src_fraction + opts['maxwell_boltzmann'].center
        prediction = _prediction(value)._replace(gradient_status=jnp.array([Status.UNDEFINED_DERIVATIVE]))
        result = fold.RadialAverage(prediction, value, 0., 1., 1)
        return (result, jnp.int32(Boundary.VERTEX)) if opts.get('_boundary_details') else result

    def retained(p, l, removal, m, s, rs, e, **opts):
        replacement = opts['maxwell_boltzmann']
        value = p['QEL-Ma'] + 2*e + l.cutoff + 3*replacement.center + 4*replacement.sigma
        prediction = _prediction(value)._replace(gradient_status=jnp.array([Status.UNDEFINED_DERIVATIVE]))
        result = high.RetainedExpectation(prediction, value, 0., 1.)
        return (result, jnp.int32(Boundary.MB_ACTIVATION)) if opts.get('_boundary_details') else result

    def endpoint(*args, **opts):
        return _prediction(1.)

    monkeypatch.setattr(total.fold, 'average', ordinary)
    monkeypatch.setattr(total.high, 'expectation', retained)
    monkeypatch.setattr(total.local_qel, 'fixed_radius', endpoint)
    ordinary = operators.checked_jacobian(parameters, lp, rp, medium, spec, .8, 10.,
        coarse=coarse, fine=fine, names=('r0', 'energy', 'QEL-Ma', 'src_fraction', 'mb_center'))
    np.testing.assert_array_equal(ordinary.status, [Status.UNDEFINED_DERIVATIVE, 0, 0, 0, 0])
    np.testing.assert_array_equal(ordinary.derivative[1:], [2., 1., 1., 1.])
    names = ('pmax', 'removal', 'r0', 'energy', 'QEL-Ma', 'cutoff', 'mb_center', 'mb_sigma')
    retained_checked = operators.checked_jacobian(parameters, lp, rp, medium, spec, 12., 10.,
        coarse=coarse, fine=fine, names=names)
    np.testing.assert_array_equal(retained_checked.status, [Status.UNDEFINED_DERIVATIVE]*2 + [Status.OK]*6)
    np.testing.assert_array_equal(retained_checked.derivative[2:], [0., 2., 1., 1., 3., 4.])


def test_c12_small_fermi_momentum_keeps_zero_fill_reverse_tangent_finite():
    target = n.Target(12, 6, True)
    controls = n.LocalParameters(.0065, .00513, .2)
    spec = n.HistogramSpec.at(controls.pmax)

    def statistic(radius):
        kf = n.local_fermi_momentum(radius, target)
        histogram = n.local_histogram(controls, kf, spec)
        return jnp.dot(histogram.masses, jnp.arange(spec.nbins)), histogram.valid

    (value, valid), tangent = jax.jit(jax.value_and_grad(statistic, has_aux=True))(40.)
    shape = np.array([1., .25, 1/9])
    assert bool(valid)
    assert float(value) == pytest.approx(float(np.dot(shape, [1, 2, 3])/np.sum(shape)), rel=2e-14)
    assert float(tangent) == pytest.approx(0., abs=2e-13)


def test_nominal_tail_boundary_matches_independent_normalization():
    target = n.Target(12, 6, True)
    radial_spec = radial.RadialSpec(n.HistogramSpec.at(1.0005))
    data = boundary.normalized_boundary(n.LocalParameters(1.0005, .70037, .2),
        radial.RadialParameters(1.4, .0317), target, radial_spec,
        _prediction(1.1946367455866345e-10), _prediction(1.382613375071447e-10))
    assert int(data.status) == Status.OK
    assert float(data.normalization) == pytest.approx(.07957626801273947, rel=2e-15)
    assert float(data.derivative) == pytest.approx(6.683143656778141e-22, rel=3e-7, abs=0.)


def test_force_positive_makes_mb_shape_inactive_in_the_fold():
    fixture = json.loads(FIXTURE.read_text())
    medium = local.Medium(*fixture['medium'])
    spec = com.Spec(n.Target(12, 6, True), 14)
    lp = n.LocalParameters(.3005, .28037, .2)
    rp = radial.RadialParameters(1.4, .0034)
    rs = radial.RadialSpec(n.HistogramSpec.at(lp.pmax), momentum_dependent=True,
                          force_positive=True)
    options = dict(momentum_order=4, orientation_order=4, angular_order=12,
                   angular_method='shifted-transfer')

    def value(controls):
        return local.fixed_radius(fixture['parameters'], lp, rp, medium, spec, rs,
            .8, 1.3, maxwell_boltzmann=mb.Parameters(*controls), **options).total

    result, derivative = jax.jit(jax.value_and_grad(value))(jnp.array([.120, .100]))
    reference = jax.jit(lambda: local.fixed_radius(fixture['parameters'], lp, rp,
        medium, spec, rs, .8, 1.3, **options).total)()
    assert float(result) == pytest.approx(float(reference), rel=3e-15, abs=0.)
    np.testing.assert_array_equal(derivative, [0., 0.])


def test_resolved_zero_removal_has_a_slope_without_a_native_policy_switch(monkeypatch):
    target = n.Target(3, 1, True)
    lp = n.LocalParameters(.1005, .09037, .2)
    rp = radial.RadialParameters(.25, 0.)
    medium = local.Medium(2.8089211, 1.8756129, 2.8083915, .1973269804, .1973269804)
    rs = radial.RadialSpec(n.HistogramSpec.at(lp.pmax))
    interaction = com.Spec(target, 14)
    coarse, fine = total.Rule(2, 2, 2, 2, 2), total.Rule(3, 3, 3, 3, 3)

    def retained(p, l, removal, m, s, rs, e, **opts):
        value = 1. + e + (removal.removal if s.binding_mode == 'UseNuclearModel' else 0.)
        replacement = opts.get('maxwell_boltzmann')
        prediction = _prediction(value)
        if replacement is not None:
            prediction = jax.lax.cond(jnp.asarray(replacement.sigma) > 0,
                lambda: prediction, lambda: total._failure(Status.INVALID_INPUT))
        result = high.RetainedExpectation(prediction, value, 0., 1.)
        return (result, jnp.int32(0)) if opts.get('_boundary_details') else result

    def ordinary(*args, **opts):
        result = fold.RadialAverage(_prediction(1.), 1., 0., 1., 1)
        return (result, jnp.int32(0)) if opts.get('_boundary_details') else result

    monkeypatch.setattr(total.high, 'expectation', retained)
    monkeypatch.setattr(total.fold, 'average', ordinary)
    monkeypatch.setattr(total.local_qel, 'fixed_radius', lambda *a, **kw: _prediction(1.))
    for spec, expected in (
        (total.Spec(interaction, rs), Status.OK),
        (total.Spec(interaction, rs, use_maxwell_boltzmann=True), Status.UNDEFINED_DERIVATIVE),
        (total.Spec(interaction, radial.RadialSpec(rs.histogram, force_positive=True)),
         Status.UNDEFINED_DERIVATIVE),
    ):
        result = operators.checked_jacobian({}, lp, rp, medium, spec, 12., 10.,
            coarse=coarse, fine=fine, names=('removal', 'energy'))
        np.testing.assert_array_equal(result.status, [expected, Status.OK])
        np.testing.assert_array_equal(result.derivative, [1. if expected == Status.OK else np.nan, 1.])

    alternate = total.Spec(com.Spec(target, 14, 'OnShell'), rs, use_maxwell_boltzmann=True)
    for sigma, expected in ((.1, Status.OK), (0., Status.UNDEFINED_DERIVATIVE)):
        result = operators.checked_jacobian({}, lp._replace(src_fraction=0.), rp, medium, alternate,
            12., 10., coarse=coarse, fine=fine, names=('removal', 'energy'),
            maxwell_boltzmann=mb.Parameters(.120, sigma))
        assert int(result.prediction.value_status[0]) == Status.OK
        np.testing.assert_array_equal(result.status, [expected, Status.OK])
        np.testing.assert_array_equal(result.derivative, [0. if expected == Status.OK else np.nan, 1.])


def test_real_alternate_binding_resolved_zero_checks_the_replacement_domain():
    fixture = json.loads(FIXTURE.read_text())
    lp = n.LocalParameters(.1005, .09037, 0.)
    medium = local.Medium(2.8089211, 1.8756129, 2.8083915, .1973269804, .1973269804)
    interaction = com.Spec(n.Target(3, 1, True), 14, 'OnShell')
    rs = radial.RadialSpec(n.HistogramSpec.at(lp.pmax))
    spec = total.Spec(interaction, rs, use_maxwell_boltzmann=True)
    rule = total.Rule(2, 8, 2, 24, 2)

    @jax.jit
    def predict(removal, sigma):
        return total.predict_rule(fixture['parameters'], lp, radial.RadialParameters(.25, removal),
            medium, spec, 12., 10., rule=rule, maxwell_boltzmann=mb.Parameters(.120, sigma),
            mb_order=8, _boundary_details=True)

    valid, normal_flags = predict(0., .1)
    same, invalid_side_flags = predict(0., 0.)
    invalid, _ = predict(-.001, 0.)
    assert int(valid.value_status[0]) == int(same.value_status[0]) == Status.OK
    assert float(valid.total) == float(same.total)
    assert not int(normal_flags) & int(Boundary.MB_CONSTANT_ACTIVATION)
    assert int(invalid_side_flags) & int(Boundary.MB_CONSTANT_ACTIVATION)
    assert int(invalid.value_status[0]) == Status.INVALID_INPUT


def test_real_ordinary_operator_preserves_individual_histogram_domain_statuses():
    fixture = json.loads(FIXTURE.read_text())
    medium = local.Medium(*fixture['medium'])
    interaction = com.Spec(n.Target(12, 6, False), -14, 'OnShell', True)
    lp = n.LocalParameters(.1005, .09, .2)
    rp = radial.RadialParameters(.25, .025)
    spec = total.Spec(interaction,
        radial.RadialSpec(n.HistogramSpec.at(lp.pmax), 'uniform_volume'),
        momentum_partition='kinematic')
    checked = operators.checked_jacobian(fixture['parameters'], lp, rp, medium,
        spec, .8, 10., coarse=total.Rule(2, 8, 8, 24, 2),
        fine=total.Rule(4, 12, 12, 32, 2), names=('QEL-Ma', 'pmax'))
    assert int(checked.prediction.value_status[0]) == Status.OK
    np.testing.assert_array_equal(checked.status, [Status.OK, Status.UNDEFINED_DERIVATIVE])
    assert np.isfinite(checked.derivative[0]) and checked.derivative[0] != 0
    assert np.isnan(checked.derivative[1])
    with pytest.raises(ValueError, match='derivative failed'):
        checked.jvp([1., 1.])

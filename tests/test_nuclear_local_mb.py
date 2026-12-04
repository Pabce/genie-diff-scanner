import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from genie_diff_scanner.core.contracts import Status
from genie_diff_scanner.models import nuclear_general as n
from genie_diff_scanner.models import nuclear_local_mb as mb
from genie_diff_scanner.models import nuclear_qel_com as com
from genie_diff_scanner.models import nuclear_qel_stationary as stationary
from genie_diff_scanner.models import nuclear_radial as radial

jax.config.update('jax_enable_x64', True)


def _native_moments(center, sigma, upper):
    left, right = sorted((0., upper))
    shift = center - sigma
    norm = 4 / math.sqrt(math.pi) / sigma
    knots = [left, right]
    if norm / math.e > 1:
        roots = []
        for a, b, rising in ((0., 1., True), (1., 60., False)):
            for _ in range(64):
                middle = (a + b) / 2
                below = norm * middle * math.exp(-middle) < 1
                if below == rising:
                    a = middle
                else:
                    b = middle
            roots.append(math.sqrt((a + b) / 2))
        for knot in [shift + sign * sigma * z for z in roots for sign in (-1, 1)]:
            if left < knot < right:
                knots.append(knot)
    knots.sort()

    def moment0(y):
        return math.sqrt(math.pi) * math.erf(y) / 4 - y * math.exp(-y*y) / 2

    def moment1(y):
        return -(1 + y*y) * math.exp(-y*y) / 2

    probability = 0.
    numerator = 0.
    for a, b in zip(knots[:-1], knots[1:]):
        ya, yb = (a - shift) / sigma, (b - shift) / sigma
        ymid = (ya + yb) / 2
        if norm * ymid**2 * math.exp(-ymid**2) >= 1.:
            probability += b - a
            numerator += (b*b - a*a) / 2
        else:
            m0 = moment0(yb) - moment0(ya)
            m1 = moment1(yb) - moment1(ya)
            probability += norm * sigma * m0
            numerator += norm * sigma * (shift * m0 + sigma * m1)
    return probability / (right - left), numerator / probability


@pytest.mark.parametrize('inputs', [(.12, .1, .6), (.12, .1, -.2), (.5, 1., .9)])
def test_saturated_and_unsaturated_native_removal_law(inputs):
    def evaluate(values):
        rule = mb.rule(mb.Parameters(*values[:2]), values[2], order=24)
        return jnp.stack((rule.proposal_acceptance, jnp.dot(rule.weights, rule.removal)))

    x = jnp.array(inputs)
    np.testing.assert_allclose(jax.jit(evaluate)(x), _native_moments(*inputs),
                               rtol=2e-13, atol=2e-14)
    pure = np.asarray(jax.jit(jax.jacfwd(evaluate))(x))
    for column in range(3):
        for step in (3e-6, 1e-6):
            shift = np.eye(3)[column] * step
            native_fd = (np.array(_native_moments(*(x + shift))) -
                         np.array(_native_moments(*(x - shift)))) / (2 * step)
            np.testing.assert_allclose(pure[:, column], native_fd, rtol=2e-7, atol=2e-8)


def test_atom_and_nonterminating_limit():
    accepted = mb.rule(mb.Parameters(.12, .1), 0., order=4)
    assert int(accepted.value_status) == Status.OK
    assert int(accepted.gradient_status) == Status.UNQUALIFIED
    assert int(accepted.acceptance_gradient_status) == Status.UNQUALIFIED
    assert float(jnp.sum(accepted.weights)) == 1.
    absent = mb.rule(mb.Parameters(.1, .1), 0., order=4)
    assert int(absent.value_status) == Status.INVALID_INPUT
    assert bool(jnp.isnan(mb.upper_limit(1., .4, .6)))


def test_atom_has_the_signed_weak_derivative_of_a_smooth_retained_qe_response():
    fixture = (Path(__file__).resolve().parents[1] / 'audit/full-port-execution-2026-10-31'
               / 'nuclear-qel-local/standalone-v1/fixture.json')
    data = json.loads(fixture.read_text())
    nucleus, remnant, isobar, hbarc, pauli_hbarc = data['medium']
    target = n.Target(12, 6, True)
    spec = com.Spec(target, 14)
    kf = n.local_fermi_momentum(0., target, hbarc=hbarc)
    pauli = n.local_fermi_momentum(0., target, hbarc=pauli_hbarc)

    def response(removal):
        state = stationary.State(removal, nucleus, remnant, isobar, kf, kf, pauli)
        return stationary.integral(data['parameters'], state, spec, 12., order=24).total

    controls = mb.Parameters(.12, .1)

    @jax.jit
    def evaluate(upper):
        draw = mb.rule(controls, upper, order=12)
        def contribution(node):
            removal, weight = node
            return jax.lax.cond(weight > 0., lambda: weight*response(removal),
                                lambda: jnp.asarray(0.))

        total = jnp.sum(jax.lax.map(contribution, (draw.removal, draw.weights)))
        return jnp.stack((jnp.dot(draw.weights, draw.removal), draw.proposal_acceptance,
                          total))

    y = (controls.sigma-controls.center) / controls.sigma
    accept_slope = (4 / math.sqrt(math.pi) / controls.sigma**2 *
                    2*y*(1-y*y)*math.exp(-y*y))
    expected = np.array([.5, accept_slope/2, float(jax.grad(response)(0.))/2])
    np.testing.assert_allclose(jax.jacfwd(evaluate)(0.), expected, rtol=3e-13, atol=0.)
    nominal = evaluate(0.)
    for sign in (-1, 1):
        h = sign * 2e-5
        full = (evaluate(h) - nominal) / h
        half = (evaluate(h/2) - nominal) / (h/2)
        np.testing.assert_allclose(2*half-full, expected, rtol=2e-7, atol=0.)


def test_atom_distinguishes_a_clipped_acceptance_kink_from_the_normalized_law():
    sigma = math.exp(math.log(4) - math.log(math.pi)/2 - (.25 - math.log(.25)))
    parameters = mb.Parameters(sigma/2, sigma)
    exact = mb.rule(parameters, 0., order=12)
    assert int(exact.value_status) == Status.OK
    assert int(exact.gradient_status) == Status.UNQUALIFIED
    assert int(exact.acceptance_gradient_status) == Status.UNDEFINED_DERIVATIVE
    assert float(exact.proposal_acceptance) == 1.
    for step in (1e-4, 3e-5):
        lower = mb.rule(parameters, -step, order=12)
        upper = mb.rule(parameters, step, order=12)
        assert float(lower.proposal_acceptance) < 1.
        assert float(upper.proposal_acceptance) == pytest.approx(1., abs=2e-15)
        assert float(jnp.dot(lower.weights, lower.removal)) / (-step) == pytest.approx(.5, rel=2e-4)
        assert float(jnp.dot(upper.weights, upper.removal)) / step == pytest.approx(.5, rel=2e-14)


def test_saturation_roots_and_first_derivative_at_onset():
    sigma = .1
    norm = 4 / (math.sqrt(math.pi) * sigma)
    saturated, roots = mb._saturation_roots(math.log(norm))
    assert bool(saturated)
    lo, hi = map(float, roots)
    assert lo < 1 < hi
    for root in (lo, hi):
        assert norm * root**2 * math.exp(-root**2) == pytest.approx(1., rel=3e-14)

    threshold = 4 / (math.sqrt(math.pi) * math.e)
    center, upper = .12, .8

    def acceptance(sigma):
        return mb.rule(mb.Parameters(center, sigma), upper, order=32).proposal_acceptance

    result = mb.rule(mb.Parameters(center, threshold), upper, order=32)
    assert int(result.value_status) == Status.OK
    assert int(result.gradient_status) == Status.UNQUALIFIED
    derivative = float(jax.grad(acceptance)(threshold))
    at_boundary = _native_moments(center, threshold, upper)[0]
    for sign in (-1., 1.):
        # The newly clipped area has leading order |h|**(3/2).
        # Extrapolating in sqrt(h) removes its effect in a one-sided slope.
        h = 1e-5
        slope = lambda h: (_native_moments(center, threshold + sign*h, upper)[0] -
                           at_boundary) / (sign * h)
        extrapolated = 2 * slope(h / 4) - slope(h)
        assert extrapolated == pytest.approx(derivative, rel=2e-4, abs=2e-6)


def test_exact_histogram_does_not_condition_on_replacement_acceptance():
    target = n.Target(12, 6, True)
    spec = radial.RadialSpec(n.HistogramSpec.at(1.0005), momentum_dependent=True)
    local = n.LocalParameters(1.0005, .99037, .2)
    rp = radial.RadialParameters(1.4, .004)
    nucleus = 11.1748631
    mass = .939565413
    result, _, probability = mb.momentum_rule(local, rp, target, mass, 1.3, spec,
        nucleus_mass=nucleus, bound_replacement=False, order=8)
    assert bool(result.valid)
    assert float(probability) == 0.
    assert float(jnp.sum(result.weights)) == pytest.approx(1., abs=2e-14)
    assert bool(jnp.any((result.weights > 0.) & (result.removal < 0.)))
    ordinary, _, invalid = mb.momentum_rule(local, rp, target, mass, 1.3, spec,
        nucleus_mass=nucleus, bound_replacement=True, order=8)
    assert not bool(ordinary.valid)
    assert float(invalid) > 0.


def test_signed_latent_support_splits_preserve_histogram_moments_and_shape_tangents():
    target = n.Target(12, 6, True)
    spec = radial.RadialSpec(n.HistogramSpec.at(1.0005), momentum_dependent=True)
    controls = n.LocalParameters(1.0005, .99037, .2)
    rp = radial.RadialParameters(1.4, .004)
    nucleus, mass = 11.1748631, .939565413

    def moments(shape):
        rule, _, invalid = mb.momentum_rule(controls, rp, target, mass, 0., spec,
            nucleus_mass=nucleus, bound_replacement=False, order=8,
            replacement_parameters=mb.Parameters(*shape), removal_edges=jnp.array([.03, .1]))
        values = jnp.stack((jnp.sum(rule.weights), jnp.dot(rule.weights, rule.momentum),
                            jnp.dot(rule.weights, rule.momentum**2)))
        upper = mb.upper_limit(nucleus, mass, rule.momentum)
        active = (rule.removal < 0.) & (rule.weights > 0.)
        valid = rule.valid & (invalid == 0.) & jnp.any(active & (upper < 0.)) & jnp.any(active & (upper > 0.))
        return values, valid

    shape = jnp.asarray([.12, .10])
    result, valid = jax.jit(moments)(shape)
    histogram = n.local_histogram(controls, n.local_fermi_momentum(0., target), spec.histogram)
    expected = [1., n.momentum_moment(histogram, 1), n.momentum_moment(histogram, 2)]
    assert bool(valid)
    np.testing.assert_allclose(result, expected, rtol=2e-14, atol=0.)
    jacobian = jax.jit(jax.jacrev(lambda x: moments(x)[0]))(shape)
    np.testing.assert_allclose(jacobian, 0., atol=3e-13)

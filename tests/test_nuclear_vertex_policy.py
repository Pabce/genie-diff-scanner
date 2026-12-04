import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from genie_diff_scanner.models import nuclear_general as n
from genie_diff_scanner.models import nuclear_vertex_policy as vertex
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre

jax.config.update('jax_enable_x64', True)


def _native_height(target, r0):
    size, shape = n.density_parameters(target)[1]
    radius = r0 * target.a**(1/3)

    def g(r):
        y = (r / size)**2
        return r * r * (1 + shape * y) * math.exp(-y) / ((5.568 + 8.353 * shape) * size**3)

    r, largest = 0., 0.
    while r < 3 * radius:
        largest = max(largest, g(r))
        r += radius / 40
    return largest * 1.2


def test_native_vertex_grid_can_clip_the_density_law():
    target = n.Target(12, 6, True)
    for r0, expected in ((1.4, False), (80., True)):
        envelope = jax.jit(lambda x: vertex.realistic_envelope(x, target))(r0)
        assert bool(envelope.valid) and bool(envelope.clipped) == expected
        assert float(envelope.height) == pytest.approx(_native_height(target, r0), rel=3e-15)
        if expected:
            for radius in (envelope.left, envelope.right):
                g = radius**2 * n.density(radius, target)
                assert float(g) == pytest.approx(float(envelope.height), rel=5e-14)


def test_clipped_normalization_and_live_envelope_derivatives():
    target = n.Target(12, 6, True)
    gauss = gauss_legendre(96)

    def evaluate(r0):
        envelope = vertex.realistic_envelope(r0, target)
        end = 3 * r0 * target.a**(1/3)
        radius, weights, norm = vertex.clipped_rule(jnp.array([0., end]), target, gauss, envelope)
        return jnp.stack((norm, jnp.dot(weights, radius**2)))

    jitted = jax.jit(evaluate)
    x = 80.
    value = jitted(x)
    derivative = jax.jit(jax.jacfwd(evaluate))(x)
    assert np.all(np.isfinite(value))
    assert np.all(np.abs(derivative) > 0.)
    np.testing.assert_allclose(jax.jit(jax.jacrev(evaluate))(x), derivative, rtol=2e-13)
    for h in (1e-3, 3e-4):
        difference = (jitted(x + h) - jitted(x - h)) / (2 * h)
        np.testing.assert_allclose(derivative, difference, rtol=1e-7, atol=2e-12)


def test_clipping_onset_has_a_first_derivative_and_clipped_grid_tie_has_two_slopes():
    target = n.Target(12, 6, True)
    gauss = gauss_legendre(32)
    size, shape = n.density_parameters(target)[1]
    speed = target.a**(1/3) / 40
    constant = 1 / ((5.568 + 8.353 * shape) * size)
    peak_u = (2 * shape - 1 + math.sqrt(1 + 4 * shape**2)) / (2 * shape)
    peak_r = size * math.sqrt(peak_u)

    def weight(r):
        u = (r / size)**2
        return constant * u * (1 + shape * u) * math.exp(-u)

    def slope(r):
        u = (r / size)**2
        return constant * (1 + (2 * shape - 1) * u - shape * u**2) * math.exp(-u) * 2*r / size**2

    def crossing(left, right, positive):
        for _ in range(64):
            mid = (left + right) / 2
            if positive(mid):
                left = mid
            else:
                right = mid
        return (left + right) / 2

    @jax.jit
    def evaluate(r0):
        envelope = vertex.realistic_envelope(r0, target)
        rmax = 3 * r0 * target.a**(1/3)
        edges = jnp.concatenate((jnp.arange(31.), jnp.atleast_1d(rmax)))
        _, _, norm = vertex.clipped_rule(edges, target, gauss, envelope)
        return envelope, norm

    onset = crossing(40., 80., lambda r0: 1.2*weight(r0*speed) > weight(peak_r))
    peak_curvature = (constant * (2*shape*peak_u + 1 - 2*shape) * math.exp(-peak_u)
                      * (2*peak_r / size**2)**2)
    at_onset, nominal = evaluate(onset)
    assert not bool(at_onset.derivative_boundary)
    for h in (1e-3, 2.5e-4):
        before, z_before = evaluate(onset - h)
        after, z_after = evaluate(onset + h)
        assert not bool(before.clipped) and bool(after.clipped)
        assert not bool(before.derivative_boundary) and not bool(after.derivative_boundary)
        assert float(z_before) == pytest.approx(float(nominal), abs=4e-16)
        deficit = weight(peak_r) - float(after.height)
        expected_loss = 4/3 * deficit * math.sqrt(2 * deficit / peak_curvature)
        assert float(nominal - z_after) == pytest.approx(expected_loss, rel=8e-5)
    assert float(jax.grad(lambda x: evaluate(x)[1])(onset - 1e-4)) == pytest.approx(0., abs=1e-15)

    tie = crossing(.5/speed, peak_r/speed,
                   lambda r0: weight(2*r0*speed) > weight(r0*speed))
    envelope, norm = evaluate(tie)
    assert bool(envelope.clipped)
    clipped_width = float(envelope.right - envelope.left)
    h = 1e-5
    for sign, index in ((-1, 2), (1, 1)):
        actual = (evaluate(tie + sign*h)[1] - norm) / (sign*h)
        expected = 1.2 * index * speed * slope(index*tie*speed) * clipped_width
        assert float(actual) == pytest.approx(expected, rel=4e-6)

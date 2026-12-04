"""Realistic VertexGenerator rejection-envelope measure for nuclear QE."""
from typing import NamedTuple
import math

import jax
import jax.numpy as jnp

from . import nuclear_general as nuclear
from . import nuclear_radial_cell_mass as cells


class Envelope(NamedTuple):
    height: object
    clipped: object
    left: object
    right: object
    valid: object
    derivative_boundary: object


def _density_peak(target):
    kind, (size, shape) = nuclear.density_parameters(target)
    if kind == 'mho':
        u = 2 / (1 - 2 * shape + math.sqrt(1 + 4 * shape * shape))
        return size * math.sqrt(u)
    # The Woods–Saxon log slope changes sign where
    # r * logistic((r-size)/shape) == 2*shape. The left-hand side increases.
    lo, hi = 0., max(4 * shape, size + 8 * shape)
    for _ in range(64):
        mid = (lo + hi) / 2
        if mid / (1 + math.exp(-(mid - size) / shape)) < 2 * shape:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def realistic_envelope(r0, target):
    """Finite source-order grid and two exact clipping-shell equations."""
    radius = r0 * target.a**(1 / 3)
    end = 3 * radius
    step = jax.lax.optimization_barrier(radius / 40)

    def density(r):
        return r * r * nuclear.density(r, target)

    def grid(r, _):
        value = jnp.where(r < end, density(r), 0.)
        return jax.lax.optimization_barrier(r + step), value

    _, samples = jax.lax.scan(grid, jnp.zeros_like(step), xs=None, length=121)
    maximum = jnp.max(samples)
    height = 1.2 * maximum
    peak = jnp.minimum(jnp.asarray(_density_peak(target)), end)
    peak_density = density(peak)
    valid = ((r0 > 0) & jnp.isfinite(r0) & (step > 0) & (height > 0) &
             jnp.isfinite(height) & jnp.isfinite(peak_density))
    clipped = valid & (peak_density > height)

    def roots():
        def residual(r):
            return density(r) - height

        def solve(left, right, rising):
            def bisect(function, initial):
                def step(_, interval):
                    lo, hi = interval
                    mid = (lo + hi) / 2
                    below = function(mid) < 0.
                    move_left = below if rising else ~below
                    return jnp.where(move_left, mid, lo), jnp.where(move_left, hi, mid)
                lo, hi = jax.lax.fori_loop(0, 64, step, (left, right))
                return (lo + hi) / 2

            return jax.lax.custom_root(residual, (left + right) / 2, bisect,
                                       lambda linear, value: value / linear(jnp.ones_like(value)))

        left = solve(jnp.zeros_like(end), peak, True)
        right = jax.lax.cond(density(end) < height, lambda: solve(peak, end, False),
                             lambda: end)
        return left, right

    left, right = jax.lax.cond(clipped, roots, lambda: (jnp.zeros_like(end), jnp.zeros_like(end)))
    tied = jnp.count_nonzero(samples == maximum) > 1
    # At onset the clipped interval opens with square-root width and
    # first-order height deficit. Its integrated loss has zero first slope.
    boundary = clipped & tied
    return Envelope(height, clipped, left, right, valid, boundary)


def clipped_rule(boundaries, target, gauss, envelope):
    """Integrate the accepted radial law on the vertex and histogram shells."""
    kind, (size, shape) = nuclear.density_parameters(target)
    if kind == 'mho':
        tail_grid = size * jnp.array([2., 3., 4., 6., 9., 14., 22., 32.])
    else:
        tail_grid = size + shape * jnp.array([4., 8., 12., 16., 24., 32., 48., 64.])
    # These points resolve the declining density in a long final shell.
    # They divide the rule without altering either physical boundary.
    tail_grid = jnp.where(envelope.clipped, jnp.minimum(tail_grid, boundaries[-1]), 0.)
    edges = jnp.sort(jnp.concatenate((boundaries,
        jnp.asarray([envelope.left, envelope.right]), tail_grid)))
    width = jnp.diff(edges)
    radius = edges[:-1, None] + width[:, None] * gauss.nodes
    desired = radius**2 * nuclear.density(radius, target)
    accepted = jnp.where(envelope.clipped, jnp.minimum(desired, envelope.height), desired)
    weight = width[:, None] * gauss.weights * accepted
    if kind == 'mho':
        on_plateau = (edges[:-1] >= envelope.left) & (edges[1:] <= envelope.right)
        exact = jnp.where(on_plateau, width * envelope.height,
                          cells.interval_mass(edges[:-1], edges[1:], target))
        # Use normalized within-shell weights before multiplying by the mass.
        # Dividing by the sampled mass would square a tiny tail denominator
        # in the tangent even when both the mass and its derivative are finite.
        safe_radius = jnp.where(radius > 0., radius, 1.)
        u = (safe_radius / size)**2
        log_density = 2 * jnp.log(safe_radius) + jnp.log1p(shape * u) - u
        log_density = jnp.where(on_plateau[:, None], 0., log_density)
        within_shell = jax.nn.softmax(jnp.log(gauss.weights) + log_density, axis=-1)
        weight = jnp.where(envelope.clipped, exact[:, None] * within_shell, weight)
    normalization = jnp.sum(weight)
    valid = envelope.valid & (normalization > 0.) & jnp.isfinite(normalization)
    return (radius.reshape(-1),
            jnp.where(valid, weight.reshape(-1) / jnp.where(valid, normalization, 1.), jnp.nan),
            jnp.where(valid, normalization, jnp.nan))

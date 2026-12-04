"""Continuous vertex-support derivative of the normalized LocalFGM fold."""

from typing import NamedTuple

import jax.numpy as jnp
from jax.scipy.special import gammainc

from . import nuclear_general as nuclear
from . import nuclear_radial as radial
from ..core.contracts import Status
from ..numerics.moving_boundary import gauss_legendre


class Boundary(NamedTuple):
    derivative: object
    status: object
    radius: object
    normalization: object
    coefficient: object


def vertex_normalization(target, radial_spec, radius, *, woods_saxon_order=128):
    """Mass of the unnormalized native ordinary vertex law up to radius."""
    if radial_spec.method == 'uniform_volume':
        return radius**3 / 3
    kind, (size, shape) = nuclear.density_parameters(target)
    if kind == 'mho':
        u = (radius / size)**2
        integral = jnp.sqrt(jnp.pi) * (
            gammainc(1.5, u) / 4 + 3 * shape * gammainc(2.5, u) / 8)
        return integral / (5.568 + 8.353 * shape)
    rule = gauss_legendre(woods_saxon_order)
    # Split at the half-density radius to retain the same scale for the
    # central profile and its exponentially decreasing outer tail.
    center = jnp.minimum(radius, size)
    inside = center * rule.nodes
    outside = center + (radius - center) * rule.nodes
    return (center * jnp.dot(rule.weights, inside**2 * nuclear.density(inside, target)) +
            (radius - center) * jnp.dot(rule.weights, outside**2 * nuclear.density(outside, target)))


def normalized_boundary(local, radial_parameters, target, radial_spec, average,
                        endpoint, *, local_hbarc=.1973269804, woods_saxon_order=128):
    """Leibniz derivative at the moving upper support of the continuous mean.

    The caller supplies the fold and fixed-radius endpoint Predictions from
    independently refined inner rules. Their difference, rather than a
    finite-rule moving-node derivative, enters the derivative at the boundary.
    """
    radius = radial.radius_limit(radial_parameters, target, radial_spec)
    radius_speed = target.a**(1 / 3) * (3 if radial_spec.method == 'density' else 1)
    norm = vertex_normalization(target, radial_spec, radius, woods_saxon_order=woods_saxon_order)
    density = nuclear.density(radius, target) if radial_spec.method == 'density' else 1.
    coefficient = radius**2 * density * radius_speed / jnp.where(norm > 0, norm, 1.)
    derivative = coefficient * (endpoint.values[0] - average.values[0])
    a, b = average.value_status[0], endpoint.value_status[0]
    accepted_a = (a == Status.OK) | (a == Status.PHYSICAL_ZERO)
    accepted_b = (b == Status.OK) | (b == Status.PHYSICAL_ZERO)
    kf = nuclear.local_fermi_momentum(radius, target, hbarc=local_hbarc)
    fills = nuclear._native_fill_grid(jnp.asarray(local.pmax), radial_spec.histogram)
    # At a fill crossing the one-sided limits of the conditional response
    # may differ. Neighboring regular cells retain their exact fill law.
    crossing = jnp.any((kf == fills[1:]) & (fills[1:] < local.pmax))
    valid = ((radius > 0) & (norm > 0) & jnp.isfinite(norm) &
             jnp.isfinite(radius) & jnp.isfinite(coefficient))
    status = jnp.where(~valid, Status.INVALID_INPUT,
        jnp.where(~accepted_a, a, jnp.where(~accepted_b, b,
        jnp.where(crossing, Status.UNDEFINED_DERIVATIVE, Status.OK))))
    return Boundary(jnp.where(status == Status.OK, derivative, jnp.nan),
                    status, radius, norm, coefficient)

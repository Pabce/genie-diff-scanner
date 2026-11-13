"""Closed MHO and uniform-volume masses on the live nuclear radial shells."""
from functools import partial

import jax
import jax.numpy as jnp
from jax.scipy.special import gammainc, gammaincc

from . import nuclear_general as nuclear
from ..numerics.moving_boundary import gauss_legendre


def _density(radius, size, shape):
    u = (radius / size)**2
    return (1 + shape * u) * jnp.exp(-u) / ((5.568 + 8.353 * shape) * size**3)


@partial(jax.custom_jvp, nondiff_argnums=(2, 3))
def _mho_interval(left, right, size, shape):
    a, b = (left / size)**2, (right / size)**2

    def gamma_difference(index):
        return jnp.where(a > 1., gammaincc(index, a) - gammaincc(index, b),
                         gammainc(index, b) - gammainc(index, a))

    analytic = jnp.sqrt(jnp.pi) * (gamma_difference(1.5) / 4 +
                  3 * shape * gamma_difference(2.5) / 8) / (5.568 + 8.353 * shape)
    # This equivalent local representation limits cancellation when both
    # endpoints have almost the same special-function value.
    rule = gauss_legendre(8)
    width = right - left
    samples = left[..., None] + width[..., None] * rule.nodes
    short_interval = width * jnp.sum(rule.weights * samples**2 *
                                     _density(samples, size, shape), axis=-1)
    return jnp.where(width <= 1e-5 * size, short_interval, analytic)


@_mho_interval.defjvp
def _mho_interval_jvp(size, shape, primals, tangents):
    left, right = primals
    dl, dr = tangents
    mass = _mho_interval(left, right, size, shape)
    derivative = right**2 * _density(right, size, shape) * dr - left**2 * _density(left, size, shape) * dl
    return mass, derivative


def interval_mass(left, right, target, *, method='density'):
    """Return unnormalized shell mass and its live endpoint derivative."""
    left, right = jnp.asarray(left), jnp.asarray(right)
    if method == 'uniform_volume':
        return (right - left) * (left**2 + left * right + right**2) / 3
    kind, (size, shape) = nuclear.density_parameters(target)
    if kind != 'mho':
        raise NotImplementedError('Closed shell masses require MHO or uniform volume')
    return _mho_interval(left, right, size, shape)

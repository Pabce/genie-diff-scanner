"""Scalar integrals over one moving join, using transformed Gauss nodes.

This handles a single resolved boundary, not boundary discovery or changing
numbers of support intervals. Integrands must be smooth and finite on their
respective intervals. Order refinement is the caller's responsibility.
"""
from typing import Callable, NamedTuple
import jax
import jax.numpy as jnp
import numpy as np

OK = 0
TOPOLOGY_BOUNDARY = 1
INVALID_DOMAIN = 2


class Rule(NamedTuple):
    nodes: jax.Array
    weights: jax.Array


class IntegralResult(NamedTuple):
    value: jax.Array
    status: jax.Array


def gauss_legendre(order: int) -> Rule:
    """Construct fixed nodes on [0, 1]; call outside tracing/compilation."""
    if not jax.config.x64_enabled:
        raise RuntimeError('Enable jax_enable_x64 before constructing quadrature')
    if isinstance(order, bool) or not isinstance(order, int) or order < 2:
        raise ValueError('Quadrature order must be an integer >= 2')
    x, w = np.polynomial.legendre.leggauss(order)
    return Rule(jnp.asarray((x+1)/2), jnp.asarray(w/2))


def interval_integral(fn: Callable, lower, upper, rule: Rule):
    """Integrate a scalar smooth function over an ordered interval.

    Equal endpoints give zero without evaluating fn. The nonempty branch
    differentiates both transformed nodes and the interval-width Jacobian.
    Lower <= upper and finite endpoints are preconditions of this primitive.
    """
    width = upper-lower
    return jax.lax.cond(
        width > 0,
        lambda: width*jnp.dot(rule.weights, jax.vmap(fn)(lower+width*rule.nodes)),
        lambda: jnp.asarray(0., dtype=jnp.float64),
    )


def split_integral(left: Callable, right: Callable, lower, upper, cut, rule: Rule) -> IntegralResult:
    """Integrate left below cut and right above cut, with explicit status.

    Exterior cuts have a stable zero cut derivative. At cut == an endpoint,
    topology changes: the value is supplied, but derivative users must reject
    TOPOLOGY_BOUNDARY. INVALID_DOMAIN supplies NaN. Equality is exact; scientific
    tolerances for nearby boundaries belong to the calling model.
    """
    valid = jnp.isfinite(lower) & jnp.isfinite(upper) & jnp.isfinite(cut) & (upper > lower)
    def evaluate():
        middle = jnp.clip(cut, lower, upper)
        return interval_integral(left, lower, middle, rule) + interval_integral(right, middle, upper, rule)
    value = jax.lax.cond(valid, evaluate, lambda: jnp.asarray(jnp.nan, dtype=jnp.float64))
    status = jnp.where(~valid, INVALID_DOMAIN,
                       jnp.where((cut == lower) | (cut == upper), TOPOLOGY_BOUNDARY, OK))
    return IntegralResult(value, status)

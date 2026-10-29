"""Analytic test model of a RES/DIS-like join, NOT a G21 cross section.

The low side has a Lorentzian plus suppressed exponential continuum; the high
side has the full continuum. Parameterized conditional normalization is kept
inside the graph. Shape parameters use GeV-based coordinates; outputs are
arbitrary test units and must not be compared to experimental cross sections.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from .moving_boundary import INVALID_DOMAIN, IntegralResult, Rule, split_integral


class Parameters(NamedTuple):
    res_scale: float = 3.
    dis_scale: float = 2.
    nrb_scale: float = 0.6
    mass: float = 1.23
    width: float = 0.08
    slope: float = 0.7
    wcut: float = 1.7
    suppression: float = 0.35
    total_rate: float = 4.2


def low_shape(w, p: Parameters):
    resonance = p.width / (jnp.pi*((w-p.mass)**2+p.width**2))
    continuum = jnp.exp(-p.slope*w)
    return p.res_scale*resonance + p.dis_scale*p.nrb_scale*p.suppression*continuum


def high_shape(w, p: Parameters):
    return p.dis_scale*jnp.exp(-p.slope*w)


def joined_integral(p: Parameters, lower, upper, rule: Rule) -> IntegralResult:
    valid = jnp.all(jnp.isfinite(jnp.asarray(p))) & (p.width > 0) & (p.slope > 0)
    valid &= (p.res_scale >= 0) & (p.dis_scale >= 0) & (p.nrb_scale >= 0)
    valid &= (p.suppression >= 0) & (p.total_rate >= 0)
    result = split_integral(lambda w: low_shape(w, p), lambda w: high_shape(w, p),
                            lower, upper, p.wcut, rule)
    return IntegralResult(jnp.where(valid, result.value, jnp.nan),
                          jnp.where(valid, result.status, INVALID_DOMAIN))


def normalized_bin(p: Parameters, bin_lower, bin_upper, domain_lower, domain_upper, rule: Rule) -> IntegralResult:
    """Rate times bin probability; both shape integrals are differentiable."""
    num = joined_integral(p, bin_lower, bin_upper, rule)
    den = joined_integral(p, domain_lower, domain_upper, rule)
    valid = (bin_lower >= domain_lower) & (bin_upper <= domain_upper) & (den.value > 0)
    status = jnp.maximum(num.status, den.status)
    status = jnp.where(valid, status, INVALID_DOMAIN)
    return IntegralResult(jnp.where(status != INVALID_DOMAIN, p.total_rate*num.value/den.value, jnp.nan), status)


def bin_value_and_grad(p: Parameters, bin_lower, bin_upper, domain_lower, domain_upper, rule: Rule):
    """Reject all invalid/endpoint gradients, including JAX's clip convention."""
    p = jax.tree.map(lambda x: jnp.asarray(x, dtype=jnp.float64), p)
    def f(parameters):
        value, status = normalized_bin(parameters, bin_lower, bin_upper, domain_lower, domain_upper, rule)
        return value, status
    (value, status), gradient = jax.value_and_grad(f, has_aux=True)(p)
    gradient = jax.tree.map(lambda x: jnp.where(status == 0, x, jnp.nan), gradient)
    return IntegralResult(value, status), gradient

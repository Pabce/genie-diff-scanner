"""Developing equation-defined regular Smith--Moniz threshold geometry.

This solves the native overlap equations, not the finite-tolerance DMINFC
midpoint approximation. Native default numerical thresholds/fallbacks remain
separate. The public result has no numerical/gradient qualification status.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp


class Threshold(NamedTuple):
    value: object
    valid: object
    branch: object  # 0 nuclear analytic, 1 bound analytic, 2 corrected root
    tie: object
    missing_bracket: object


def _cm(x, energy):
    mi, mf, mt, ml, kf, er, mr = x
    ss = mt*mt+2*energy*mt
    root = jnp.sqrt(ss)
    en = (ss-mt*mt)/(2*root)
    el = (ss+ml*ml-(mr+mf)**2)/(2*root)
    rad = el*el-ml*ml
    momentum = jnp.where(rad > 0, jnp.sqrt(jnp.where(rad > 0, rad, 1.)), 0.)
    return 2*en*(el-momentum)-ml*ml, 2*en*(el+momentum)-ml*ml


def _gap(x, energy, q2):
    mi, mf, mt, ml, kf, er, mr = x
    u = jnp.sqrt(mi*mi+kf*kf)-er
    b = u*u-kf*kf
    a = (q2+mf*mf-b)/2
    return ((a*u-kf*jnp.sqrt(a*a+b*q2))/b
            -energy*q2/(q2+ml*ml)+(q2+ml*ml)/(4*energy))


def _slope(x, energy, q2):
    mi, mf, mt, ml, kf, er, mr = x
    u = jnp.sqrt(mi*mi+kf*kf)-er
    b = u*u-kf*kf
    a = (q2+mf*mf-b)/2
    return ((u-kf*(a+b)/jnp.sqrt(a*a+b*q2))/(2*b)
            -energy*ml*ml/(q2+ml*ml)**2+1/(4*energy))


def _minimum_location(x, energy):
    low, high = _cm(x, energy)
    def interior(_):
        def step(_, bracket):
            a, b = bracket
            middle = (a+b)/2
            left = _slope(x, energy, middle) < 0
            return jnp.where(left, middle, a), jnp.where(left, b, middle)
        a, b = jax.lax.fori_loop(0, 80, step, (low, high))
        return (a+b)/2
    lower = _slope(x, energy, low) >= 0
    upper = _slope(x, energy, high) <= 0
    q = jax.lax.cond(lower, lambda _: low,
                     lambda _: jax.lax.cond(upper, lambda _: high, interior, None), None)
    return q, jnp.where(lower, 0, jnp.where(upper, 1, 2))


@jax.custom_jvp
def _minimum_gap(x, energy):
    q, _ = _minimum_location(x, energy)
    return _gap(x, energy, q)


def _minimum_gap_partials(x, energy):
    q, branch = _minimum_location(x, energy)
    # Envelope theorem at an interior stationary point. At an endpoint, the
    # CM boundary remains live and contributes f_q*dq. No physical dependency
    # is detached; exact changes of active constraints are separately excluded.
    gx, ge = jax.jacfwd(lambda y, e: _gap(y, e, q), argnums=(0, 1))(x, energy)
    bx, be = jax.jacfwd(lambda y, e: jnp.stack(_cm(y, e)), argnums=(0, 1))(x, energy)
    endpoint = jnp.minimum(branch, 1)
    bx = jnp.where(branch < 2, bx[endpoint], jnp.zeros_like(x))
    be = jnp.where(branch < 2, be[endpoint], jnp.asarray(0., dtype=x.dtype))
    slope = _slope(x, energy, q)
    return gx+slope*bx, ge+slope*be


@_minimum_gap.defjvp
def _minimum_gap_jvp(primals, tangents):
    x, energy = primals
    tx, te = tangents
    gx, ge = _minimum_gap_partials(x, energy)
    # Keep the tangent expression explicitly linear. Nested conditionals over
    # a JVP closure cannot be transposed by the pinned JAX batched reverse rule.
    return _minimum_gap(x, energy), jnp.dot(gx, tx)+ge*te


@jax.custom_jvp
def _correction(x, lower):
    def step(_, bracket):
        lo, hi = bracket
        middle = (lo+hi)/2
        positive = _minimum_gap(x, middle) > 0
        return jnp.where(positive, middle, lo), jnp.where(positive, hi, middle)
    low, high = jax.lax.fori_loop(0, 80, step, (lower, jnp.asarray(50., dtype=x.dtype)))
    return (low+high)/2


@_correction.defjvp
def _correction_jvp(primals, tangents):
    x, lower = primals
    tx, _ = tangents
    energy = _correction(x, lower)
    gx, ge = _minimum_gap_partials(x, energy)
    return energy, -jnp.dot(gx, tx)/ge


def threshold(medium, residual_mass):
    """Equation-defined threshold on a regular endothermic nuclear branch.

    Scalar, finite positive masses/kF and nonnegative removal are required,
    with U>0, b>0, Mt>U, Mr+Mf>Mt and analytic lower threshold <50 GeV.
    Native nonbracketing fallback, exothermic and free branches are unsupported.
    Ties and numerical acceptance must be checked by the caller. This function
    does not declare the native finite-tolerance threshold numerically exact.
    """
    x = jnp.asarray((*medium, residual_mass), dtype=jnp.float64)
    if x.shape != (7,):
        raise ValueError('Scalar medium and residual mass required')
    mi, mf, mt, ml, kf, er, mr = x
    u = jnp.sqrt(mi*mi+kf*kf)-er
    b = u*u-kf*kf
    w = mr+mf
    valid = (jnp.all(jnp.isfinite(x)) & (mi>0) & (mf>0) & (mt>0)
             & (ml>0) & (kf>0) & (er>=0) & (mr>0) & (u>0)
             & (b>0) & (mt>u) & (w>mt))
    # Invalid inputs never gain acceptance through this inactive safe state.
    fallback = jnp.asarray((.94, .939, 11.17, .105, .22, .02, 10.25))
    y = jnp.where(valid, x, fallback)
    mi, mf, mt, ml, kf, er, mr = y
    u = jnp.sqrt(mi*mi+kf*kf)-er
    b = u*u-kf*kf
    w = mr+mf
    nuclear = ((w+ml)**2-mt*mt)/(2*mt)
    bound = ((mf+ml)**2-b)/(2*(u+kf))
    base = jnp.maximum(nuclear, bound)
    nuclear_dominates = nuclear >= bound
    q_nuclear = ml*(w-mt*mt/(w+ml))
    q_bound = ml*(mf-b/(mf+ml))
    # The bound tangent is tested only above the nuclear opening, avoiding
    # an unphysical CM state in an inactive analytic branch.
    low, high = _cm(y, base)
    gap_nuclear = _gap(y, nuclear, q_nuclear)
    nuclear_ok = gap_nuclear <= 0
    bound_ok = (q_bound >= low) & (q_bound <= high) & (q_bound > 0)
    analytic = jnp.where(nuclear_dominates, nuclear_ok, bound_ok)
    regular = (base>0) & (base<50) & (q_nuclear>0) & jnp.isfinite(base)
    correction_needed = valid & regular & ~analytic
    bracket = jax.lax.cond(correction_needed,
                          lambda _: (_minimum_gap(y, base)>0) & (_minimum_gap(y, 50.)<0),
                          lambda _: jnp.asarray(True), None)
    value = jax.lax.cond(correction_needed & bracket,
                         lambda _: _correction(y, base), lambda _: base, None)
    branch = jnp.where(analytic, jnp.where(nuclear_dominates, 0, 1), 2)
    tie = ((nuclear==bound)
           | jnp.where(nuclear_dominates, gap_nuclear==0,
                       (q_bound==low) | (q_bound==high)))
    accepted = valid & regular & bracket & jnp.isfinite(value)
    return Threshold(jnp.where(accepted, value, jnp.nan), accepted, branch,
                     accepted & tie, valid & regular & ~bracket)

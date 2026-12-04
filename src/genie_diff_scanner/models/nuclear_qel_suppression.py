"""Pinned GENIE/NeuGEN analytic Fermi-gas QE suppression dependency.

This module does not average nuclear states or supply a selected QE total.
It preserves RQEFG_generic, FmI1, FmI2 and FmArea algebra from NuclearUtils.cxx
(GENIE Collaboration, pinned b230cbdd). Fermi momenta are explicit live inputs;
resolving LocalFGM versus XML-table values belongs to a separate provider.
"""
from typing import NamedTuple
import jax.numpy as jnp
from genie_diff_scanner.core.contracts import Status


class SuppressionResult(NamedTuple):
    value: object
    value_status: object
    gradient_status: object


def _fmi2(alpha, beta, a, b, kfi):
    # Neutral divisions on inactive branches are required for reverse/vmap AD.
    sa = jnp.where(a > 0, a, kfi)
    sb = jnp.where(b > 0, b, kfi)
    tail = beta*(1/sa-1/sb)
    core = alpha/3*(b**3-a**3)
    mixed = alpha/3*(kfi**3-a**3)+beta*(1/kfi-1/sb)
    return jnp.where(kfi < a, tail, jnp.where(kfi > b, core, mixed))


def _fmi1(alpha, beta, a, b, kfi, kff, q):
    sa = jnp.where(a > 0, a, kfi)
    sb = jnp.where(b > 0, b, kfi)
    k = kff*kff-q*q
    tail = -beta*k/(4*q)*(1/(sa*sa)-1/(sb*sb))+beta/(2*q)*jnp.log(sb/sa)
    core = -k*alpha/(4*q)*(b*b-a*a)+alpha/(8*q)*(b**4-a**4)
    mixed = (-alpha*k/(4*q)*(kfi*kfi-a*a)+alpha/(8*q)*(kfi**4-a**4)
             -beta*k/(4*q)*(1/(kfi*kfi)-1/(sb*sb))+beta/(2*q)*jnp.log(sb/kfi))
    f = jnp.where(kfi < a, tail, jnp.where(kfi > b, core, mixed))
    return _fmi2(alpha,beta,a,b,kfi)+f


def rqefg(q2, mass, initial_fermi_momentum, final_fermi_momentum, *,
          pmax=.5, qualify_tail_upper_roundoff=False):
    """Native suppression for positive physical Q², with explicit domain status.

    GENIE's helper receives negative invariant q²; this API takes Q² >= 0.
    The supported Fermi-gas domain is 0 < kFi <= pmax, 0 <= kFf <= pmax,
    with kFi < 4 avoiding the native coefficient pole. Q²=0 is an unqualified
    native singular endpoint, not an invented physical zero or finite limit.
    The strict profile retains finite signed/out-of-[0,1] native results with
    unqualified status. The optional equal-species tail check retains the same
    arithmetic and qualifies only an upper endpoint excess of a few binary64
    rounding units in an analytically bounded positive-probability region.
    """
    q2,mass,kfi,kff,pmax = map(jnp.asarray,(q2,mass,initial_fermi_momentum,final_fermi_momentum,pmax))
    valid = jnp.isfinite(q2)&jnp.isfinite(mass)&jnp.isfinite(kfi)&jnp.isfinite(kff)&jnp.isfinite(pmax)
    valid &= (q2 >= 0)&(mass > 0)&(kfi > 0)&(kfi < 4)&(pmax >= kfi)&(kff >= 0)&(kff <= pmax)
    active = valid&(q2 > 0)
    sq,sm,si,sf,sp = [jnp.where(active,x,fallback) for x,fallback in
                      [(q2,.1),(mass,.938),(kfi,.22),(kff,.22),(pmax,.5)]]
    # The native high-q branch is exactly constant one. Decide that branch
    # without squaring large Q², then neutralize its inactive polynomial and
    # logarithm inputs before AD (selecting only the final value is too late).
    rootq = jnp.sqrt(sq)
    raw_q = rootq*jnp.hypot(1.,.5*rootq/sm)
    saturated = raw_q > sp+sf
    eq,em = jnp.where(saturated,.1,sq),jnp.where(saturated,.938,sm)
    q = jnp.sqrt(eq*(1+eq/(4*em*em)))
    kfa2 = (si*2/jnp.pi)**2
    alpha = 1-6*kfa2
    beta = 2/(1-si/4)*kfa2*si**4
    area = 4*jnp.pi*(alpha*si**3/3+beta*(1/si-1/sp))
    a = _fmi1(alpha,beta,sf-q,sf+q,si,sf,q)+2*_fmi2(alpha,beta,sf+q,sp,si)
    b = (_fmi1(alpha,beta,q-sf,q+sf,si,sf,q)
         +2*(_fmi2(alpha,beta,0.,q-sf,si)+_fmi2(alpha,beta,q+sf,sp,si)))
    c = 2*_fmi2(alpha,beta,0.,q-sf,si)+_fmi1(alpha,beta,q-sf,sp,si,sf,q)
    norm = 2*jnp.pi/jnp.where(area != 0, area, 1.)
    value = jnp.where(saturated,1.,jnp.where(q <= sf,norm*a,jnp.where(q <= sp-sf,norm*b,norm*c)))
    upper_ok = value <= 1.
    if qualify_tail_upper_roundoff and value.dtype == jnp.float64:
        # For equal species, 2*kF <= pmax orders every native integration
        # interval. Here q-kF > kF, so the partially blocked interval lies
        # entirely in the nonnegative beta/p^2 radial density. Its angular
        # acceptance is between zero and one and splits the full normalized
        # integral only once. The exact ratio cannot exceed one.
        # In the final native branch, q-kF is the lower edge of
        # partial angular acceptance and pmax is its upper edge.
        # If both are in the nonnegative radial tail, the same bound
        # holds with kF above pmax/2. The source C-branch condition
        # also ensures pmax does not extend past q+kF.
        terminal_tail = (q > sp-sf) & (q <= sp+sf)
        ordered_tail = (si == sf) & ((2*sf <= sp) | terminal_tail) & (alpha >= 0.) & (q > 2*sf) & ~saturated
        upper_ok |= ordered_tail & (value <= 1. + 4*jnp.finfo(value.dtype).eps)
    qualified = active&(area > 0)&jnp.isfinite(value)&(value >= 0)&upper_ok
    status = jnp.where(~valid,Status.INVALID_INPUT,jnp.where(~qualified,Status.UNQUALIFIED,
                       jnp.where(value == 0,Status.PHYSICAL_ZERO,Status.OK)))
    # Native branch joins may change differentiability as kF controls move.
    boundaries = jnp.stack((sf,sp-sf,sp+sf,jnp.abs(si-sf),si+sf),axis=-1)
    tie = (~saturated)&jnp.any(jnp.abs(q[...,None]-boundaries) <= 16*jnp.finfo(jnp.float64).eps*jnp.maximum(1.,jnp.abs(q[...,None])),axis=-1)
    tie |= jnp.isfinite(raw_q)&(jnp.abs(raw_q-sp-sf) <= 16*jnp.finfo(jnp.float64).eps*jnp.maximum(1.,jnp.abs(raw_q)))
    gradient = jnp.where(qualified&tie,Status.UNDEFINED_DERIVATIVE,status)
    return SuppressionResult(jnp.where(active&(area != 0),value,jnp.nan),status,gradient)

"""Explicit contractions in the pinned native ARM64 high-energy point chart.

The JAX portable physical integrals use algebraic support maps. The literal
point comparator also needs the owning compilation's multiply/add order when
a residual ulp changes a strict native chart branch.
"""
import jax
import jax.numpy as jnp

_round = jax.lax.optimization_barrier


def fused(a,b,c):
    """Binary64 multiply-add with an error-free product and compensated sum."""
    a,b,c=map(jnp.asarray,(a,b,c))
    def split(x):
        expanded=_round(x*134217729.)
        high=_round(expanded-_round(expanded-x))
        return high,_round(x-high)
    ah,al=split(a)
    bh,bl=split(b)
    prod=_round(a*b)
    err=_round(_round(_round(ah*bh)-prod)+_round(ah*bl))
    err=_round(err+_round(al*bh))+_round(al*bl)
    summed=_round(prod+c)
    bridge=_round(summed-prod)
    tail=_round(prod-_round(summed-bridge))+_round(c-bridge)
    answer=summed+(tail+err)
    # An overflowed product/split is already outside the arithmetic
    # qualification. Retain its ordinary IEEE result and status.
    finite=jnp.isfinite(a)&jnp.isfinite(b)&jnp.isfinite(c)&jnp.isfinite(prod)&jnp.isfinite(ah)&jnp.isfinite(bh)
    return jnp.where(finite,answer,prod+c)


def s_invariant(mass,e):
    return fused(2*mass,e,_round(mass*mass))


def t_invariant(mi,mo,s,cosine):
    mi2,mo2=_round(mi*mi),_round(mo*mo)
    sum_mass=fused(mi,mi,mo2)
    si=fused(mi2,mi2,_round(s*s))
    si=fused(-2*s,mi2,si)
    so=fused(s,s,_round(mo2*mo2))
    so=fused(-2*s,mo2,so)
    p=jnp.sqrt(_round(si*so))
    numerator=fused(p,cosine,_round(_round(mi2*mo)*mo))
    return (_round(numerator/s)+sum_mass-s)/2


def phase_bounds(mi,mo,e):
    denom=fused(2.,e,mi)
    mass_diff=fused(mo,mo,-_round(mi*mi))
    offset=_round(mass_diff/2)/e
    divisor=_round(jnp.asarray(mi))
    return _round(divisor/denom)+_round(offset/denom),1-_round(offset/divisor)


def outgoing_energy_fraction(mi,t,omx,e):
    """Keep native scalar roundings at the exact backward-angle endpoint."""
    tr=_round(t*_round(1-_round(omx)))
    eo=_round(_round(_round(mi*mi)-tr)*.5)/_round(jnp.asarray(mi))
    return _round(eo)/_round(e)


def triangle(a,b,c):
    s=fused(a,a,_round(b*b))
    s=fused(c,c,s)
    s=fused(-2*a,b,s)
    s=fused(-2*a,c,s)
    return fused(-2*b,c,s)

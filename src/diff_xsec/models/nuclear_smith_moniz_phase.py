"""Developing regular Smith--Moniz transfer geometry, not a full phase space.

Source: GENIE b230cbdd SmithMonizUtils::vQES_SM_lim. Residual mass is an
explicit physical input. Threshold minimization and corrected Q2 roots are
separate dependencies; no physical support is inferred from this interval
outside the native regular nuclear domain.
"""
from typing import NamedTuple
import jax.numpy as jnp


class TransferSurfaces(NamedTuple):
    nuclear_low: object
    fermi_low: object
    lepton_high: object
    fermi_high: object
    valid: object


class TransferBounds(NamedTuple):
    low: object
    high: object
    valid: object
    empty: object
    tie: object


def transfer_surfaces(medium,residual_mass,energy,q2):
    """Four live native transfer surfaces on the positive-energy, b>0 branch."""
    mi,mf,mt,ml,kf,binding=medium
    e,q=jnp.broadcast_arrays(jnp.asarray(energy),jnp.asarray(q2));mr=jnp.asarray(residual_mass)
    valid=jnp.all(jnp.isfinite(jnp.asarray(medium)))&(mi>0)&(mf>0)&(mt>0)&(ml>=0)&(kf>0)&(mi>binding)
    valid &= jnp.isfinite(mr)&(mr>0)&jnp.isfinite(e)&(e>0)&jnp.isfinite(q)&(q>0)
    se=jnp.where(valid,e,1.);sq=jnp.where(valid,q,1.)
    kinetic=jnp.sqrt(kf*kf+mi*mi);effective=kinetic-binding;b=effective*effective-kf*kf
    a=.5*(sq+mf*mf-b);radicand=a*a+sq*b
    root=jnp.sqrt(jnp.where(radicand>0,radicand,1.));den=jnp.where(b>0,b,1.)
    lower_fermi=(a*effective-kf*root)/den;upper_fermi=(a*effective+kf*root)/den
    lower_nuclear=((mr+mf)*(mr+mf)+sq-mt*mt)/(2*mt)
    upper_lepton=se*sq/(sq+ml*ml)-(sq+ml*ml)/(4*se)
    valid &= (effective>0)&(b>0)&(radicand>0)&jnp.isfinite(lower_fermi)&jnp.isfinite(upper_fermi)&jnp.isfinite(lower_nuclear)&jnp.isfinite(upper_lepton)
    return TransferSurfaces(*(jnp.where(valid,v,jnp.nan) for v in (lower_nuclear,lower_fermi,upper_lepton,upper_fermi)),valid)


def transfer_bounds(medium,residual_mass,energy,q2):
    """Native max/min interval and midpoint collapse; no threshold assertion.

    `valid` certifies only the declared regular arithmetic domain. `empty`
    distinguishes its collapsed interval from malformed inputs. Equality of
    competing surfaces or interval endpoints is flagged for derivative users.
    """
    s=transfer_surfaces(medium,residual_mass,energy,q2)
    lower=jnp.maximum(s.nuclear_low,s.fermi_low);upper=jnp.minimum(s.lepton_high,s.fermi_high)
    midpoint=.5*(lower+upper);ordered=lower<=upper
    lo=jnp.where(ordered,lower,midpoint);hi=jnp.where(ordered,upper,midpoint)
    tie=(s.nuclear_low==s.fermi_low)|(s.lepton_high==s.fermi_high)|(lower==upper)
    return TransferBounds(lo,hi,s.valid,s.valid&(lower>=upper),s.valid&tie)

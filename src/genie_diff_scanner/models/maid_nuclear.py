"""Developing stationary nuclear MAID density, without a nuclear-state fold.

GENIE b230cbdd MAIDRESPXSec::XSec multiplies the selected hit-species count
exactly once. The named RS fallback returns its child's nuclear density before
that parent multiplier; composing its already validated free law and one count
preserves this ordering. No Pauli or moving/off-shell target claim is implied.
"""
from typing import NamedTuple
import jax.numpy as jnp
from genie_diff_scanner.core.contracts import Target,Status,Measure
from . import maid_xsec,maid_fallback

MEASURE=Measure(('W','Q2'),'GeV^-5','per_nucleus',support_description='stationary physical-mass MAID nuclear density; no nuclear averaging')

class Result(NamedTuple):
    value:object
    value_status:object
    gradient_status:object


def _species(target,hit):
    if not isinstance(target,Target) or target.kind!='nucleus' or target.A<2 or not 0<target.Z<target.A:
        raise ValueError('Explicit positive nuclear target with both hit species required')
    if hit not in (2212,2112):raise ValueError('Explicit proton or neutron hit required')
    return target.Z if hit==2212 else target.A-target.Z


def _scaled(child,count):
    value=child.value*count
    status=jnp.where((child.value_status<=Status.PHYSICAL_ZERO)&~jnp.isfinite(value),Status.UNQUALIFIED,child.value_status)
    gradient=jnp.where(status<=Status.PHYSICAL_ZERO,child.gradient_status,status)
    return Result(jnp.where(status<=Status.PHYSICAL_ZERO,value,jnp.nan),status,gradient)


def density(parameters,res,provider,energy,w,q2,*,target,hit,**kwargs):
    """Raw stationary ordinary-provider MAIDW2 density per nucleus."""
    count=_species(target,hit)
    return _scaled(maid_xsec.density(parameters,res,provider,energy,w,q2,hit=hit,**kwargs),count)


def fallback_density(parameters,res,provider,fallback_parameters,energy,w,q2,*,target,hit,**kwargs):
    """Raw UseRSFallback density, count once for either selected child.

    Only the explicitly no-Pauli named free RS electromagnetic child belongs
    to this profile. Its nuclear-state or alternate-provider variants are not
    silently substituted. Source presence is not numerical qualification.
    """
    count=_species(target,hit)
    return _scaled(maid_fallback.density(parameters,res,provider,fallback_parameters,energy,w,q2,hit=hit,**kwargs),count)

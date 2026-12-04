"""Ordinary stationary AhrensDMEL nuclear suppression composition.

The global NuclearModel empty-target type selects LocalFGM or the literal
Default Fermi table. Dark scattering preserves the hit species, hence the
initial and final Fermi momenta are the same live value. This is not a nuclear
momentum average. Deuterium's external curve is a separate dependency.
"""
from typing import NamedTuple
import jax.numpy as jnp
from ..core.contracts import Prediction,Status
from . import dark_elastic,nuclear_general as nuclear
from .nuclear_qel_suppression import rqefg


class ProviderInputs(NamedTuple):
    fermi_momentum: object
    selected_table_key: object
    valid: object


def resolve(target,radius,*,local_branch,hbarc,table=None):
    """Resolve the actual global-provider branch with live selected table cells."""
    if not isinstance(target,nuclear.Target):raise TypeError('Explicit nuclear target required')
    if target.a==2:raise NotImplementedError('Deuterium suppression requires its external curve')
    if type(local_branch) is not bool:raise TypeError('Actual empty-target provider branch must be static bool')
    if local_branch:
        r,h=map(jnp.asarray,(radius,hbarc))
        if r.ndim or h.ndim:raise ValueError('Scalar radius and hbarc required')
        valid=jnp.isfinite(r)&(r>=0)&jnp.isfinite(h)&(h>0)
        kf=nuclear.local_fermi_momentum(jnp.where(valid,r,1.),target,hbarc=jnp.where(valid,h,.1973269804));key=0
    else:
        if table is None:raise ValueError('Portable resolved Default Fermi table required')
        kf,key=nuclear.table_fermi_momentum(table,target);kf=jnp.asarray(kf)
        if kf.ndim:raise ValueError('Scalar selected table cell required')
        valid=jnp.asarray(True)
    valid &= jnp.isfinite(kf)&(kf>0)&(kf<=.5)
    return ProviderInputs(jnp.where(valid,kf,jnp.nan),jnp.asarray(key),valid)


def prediction(parameters,energy,q2,*,target,probe_pdg,dark_mass,mediator_mass,
               hit_mass,local_branch,hbarc,radius=0.,table=None,velocity_mode=0,
               assume_free_nucleon=False,q2_min=1e-4):
    """Native ordinary dσ/dQ² in GeV⁻⁴ per nucleus, fixed stationary hit.

    All twenty owning XML controls and selected table cells remain live.
    The native assume-free return bypasses both suppression and target count.
    Raw derivatives remain UNQUALIFIED; equality to a support/suppression join
    is not an ordinary derivative. Provider parameters unused by the selected
    branch are not inspected or assigned artificial derivatives.
    """
    if not isinstance(target,nuclear.Target):raise TypeError('Explicit nuclear target required')
    if type(assume_free_nucleon) is not bool:raise TypeError('Static native free flag required')
    free=dark_elastic.free_prediction(parameters,energy,q2,hit_pdg=2112 if target.neutron else 2212,
        probe_pdg=probe_pdg,dark_mass=dark_mass,mediator_mass=mediator_mass,
        hit_mass=hit_mass,velocity_mode=velocity_mode,q2_min=q2_min)
    if assume_free_nucleon:return free
    inputs=resolve(target,radius,local_branch=local_branch,hbarc=hbarc,table=table)
    e,q,m,dm,cut=map(jnp.asarray,(energy,q2,hit_mass,dark_mass,q2_min))
    kinetic_valid=jnp.all(jnp.isfinite(jnp.asarray((e,q,m,dm,cut))))&(e>=0)&(q>=0)&(m>0)&(dm>0)&(cut>=0)
    lo,hi=dark_elastic.q2_limits(jnp.where(kinetic_valid,e,2.),hit_mass=jnp.where(kinetic_valid,m,.938),dark_mass=jnp.where(kinetic_valid,dm,.1),q2_min=jnp.where(kinetic_valid,cut,1e-4))
    supported=kinetic_valid&(e>dm)&(lo>=0)&(q>=lo)&(q<=hi)
    early=(free.value_status[0]==Status.PHYSICAL_ZERO)&~supported
    active=supported&((free.value_status[0]<=Status.PHYSICAL_ZERO)|(free.value_status[0]==Status.UNQUALIFIED))
    suppression=rqefg(jnp.where(active,q2,.1),hit_mass,inputs.fermi_momentum,inputs.fermi_momentum,pmax=.5)
    value=free.values[0]*suppression.value*target.count
    status=jnp.maximum(free.value_status[0],suppression.value_status)
    status=jnp.where(~inputs.valid,Status.INVALID_INPUT,status)
    status=jnp.where((status==Status.OK)&(value==0),Status.PHYSICAL_ZERO,status)
    # Native ordinary kinematic veto returns before consuming suppression.
    value=jnp.where(early,0.,value);status=jnp.where(early,Status.PHYSICAL_ZERO,status)
    tie=(free.gradient_status[0]==Status.UNDEFINED_DERIVATIVE)|(suppression.gradient_status==Status.UNDEFINED_DERIVATIVE)
    gradient=jnp.where(status<=Status.PHYSICAL_ZERO,jnp.where(tie,Status.UNDEFINED_DERIVATIVE,Status.UNQUALIFIED),status)
    gradient=jnp.where(early,free.gradient_status[0],gradient)
    return Prediction(value[None],status[None],gradient[None],jnp.full((1,),jnp.nan))

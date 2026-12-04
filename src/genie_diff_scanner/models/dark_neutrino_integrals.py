"""Developing Bertuzzo finite-Q²/full native-range projections.

This shared-mass profile integrates the ordinary checked density. The native
integrator's skip-bit contract with independently varied PDG/model/integrator
masses is a separate unsupported profile, not silently mapped onto this one.
"""
import jax
import jax.numpy as jnp
import numpy as np
from . import dark_neutrino as density
from ..core.contracts import Prediction,Status


def nodes(energy,*,target_mass,dark_mass,mediator_mass,q2_bounds=None,order=32,panels=4):
    """Outgoing-energy measure via live shifted-log Q² nodes and exact 1/(2M)."""
    if type(order) is not int or order<2 or type(panels) is not int or panels<1:raise ValueError('Positive static quadrature counts required')
    if q2_bounds is not None and jnp.asarray(q2_bounds).shape!=(2,):raise ValueError('Two finite-Q2 bin endpoints required')
    e=jnp.asarray(energy);m=jnp.asarray(target_mass);md=jnp.asarray(dark_mass);mv=jnp.asarray(mediator_mass)
    if any(x.ndim!=0 for x in (e,m,md,mv)):raise ValueError('Scalar kinematics required; use vmap for batches')
    valid=jnp.isfinite(e)&(e>0)&jnp.isfinite(m)&(m>0)&jnp.isfinite(md)&(md>=0)&jnp.isfinite(mv)&(mv>=0)
    if q2_bounds is not None:
        b=jnp.asarray(q2_bounds);valid &= jnp.all(jnp.isfinite(b))&(b[0]>=0)&(b[1]>=b[0])
    ms=jnp.where(valid,m,12.);mds=jnp.where(valid,md,.42);mvs=jnp.where(valid,mv,.03)
    above=valid&(e>mds+.5*mds*mds/ms)
    es=jnp.where(above,e,mds+.5*mds*mds/ms+1.)
    elo,ehi=density.outgoing_energy_bounds(es,target_mass=ms,integrator_mass=mds)
    lo=2*ms*(es-ehi);hi=2*ms*(es-elo)
    if q2_bounds is not None:lo=jnp.maximum(lo,q2_bounds[0]);hi=jnp.minimum(hi,q2_bounds[1])
    supported=jnp.isfinite(lo)&jnp.isfinite(hi)&(lo>=0)&jnp.isfinite(mvs*mvs)
    nonempty=above&supported&(hi>lo)
    offset=mvs*mvs;supported &= (lo+offset)>0
    nonempty &= supported
    lower=jnp.where(nonempty,lo,1.);upper=jnp.where(nonempty,hi,1.);offset=jnp.where(nonempty,offset,1.)
    edges=jnp.linspace(jnp.log(lower+offset),jnp.log(upper+offset),panels+1)
    left=jnp.exp(edges[:-1]);right=jnp.exp(edges[1:]);width=jnp.log1p((right-left)/left)
    z,w=np.polynomial.legendre.leggauss(order);z=jnp.asarray((z+1)/2);w=jnp.asarray(w/2)
    # Stable shifted exponential retains the exact lower end and positive widths.
    q=(left[:,None]-offset)+left[:,None]*jnp.expm1(width[:,None]*z)
    weights=(q+offset)*width[:,None]*w/(2*ms)
    weights=jnp.where(nonempty,weights,0.);q=jnp.where(weights!=0,q,.1)
    outgoing=es-q/(2*ms)
    return outgoing.ravel(),weights.ravel(),valid,supported


def prediction(parameters,energy,*,target,target_mass,probe_pdg,force_unitarity,alpha_em,fm_unit,
               q2_bounds=None,order=32,panels=4,pdg_dark_mass=None,integrator_mass=None):
    """Raw GeV^-2 integral with shared common masses and unknown rule error."""
    model_mass=parameters['Dark-NeutrinoMass']
    pdg_mass=model_mass if pdg_dark_mass is None else pdg_dark_mass
    integration_mass=model_mass if integrator_mass is None else integrator_mass
    mass_domain=jnp.isfinite(pdg_mass)&jnp.isfinite(integration_mass)&(pdg_mass>=0)&(integration_mass>=0)
    shared=(jnp.asarray(pdg_mass)==jnp.asarray(model_mass))&(jnp.asarray(integration_mass)==jnp.asarray(model_mass))
    scalar_controls=jnp.asarray([parameters[k] for k in ('Dark-KineticMixing','Dark-Alpha','Dark-NeutrinoMass','Dark-MediatorMass')])
    mix=jnp.asarray(parameters['Dark-Mixings2'])
    parameters_valid=(jnp.all(jnp.isfinite(scalar_controls))&jnp.all(jnp.isfinite(mix))&jnp.all(mix>=0)
        &(model_mass>=0)&(parameters['Dark-MediatorMass']>=0)&jnp.isfinite(alpha_em)&(alpha_em>0)&jnp.isfinite(fm_unit)&(fm_unit>0))
    outgoing,weights,valid,supported=nodes(energy,target_mass=target_mass,dark_mass=integration_mass,
        mediator_mass=parameters['Dark-MediatorMass'],q2_bounds=q2_bounds,order=order,panels=panels)
    result=jax.vmap(lambda eo:density.prediction(parameters,energy,eo,target=target,target_mass=target_mass,
        pdg_dark_mass=pdg_mass,probe_pdg=probe_pdg,force_unitarity=force_unitarity,alpha_em=alpha_em,fm_unit=fm_unit))(outgoing)
    valid &= parameters_valid
    active=weights!=0;vs=result.value_status[:,0];values=result.values[:,0]
    value=jnp.sum(jnp.where(active,values,0.)*weights)
    status=jnp.max(jnp.where(active,vs,Status.OK))
    status=jnp.where((status<=Status.PHYSICAL_ZERO)&~jnp.isfinite(value),Status.UNQUALIFIED,status)
    status=jnp.where(~supported|~shared,Status.UNSUPPORTED,status)
    status=jnp.where(~valid|~mass_domain,Status.INVALID_INPUT,status)
    status=jnp.where(status<=Status.PHYSICAL_ZERO,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK),status)
    value=jnp.where(valid&mass_domain&supported&shared,value,jnp.nan)
    return Prediction(value[None],status[None],jnp.where(status<=Status.PHYSICAL_ZERO,Status.UNQUALIFIED,status)[None],jnp.asarray([jnp.nan]))

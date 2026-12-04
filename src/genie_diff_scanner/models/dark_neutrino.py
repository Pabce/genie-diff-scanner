"""Developing Bertuzzo dark-neutrino coherent density and native energy bounds.

The well-defined four-element mixing profile is explicit. The pinned native
loader reads element four even when its base XML supplies only three elements;
that configuration is not silently represented as a deterministic calculation.
PDG dark-neutrino mass, model mass and integrator mass are distinct consumers.
"""
import jax.numpy as jnp
from ..core.contracts import Prediction,Status,Target

KEYS={'Dark-KineticMixing','Dark-Alpha','Dark-NeutrinoMass','Dark-MediatorMass','Dark-Mixings2'}


def mixing_product(parameters,probe_pdg,*,force_unitarity):
    if set(parameters)!=KEYS:raise ValueError('Exact active dark-sector XML controls required')
    if type(force_unitarity) is not bool:raise ValueError('Unitarity selector is discrete')
    if probe_pdg not in (-16,-14,-12,12,14,16):raise NotImplementedError('Six signed neutrino flavors required')
    mixes=jnp.asarray(parameters['Dark-Mixings2'])
    if mixes.shape!=(4,):raise ValueError('Explicit four-element native-safe mixing profile required')
    # Preserve the native sequential sum; stored fourth input remains a config
    # validity dependency even when the unitarity branch makes it locally inert.
    total=(mixes[0]+mixes[1])+mixes[2]
    dark=1-total if force_unitarity else mixes[3]
    return mixes[(abs(probe_pdg)-12)//2]*dark


def engel_form_factor(q2,*,mass_number,fm_unit):
    """Literal Engel expression on Q²>0 and 1.44 A^(2/3)>5.

    The native Q²=0 limit and light-nucleus square-root failure are not repaired
    by an invented continuation. The consumer reports those unsupported states.
    """
    s=fm_unit;r=jnp.sqrt((1.2*mass_number**(1./3.)*fm_unit)**2-5*s*s)
    qr=jnp.sqrt(q2)*r
    return 3*jnp.exp(-.5*q2*s*s)*qr**-3*(jnp.sin(qr)-qr*jnp.cos(qr))


def outgoing_energy_bounds(energy,*,target_mass,integrator_mass):
    """Native dXSec_dEDNu_E limits, including its explicit Q²<=1 GeV² cap."""
    e=energy;m=target_mass;md2=integrator_mass*integrator_mass
    a=m*m+2*m*e;b=(m+e)*(e*m+.5*md2)
    c=e*e*(m*m+md2)+e*m*md2+.25*md2*md2
    d=jnp.sqrt(b*b-a*c)
    tmax=jnp.minimum(e-(b-d)/a,1./(2*m))
    return e-tmax,(b+d)/a


def prediction(parameters,energy,outgoing_energy,*,target,target_mass,pdg_dark_mass,
               probe_pdg,force_unitarity,alpha_em,fm_unit):
    """Natural dσ/dE_dark in GeV^-3 on a conserved two-body recoil state.

    Native threshold uses the PDG mass; its angle inequality and density use
    the model XML mass. Negative native responses remain diagnostic values.
    Every raw gradient has unqualified status until domain evidence is supplied.
    """
    if not isinstance(target,Target):raise TypeError('Explicit target required')
    product=mixing_product(parameters,probe_pdg,force_unitarity=force_unitarity)
    e=jnp.asarray(energy);eo=jnp.asarray(outgoing_energy);m=jnp.asarray(target_mass)
    mixes=jnp.asarray(parameters['Dark-Mixings2']);p=parameters
    pars=jnp.asarray([p[k] for k in ('Dark-KineticMixing','Dark-Alpha','Dark-NeutrinoMass','Dark-MediatorMass')])
    valid=(jnp.all(jnp.isfinite(pars))&jnp.all(jnp.isfinite(mixes))&jnp.all(mixes>=0)
        &jnp.isfinite(e)&(e>0)&jnp.isfinite(eo)&jnp.isfinite(m)&(m>0)
        &jnp.isfinite(pdg_dark_mass)&(pdg_dark_mass>=0)&jnp.isfinite(alpha_em)&(alpha_em>0)
        &jnp.isfinite(fm_unit)&(fm_unit>0)&(p['Dark-NeutrinoMass']>=0)&(p['Dark-MediatorMass']>=0))
    # IsCoherentElastic threshold and exact no-skip angular validity contract.
    above=e>pdg_dark_mass+.5*pdg_dark_mass*pdg_dark_mass/m
    momentum2=eo*eo-pdg_dark_mass*pdg_dark_mass
    momentum=jnp.sqrt(jnp.where(momentum2>=0,momentum2,1.))
    left=eo*(m+e)-e*m-.5*p['Dark-NeutrinoMass']**2;right=e*momentum
    kin=above&(eo>=pdg_dark_mass)&(left>=-right)&(left<=right)
    # Keep native E_target and subtraction ordering, including cancellation.
    target_energy=e+m-eo;recoil=target_energy-m;q2=2*m*recoil
    ff_domain=(q2>0)&(1.44*target.A**(2./3.)>5)&jnp.isfinite(q2)
    safe_q=jnp.where(ff_domain,q2,.1)
    safe_a=target.A if 1.44*target.A**(2./3.)>5 else 12
    ff=engel_form_factor(safe_q,mass_number=safe_a,fm_unit=fm_unit)
    difference=recoil-m
    numerator=p['Dark-NeutrinoMass']**2*(difference-2*e)+2*m*(2*e*e-2*recoil*e+recoil*difference)
    denominator=(p['Dark-MediatorMass']**2+2*recoil*m)**2
    value=2*jnp.pi*alpha_em*(p['Dark-KineticMixing']**2*product*p['Dark-Alpha'])*(ff*ff*target.Z**2)*numerator/(e*e*denominator)
    process=target.kind=='nucleus'
    zero=(~kin)|(~jnp.asarray(process))
    value=jnp.where(zero,0.,value)
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(zero,Status.PHYSICAL_ZERO,
        jnp.where(~ff_domain,Status.UNSUPPORTED,jnp.where(~jnp.isfinite(value)|(value<0),Status.UNQUALIFIED,
        jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK)))))
    return Prediction(jnp.where(valid&(zero|ff_domain),value,jnp.nan)[None],status[None],
        jnp.where(status<=Status.PHYSICAL_ZERO,Status.UNQUALIFIED,status)[None],jnp.asarray([jnp.nan]))

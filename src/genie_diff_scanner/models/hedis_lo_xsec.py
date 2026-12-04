"""Raw stationary HEDIS LO channel densities with live table construction.

The measure is dx dQ², despite native ds_dxdy method names. No NLO ratio,
momentum convolution, cached total, or complete-tune qualification is implied.
The two explicit SF serialization profiles retain their distinct derivatives.
"""
import jax.numpy as jnp
from . import hedis_lo,inelastic_phase_space as phase
from ..core.contracts import Current,Prediction,Status,Target

KEYS=(*hedis_lo.KEYS,'Xsec-Wmin')
FERMI_CONSTANT=1.16639e-5


def _check_target(target):
    if not isinstance(target,Target):raise TypeError('Explicit Target required')
    if target.kind not in ('nucleus','nucleon'):
        raise NotImplementedError('Stationary HEDIS requires a nucleon or nucleus target')


def _supported(parameters,channel,energy,x,q2,lepton_mass,constants,phase_space):
    mass=constants.proton_mass if channel.hit==2212 else constants.neutron_mass
    current=Current.CC if channel.current=='CC' else Current.NC
    safe_x=jnp.where(x>0,x,1.)
    w=phase.positive_sqrt(mass*mass+q2*(1/safe_x-1))
    return (phase.dis_supported(energy,mass,lepton_mass,w,q2,current=current,constants=phase_space)
            &(x>0)&(w>=parameters['Xsec-Wmin']))


def contraction(sf,x,y,energy,mass,lepton_mass,*,mass_terms):
    """Native positive F1/F2/F3 contraction; massive F4=0 and F5=F2/x."""
    if not isinstance(mass_terms,bool):raise ValueError('Mass-Terms is discrete')
    if mass_terms:
        ml2=lepton_mass**2;me=mass*energy
        t1=y*(x*y+ml2/(2*me))
        t2=1-y-mass*x*y/(2*energy)-ml2/(4*energy**2)-ml2/(2*me*x)
        t3=x*y*(1-y/2)-y*ml2/(4*me)
    else:t1,t2,t3=x*y*y,1-y,x*y*(1-y/2)
    return jnp.maximum(0.,t1*sf[...,0]+t2*sf[...,1]+t3*sf[...,2])


def from_tables(parameters,tables,channel,energy,x,q2,*,target,lepton_mass,
                channel_index=0,mass_terms=True,assume_free_nucleon=False,
                constants=hedis_lo.Constants(),fermi_constant=FERMI_CONSTANT,
                phase_space=phase.Constants()):
    """Stationary on-shell channel density in GeV^-4 (dσ/dx/dQ²).

    Low-level prepared-table input: callers must keep its construction identity
    consistent with parameters and channel ordering. Use density() to rebuild
    all parameter-dependent tables inside differentiation.
    """
    _check_target(target)
    if set(parameters)!=set(KEYS):raise ValueError('Complete HEDIS XML closure required')
    if channel not in hedis_lo.channels(channel.current,channel.probe,channel.hit):raise ValueError('Invalid HEDIS channel')
    if type(channel_index) is not int or not 0<=channel_index<tables.values.shape[0]:raise ValueError('Static table channel index required')
    if not isinstance(assume_free_nucleon,bool):raise ValueError('Assume-free bit is discrete')
    e,x,q2=map(jnp.asarray,(energy,x,q2));p=parameters
    mass=constants.proton_mass if channel.hit==2212 else constants.neutron_mass
    valid=(tables.defined&jnp.all(jnp.isfinite(jnp.asarray(tuple(p.values()))))
           &jnp.isfinite(e)&(e>0)&jnp.isfinite(x)&(x>=0)&(x<=1)&jnp.isfinite(q2)&(q2>=0)
           &jnp.isfinite(lepton_mass)&(lepton_mass>=0)&jnp.isfinite(mass)&(mass>0)
           &jnp.isfinite(fermi_constant)&(fermi_constant>0)&(p['MassW']>0)&(p['MassZ']>0)
           &jnp.all(jnp.isfinite(jnp.asarray(tuple(phase_space))))
           &((p['Rho']!=1) if channel.current=='NC' else True))
    supported=_supported(p,channel,e,x,q2,lepton_mass,constants,phase_space)
    active=valid&supported
    xs=jnp.where(active,x,.2);qs=jnp.where(active,q2,10.);es=jnp.where(active,e,10000.)
    y=qs/(2*mass*es*xs)
    sf=hedis_lo.evaluate_tables(tables,xs,qs)[...,channel_index,:]
    value=contraction(sf,xs,y,es,mass,lepton_mass,mass_terms=mass_terms)
    boson=p['MassW'] if channel.current=='CC' else p['MassZ']
    prop=boson**2/(qs+boson**2)
    if channel.current=='NC':prop/=jnp.where(p['Rho']!=1,1-p['Rho'],1.)
    value*=fermi_constant**2/(2*jnp.pi*xs)*prop**2
    count=target.Z if channel.hit==2212 else target.A-target.Z
    if not assume_free_nucleon:value*=count
    return jnp.where(valid,jnp.where(supported,value,0.),jnp.nan)


def density(parameters,pdf,channel,energy,x,q2,*,nx=16,nq2=16,threshold=0,
            serialization='continuous',constants=hedis_lo.Constants(),**options):
    """Build the requested channel table live and evaluate its dx dQ² density."""
    _check_target(options['target'])
    if set(parameters)!=set(KEYS):raise ValueError('Complete HEDIS XML closure required')
    sf={k:parameters[k] for k in hedis_lo.KEYS}
    table=hedis_lo.structure_tables(sf,pdf,(channel,),nx=nx,nq2=nq2,threshold=threshold,
        serialization=serialization,constants=constants)
    return from_tables(parameters,table,channel,energy,x,q2,constants=constants,**options)


def prediction(parameters,pdf,channel,energy,x,q2,**options):
    """Value/status view; no global gradient certificate for either profile.

    The NC Rho=0 construction takes an isolated native angle branch. Its Rho
    partial is undefined even when raw where-AD returns a finite number. CC has
    no Rho dependence. Other knot/clamp/quantization derivatives remain unqualified.
    """
    value=density(parameters,pdf,channel,energy,x,q2,**options)
    finite=jnp.isfinite(value)
    status=jnp.where(finite,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK),Status.INVALID_INPUT)
    active=_supported(parameters,channel,energy,x,q2,options['lepton_mass'],
        options.get('constants',hedis_lo.Constants()),options.get('phase_space',phase.Constants()))
    singular=(channel.current=='NC')&(parameters['Rho']==0)&active
    grad=jnp.where(finite,jnp.where(singular,Status.UNDEFINED_DERIVATIVE,Status.UNQUALIFIED),status)
    return Prediction(value[None,...],status[None,...],grad[None,...],jnp.full_like(value[None,...],jnp.nan))

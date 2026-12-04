"""Literal pinned P33 Paschos-Lalakulich density, development profile.

Native source: GENIE b230cbdd, P33PaschosLalakulichPXSec.cxx; GENIE
Collaboration / Costas Andreopoulos, based on Olga Lalakulich's model code.
The five structure-function polynomials retain the owning source terms.
Vector Ma denominator, universal muon contraction, unchanged W3 sign and
strict Pauli joins are deliberate native conventions, not corrections.
"""
from typing import NamedTuple
import jax.numpy as jnp
from genie_diff_scanner.core.contracts import Status
from . import res_weak as rs

PARAMETER_KEYS=('FermiConstant','RES-Ma','RES-Mv','CabibboAngle')

class Constants(NamedTuple):
    proton_mass:float=.938272081
    neutron_mass:float=.939565413
    muon_mass:float=.1056583745
    pion_mass:float=.13957018
    resonance_mass:float=1.233
    resonance_width:float=.12
    fermi_momentum:float=.160
    small_number:float=1e-6
    q2_min:float=1e-4
    photon_test:float=1e-6

class Result(NamedTuple):
    value:object
    value_status:object
    gradient_status:object
    error:object


def pion_momentum(w,mass,*,pion_mass):
    """Literal PPiStar: below charged-pion threshold can be native NaN."""
    return jnp.sqrt((w*w-(mass+pion_mass)**2)*(w*w-(mass-pion_mass)**2))/(2*w)


def pauli(q2,w,mass,*,pion_mass,fermi_momentum=.160):
    """Native fixed-qF optional correction, including its strict zero joins."""
    k=pion_momentum(w,mass,pion_mass=pion_mass);nu=(w*w-mass*mass-q2)/(2*w)
    q=jnp.sqrt(q2+nu*nu);kf=fermi_momentum
    first=((3*q*q+k*k)/(2*kf)-(5*q**4+k**4+10*q*q*k*k)/(40*kf**3))/(2*q)
    second=((q+k)**2-4*kf*kf/5-(q-k)**3/(2*kf)+(q-k)**5/(40*kf**3))/(4*k*q)
    value=jnp.where(q+k<2*kf,first,0.)
    value=jnp.where((q+k>2*kf)&(q-k<2*kf),second,value)
    return jnp.where(q-k>2*kf,1.,value)


def _structure_functions(p,Q2,W,MN,MR,pion_mass):
    MN2=MN*MN;MR2=MR*MR;MR3=MR2*MR
    ma2=p['RES-Ma']**2;mv2=p['RES-Mv']**2
    axial=(1+Q2/ma2)**2*(1+Q2/(3*ma2))
    # Literal native ftmp1v contains MA2, while ftmp2v contains MV2.
    vector=(1+Q2/ma2)**2*(1+Q2/(4*mv2))
    f3A=0./axial;f4A=(-.3/MN2)/axial;f5A=1.2/axial;f6A=1.2/axial/(Q2+pion_mass*pion_mass)
    f3V=(1.95/MN)/vector;f4V=(-1.95/MN)/vector/W;f5V=0./vector
    f3V4A=f3V*f4A;f3V5A=f3V*f5A;f4V4A=f4V*f4A;f4V5A=f4V*f5A
    f3A2=f3A*f3A;f4A2=f4A*f4A;f5A2=f5A*f5A;f6A2=f6A*f6A
    f3V2=f3V*f3V;f4V2=f4V*f4V;f5V2=f5V*f5V
    pq=(W*W-MN2+Q2)/2;pq2=pq*pq;pq3=pq2*pq;Q4=Q2*Q2
    W1 = 3.*(2*f5A2*MN2*MR2+2*f5A2*MN*MR3+2*f3A*f5A*MN2*MR*pq+2*f5A2*MR2*pq
    +4*f3A*f5A*MN*MR2*pq+4*f4A*f5A*MN2*MR2*pq+2*f3A*f5A*MR3*pq
    +4*f4A*f5A*MN*MR3*pq+2*f3A2*MN2*pq2+2*f3V2*MN2*pq2+2*f3A*f5A*MR*pq2
    +2*f3A*f4A*MN2*MR*pq2+2*f3V*f4V*MN2*MR*pq2+2*f3V*f5V*MN2*MR*pq2
    +2*f3A2*MR2*pq2+2*f3V2*MR2*pq2+4*f4A*f5A*MR2*pq2+4*f3A*f4A*MN*MR2*pq2
    -4*f3V*f4V*MN*MR2*pq2-4*f3V*f5V*MN*MR2*pq2+2*f4A2*MN2*MR2*pq2+2*f4V2*MN2*MR2*pq2
    +4*f4V*f5V*MN2*MR2*pq2+2*f5V2*MN2*MR2*pq2+2*f3A*f4A*MR3*pq2+2*f3V*f4V*MR3*pq2
    +2*f3V*f5V*MR3*pq2+2*f4A2*MN*MR3*pq2-2*f4V2*MN*MR3*pq2-4*f4V*f5V*MN*MR3*pq2
    -2*f5V2*MN*MR3*pq2+2*f3A2*pq3+2*f3V2*pq3+2*f3A*f4A*MR*pq3+2*f3V*f4V*MR*pq3
    +2*f3V*f5V*MR*pq3+2*f4A2*MR2*pq3+2*f4V2*MR2*pq3+4*f4V*f5V*MR2*pq3+2*f5V2*MR2*pq3
    -2*f3A*f5A*MN2*MR*Q2-4*f3A*f5A*MN*MR2*Q2+2*f3A2*MN2*MR2*Q2
    +2*f3V2*MN2*MR2*Q2-4*f4A*f5A*MN2*MR2*Q2-2*f3A2*MN*MR3*Q2+2*f3V2*MN*MR3*Q2
    -4*f4A*f5A*MN*MR3*Q2-4*f3A2*MN2*pq*Q2-4*f3V2*MN2*pq*Q2-2*f3A*f5A*MR*pq*Q2
    -4*f3A*f4A*MN2*MR*pq*Q2-4*f3V*f4V*MN2*MR*pq*Q2-2*f3V*f5V*MN2*MR*pq*Q2
    -4*f4A*f5A*MR2*pq*Q2-8*f3A*f4A*MN*MR2*pq*Q2+8*f3V*f4V*MN*MR2*pq*Q2
    +4*f3V*f5V*MN*MR2*pq*Q2-4*f4A2*MN2*MR2*pq*Q2-4*f4V2*MN2*MR2*pq*Q2
    -4*f4V*f5V*MN2*MR2*pq*Q2-2*f3A*f4A*MR3*pq*Q2-2*f3V*f4V*MR3*pq*Q2
    -4*f4A2*MN*MR3*pq*Q2+4*f4V2*MN*MR3*pq*Q2+4*f4V*f5V*MN*MR3*pq*Q2
    -4*f3A2*pq2*Q2-4*f3V2*pq2*Q2-4*f3A*f4A*MR*pq2*Q2-4*f3V*f4V*MR*pq2*Q2
    -2*f3V*f5V*MR*pq2*Q2-4*f4A2*MR2*pq2*Q2-4*f4V2*MR2*pq2*Q2-4*f4V*f5V*MR2*pq2*Q2
    +2*f3A2*MN2*Q4+2*f3V2*MN2*Q4+2*f3A*f4A*MN2*MR*Q4+2*f3V*f4V*MN2*MR*Q4
    +4*f3A*f4A*MN*MR2*Q4-4*f3V*f4V*MN*MR2*Q4+2*f4A2*MN2*MR2*Q4+2*f4V2*MN2*MR2*Q4
    +2*f4A2*MN*MR3*Q4-2*f4V2*MN*MR3*Q4+2*f3A2*pq*Q4+2*f3V2*pq*Q4+2*f3A*f4A*MR*pq*Q4
    +2*f3V*f4V*MR*pq*Q4+2*f4A2*MR2*pq*Q4+2*f4V2*MR2*pq*Q4)/(3.*MR2)
    
    W2 = 3.*(2*(f5A2*MN2
    +f5A2*MN*MR+f5A2*pq+f3A2*MN2*Q2+f3V2*MN2*Q2+f3A*f5A*MR*Q2+f3A*f4A*MN2*MR*Q2
    +f3V*f4V*MN2*MR*Q2+f3V*f5V*MN2*MR*Q2+f3A2*MR2*Q2+f3V2*MR2*Q2
    +2*f3A*f4A*MN*MR2*Q2-2*f3V*f4V*MN*MR2*Q2-2*f3V*f5V*MN*MR2*Q2
    +f4A2*MN2*MR2*Q2+f4V2*MN2*MR2*Q2+2*f4V*f5V*MN2*MR2*Q2+f5V2*MN2*MR2*Q2+f3A*f4A*MR3*Q2
    +f3V*f4V*MR3*Q2+f3V*f5V*MR3*Q2+f4A2*MN*MR3*Q2-f4V2*MN*MR3*Q2
    -2*f4V*f5V*MN*MR3*Q2-f5V2*MN*MR3*Q2+f3A2*pq*Q2+f3V2*pq*Q2+f3A*f4A*MR*pq*Q2
    +f3V*f4V*MR*pq*Q2+f3V*f5V*MR*pq*Q2+f4A2*MR2*pq*Q2+f4V2*MR2*pq*Q2
    +2*f4V*f5V*MR2*pq*Q2+f5V2*MR2*pq*Q2+f5V2*MN2*Q4+f3V*f5V*MR*Q4
    -f5V2*MN*MR*Q4+f5V2*pq*Q4))/(3.*MR2)
    
    W3 = 3.*((f3V4A*(Q2-pq)-f3V5A)*(2*MR2+2*MN*MR+Q2-pq)*4./3./MR
    -(Q2-pq)*(f4V4A*(Q2-pq)-f4V5A)*4./3.)
    
    
    W4 = 3.*(2*(f5A2*MN2+f5A2*MN*MR+f3A*f5A*MN2*MR
    +2*f3A*f5A*MN*MR2-f3A2*MN2*MR2-f3V2*MN2*MR2+2*f4A*f5A*MN2*MR2-2*f5A*f6A*MN2*MR2
    +f3A2*MN*MR3-f3V2*MN*MR3+2*f4A*f5A*MN*MR3-2*f5A*f6A*MN*MR3+f5A2*pq
    +2*f3A2*MN2*pq+2*f3V2*MN2*pq+2*f5A*f6A*MN2*pq+2*f3A*f5A*MR*pq
    +2*f5A*f6A*MN*MR*pq+2*f3A*f4A*MN2*MR*pq+2*f3V*f4V*MN2*MR*pq
    +f3V*f5V*MN2*MR*pq-f3A*f6A*MN2*MR*pq+2*f4A*f5A*MR2*pq
    -2*f5A*f6A*MR2*pq+4*f3A*f4A*MN*MR2*pq-4*f3V*f4V*MN*MR2*pq
    -2*f3V*f5V*MN*MR2*pq-2*f3A*f6A*MN*MR2*pq+2*f4A2*MN2*MR2*pq
    +2*f4V2*MN2*MR2*pq+2*f4V*f5V*MN2*MR2*pq-2*f4A*f6A*MN2*MR2*pq+f3A*f4A*MR3*pq
    +f3V*f4V*MR3*pq-f3A*f6A*MR3*pq+2*f4A2*MN*MR3*pq-2*f4V2*MN*MR3*pq
    -2*f4V*f5V*MN*MR3*pq-2*f4A*f6A*MN*MR3*pq+2*f3A2*pq2+2*f3V2*pq2
    +2*f5A*f6A*pq2+f5V2*MN2*pq2+f6A2*MN2*pq2+2*f3A*f4A*MR*pq2+2*f3V*f4V*MR*pq2
    +2*f3V*f5V*MR*pq2-f5V2*MN*MR*pq2+f6A2*MN*MR*pq2+2*f4A2*MR2*pq2+2*f4V2*MR2*pq2
    +2*f4V*f5V*MR2*pq2-2*f4A*f6A*MR2*pq2+f5V2*pq3+f6A2*pq3-f3A2*MN2*Q2-f3V2*MN2*Q2
    -2*f5A*f6A*MN2*Q2-2*f5A*f6A*MN*MR*Q2-f3A*f4A*MN2*MR*Q2
    -f3V*f4V*MN2*MR*Q2-2*f3A*f4A*MN*MR2*Q2+2*f3V*f4V*MN*MR2*Q2
    -f4A2*MN2*MR2*Q2-f4V2*MN2*MR2*Q2+f6A2*MN2*MR2*Q2-f4A2*MN*MR3*Q2+f4V2*MN*MR3*Q2
    +f6A2*MN*MR3*Q2-f3A2*pq*Q2-f3V2*pq*Q2-2*f5A*f6A*pq*Q2-2*f6A2*MN2*pq*Q2
    -f3A*f4A*MR*pq*Q2-f3V*f4V*MR*pq*Q2-f3A*f6A*MR*pq*Q2
    -2*f6A2*MN*MR*pq*Q2-f4A2*MR2*pq*Q2-f4V2*MR2*pq*Q2+f6A2*MR2*pq*Q2
    -2*f6A2*pq2*Q2+f6A2*MN2*Q4+f6A2*MN*MR*Q4+f6A2*pq*Q4))/(3.*MR2)
    
    W5 = 3.*(2*f5A2*MN2
    +2*f5A2*MN*MR+f3A*f5A*MN2*MR+2*f3A*f5A*MN*MR2+2*f4A*f5A*MN2*MR2
    +f3A*f5A*MR3+2*f4A*f5A*MN*MR3+2*f5A2*pq+2*f3A2*MN2*pq+2*f3V2*MN2*pq
    +2*f5A*f6A*MN2*pq+2*f3A*f5A*MR*pq+2*f5A*f6A*MN*MR*pq
    +2*f3A*f4A*MN2*MR*pq+2*f3V*f4V*MN2*MR*pq+2*f3V*f5V*MN2*MR*pq
    +2*f3A2*MR2*pq+2*f3V2*MR2*pq+2*f4A*f5A*MR2*pq+4*f3A*f4A*MN*MR2*pq
    -4*f3V*f4V*MN*MR2*pq-4*f3V*f5V*MN*MR2*pq+2*f4A2*MN2*MR2*pq
    +2*f4V2*MN2*MR2*pq+4*f4V*f5V*MN2*MR2*pq+2*f5V2*MN2*MR2*pq+2*f3A*f4A*MR3*pq
    +2*f3V*f4V*MR3*pq+2*f3V*f5V*MR3*pq+2*f4A2*MN*MR3*pq-2*f4V2*MN*MR3*pq
    -4*f4V*f5V*MN*MR3*pq-2*f5V2*MN*MR3*pq+2*f3A2*pq2+2*f3V2*pq2+2*f5A*f6A*pq2
    +2*f3A*f4A*MR*pq2+2*f3V*f4V*MR*pq2+2*f3V*f5V*MR*pq2+2*f4A2*MR2*pq2
    +2*f4V2*MR2*pq2+4*f4V*f5V*MR2*pq2+2*f5V2*MR2*pq2-2*f5A*f6A*MN2*Q2+f3A*f5A*MR*Q2
    -2*f5A*f6A*MN*MR*Q2-f3A*f6A*MN2*MR*Q2-2*f3A*f6A*MN*MR2*Q2
    -2*f4A*f6A*MN2*MR2*Q2-f3A*f6A*MR3*Q2-2*f4A*f6A*MN*MR3*Q2
    -2*f5A*f6A*pq*Q2+2*f5V2*MN2*pq*Q2+2*f3V*f5V*MR*pq*Q2
    -2*f5V2*MN*MR*pq*Q2-2*f4A*f6A*MR2*pq*Q2+2*f5V2*pq2*Q2-f3A*f6A*MR*Q4)/(3.*MR2)
    
    return W1,W2,W3,W4,W5


def raw(parameters,energy,w,q2,*,nucleon_mass,constants=Constants(),running_gamma='Paschos',turn_on_pauli=False):
    """Unchecked literal response d²σ/(dW dQ²), GeV^-5 per hit nucleon."""
    if type(turn_on_pauli) is not bool:raise TypeError('Pauli selector must be a static bool')
    if not isinstance(running_gamma,str):raise TypeError('Running-width selector must be a static string')
    p=parameters;c=constants;m=nucleon_mass;mr=c.resonance_mass
    energy,w,q2=jnp.broadcast_arrays(jnp.asarray(energy),jnp.asarray(w),jnp.asarray(q2))
    ratio=pion_momentum(w,m,pion_mass=c.pion_mass)/pion_momentum(mr,m,pion_mass=c.pion_mass)
    gamma=c.resonance_width*ratio**3
    if 'Hagiwara' in running_gamma:gamma=c.resonance_width*mr/w*ratio
    elif 'Galster' in running_gamma:gamma=c.resonance_width*ratio**3/(1+ratio**2)
    bw=(w*w-mr*mr)**2+mr*mr*gamma*gamma
    factor=pauli(q2,w,m,pion_mass=c.pion_mass,fermi_momentum=c.fermi_momentum) if turn_on_pauli else 1.
    w1,w2,w3,w4,w5=_structure_functions(p,q2,w,m,mr,c.pion_mass)
    ml2=c.muon_mass*c.muon_mass;pq=(w*w-m*m+q2)/2;qk=-(q2+ml2)/2;pk=m*energy
    contraction=w1*(q2+ml2)+w2*(2*pk*pk-2*pq*pk+m*qk)-w3*(pq*qk+q2*pk)+w4*ml2*(q2+ml2)/2-w5*2*ml2*pk
    return p['FermiConstant']**2/(4*jnp.pi)*jnp.cos(p['CabibboAngle'])**2/(m*m*energy*energy)*w*mr*gamma/(jnp.pi*bw)*factor*contraction


def density(parameters,energy,w,q2,*,current,probe,hit,constants=Constants(),running_gamma='Paschos',turn_on_pauli=False,scattering_centers=1):
    """Raw native-supported weak RES density with explicit numerical statuses.

    Named selectors restrict this port to six weak probe signs/flavors and
    stationary on-shell p/n. The native ValidProcess predicate is broader.
    Positive Ma/Mv and constants define this first declared parameter domain.
    Ordinary derivative qualification requires separate receipts.
    """
    if set(parameters)!=set(PARAMETER_KEYS):raise ValueError('All four P33 XML model coordinates are required')
    if current not in ('CC','NC') or probe not in (12,-12,14,-14,16,-16) or hit not in (2212,2112):raise ValueError('Unsupported declared P33 weak process')
    if type(scattering_centers) is not int or scattering_centers<0:raise ValueError('Nonnegative explicit native species count required')
    e,w,q=jnp.broadcast_arrays(jnp.asarray(energy),jnp.asarray(w),jnp.asarray(q2));c=constants
    valid=jnp.isfinite(e)&(e>0)&jnp.isfinite(w)&(w>0)&jnp.isfinite(q)&(q>=0)
    for value in parameters.values():valid &= jnp.isfinite(value)
    for value in c:valid &= jnp.isfinite(value)&(value>0)
    valid &= (parameters['RES-Ma']>0)&(parameters['RES-Mv']>0)
    mass=c.proton_mass if hit==2212 else c.neutron_mass
    phase=rs.Constants(proton_mass=c.proton_mass,neutron_mass=c.neutron_mass,
                       photon_test=c.photon_test,small_number=c.small_number,q2_min=c.q2_min)
    se=jnp.where(valid,e,5.);sw=jnp.where(valid,w,1.232);sq=jnp.where(valid,q,.2)
    supported=valid&rs.support(phase,se,sw,sq,current=current,probe=probe,hit=hit)
    value=raw(parameters,jnp.where(supported,se,5.),jnp.where(supported,sw,1.232),
              jnp.where(supported,sq,.2),nucleon_mass=mass,constants=c,
              running_gamma=running_gamma,turn_on_pauli=turn_on_pauli)*scattering_centers
    value=jnp.where(supported,value,0.)
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(~jnp.isfinite(value),Status.UNQUALIFIED,
                     jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK)))
    return Result(jnp.where(valid,value,jnp.nan),status,jnp.where(status>1,status,Status.UNQUALIFIED),jnp.asarray(jnp.nan))

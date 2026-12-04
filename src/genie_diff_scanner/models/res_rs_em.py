"""Developing literal free Rein--Sehgal electromagnetic density.

GENIE b230cbdd ReinSehgalRESPXSec::XSec, BaryonResUtils::BWNorm and BWFunc;
GENIE Collaboration. This named RS profile is separate from the accepted C12
res_em density. Only its exact EM amplitude polynomials are reused unchanged.
"""
from dataclasses import dataclass
from typing import NamedTuple
import jax.numpy as jnp
from genie_diff_scanner.core.contracts import Status,Measure
from . import res_em,res_weak,maid_xsec

PARAMETERS=('RES-CC-XSecScale','RES-NC-XSecScale','RES-EM-XSecScale','RES-Zeta',
            'RES-Omega','RES-Ma','RES-Mv','WeinbergAngle','CKM-Vud','Wcut')+res_weak.WIDTH_KEYS
MEASURE=Measure(('W','Q2'),'GeV^-5','per_nucleon',support_description='free named RS electromagnetic density')

class Constants(NamedTuple):
    alpha:float=0.007297352533285885
    proton_mass:float=.938272081
    neutron_mass:float=.939565413
    neutral_pion_mass:float=.1349766
    photon_test:float=1e-6
    small_number:float=1e-6
    q2_min:float=.02
    masses:tuple=res_em.Parameters().masses
    widths:tuple=res_em.Parameters().widths

@dataclass(frozen=True)
class Options:
    weight_bw:bool=True
    normalize_bw:bool=True
    use_join:bool=True
    def __post_init__(self):
        if any(type(v) is not bool for v in (self.weight_bw,self.normalize_bw,self.use_join)):
            raise TypeError('Explicit static RS EM selectors required')

class Result(NamedTuple):
    value:object
    value_status:object
    gradient_status:object


def density(parameters,energy,w,q2,*,hit,probe,lepton_mass,resonance,counts,
            constants=Constants(),options=Options()):
    """Raw per-hit d²sigma/dW dQ² in GeV^-5, no native acceptance implied.

    Positive finite Mv/Omega/width controls and nonnegative EM scale define the
    first regular parameter domain. Native massive phase-space support is kept
    separate from the massless U/V contraction. Counts are nominal topology;
    all normalization nodes and endpoints remain live within that count cell.
    """
    if set(parameters)!=set(PARAMETERS):raise ValueError('All 13 resolved RS scalar controls required')
    if hit not in (2212,2112) or probe not in (11,-11,13,-13,15,-15):raise ValueError('Free charged-lepton p/n profile required')
    if type(resonance) is not int or not 0<=resonance<18:raise ValueError('Static native resonance index required')
    if len(counts)!=18 or any(type(n) is not int or n<3 or n%2!=1 for n in counts):raise ValueError('Explicit odd native Simpson counts required')
    if not isinstance(options,Options):raise TypeError('Explicit RS EM Options required')
    p={k:jnp.asarray(v) for k,v in parameters.items()};c=constants
    e,w,q=jnp.broadcast_arrays(*map(jnp.asarray,(energy,w,q2)));ml=jnp.asarray(lepton_mass)
    m=c.proton_mass if hit==2212 else c.neutron_mass;mr=c.masses[resonance];wr=c.widths[resonance];ir=res_em.INDEX[resonance]
    valid=jnp.isfinite(e)&(e>0)&jnp.isfinite(w)&(w>0)&jnp.isfinite(q)&(q>=0)&jnp.isfinite(ml)&(ml>=0)
    valid &= jnp.all(jnp.isfinite(jnp.asarray(list(p.values()))))&(p['RES-EM-XSecScale']>=0)&(p['RES-Omega']>0)&(p['RES-Mv']>0)
    valid &= jnp.all(jnp.isfinite(jnp.asarray(c[:7])))&jnp.all(jnp.asarray(c[:7])>0)
    valid &= jnp.all(jnp.isfinite(jnp.asarray(c.masses)))&jnp.all(jnp.isfinite(jnp.asarray(c.widths)))
    valid &= jnp.all(jnp.asarray(c.masses)>(c.proton_mass+c.neutron_mass)/2+c.neutral_pion_mass)&jnp.all(jnp.asarray(c.widths)>0)
    valid &= jnp.all(jnp.asarray([p[k] for k in res_weak.WIDTH_KEYS])>0)
    active=maid_xsec.support(c,e,w,q,mass=m,lepton_mass=ml)&(q>0)
    if options.use_join:active &= w<p['Wcut']
    cap=mr+jnp.minimum(p[res_weak.WIDTH_KEYS[ir]],p[res_weak.WIDTH_KEYS[1]])*wr
    if options.normalize_bw:active &= w<=cap
    es=jnp.where(active,e,5.);ws=jnp.where(active,w,1.3);qs=jnp.where(active,q,.2)
    nu=(ws*ws-m*m+qs)/(2*m);q3sq=nu*nu+qs;q3=jnp.sqrt(q3sq)
    u=(2*es-nu+q3)/(2*es);v=(2*es-nu-q3)/(2*es)
    omega=jnp.where(valid,p['RES-Omega'],1.05);mv=jnp.where(valid,p['RES-Mv'],.84)
    gv=(1+qs/(4*m*m))**(.5-ir)/(1+qs/(mv*mv))**2
    root=jnp.sqrt(2/omega);mq=m*q3/ws;den=(ws+m)**2+qs
    lam=root*mq;r=jnp.sqrt(2.)*mq*(ws+m)*gv/den;t=gv/(3*ws*root)
    scalar=qs/q3sq*(3*ws*m-qs-m*m)*gv/(6*m*m)
    a1,a3,a0=res_em.amplitudes(lam,r,t,scalar,hit==2112)
    transverse=a1[resonance]**2+a3[resonance]**2;longitudinal=a0[resonance]**2
    sig0=c.alpha*c.alpha*jnp.pi/qs/q3sq*ws/m
    value=jnp.maximum(0.,sig0*((u*u+v*v)*ws/m*transverse+4*u*v*m/ws*q3sq/qs*longitudinal))
    norm=res_weak.normalization(p,c,resonance,counts[resonance]) if options.normalize_bw else jnp.asarray(1.)
    if options.weight_bw:
        line=res_weak.radiative_delta_line_shape(ws,mr,wr,c) if res_weak.DELTA[resonance] else res_em.line_shape(ws,mr,wr,res_em.ORBITAL[resonance],c)
        value*=line/norm
    value*=p['RES-EM-XSecScale']
    finite=jnp.isfinite(norm)&(norm>0)&jnp.isfinite(value)
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(~finite,Status.UNQUALIFIED,jnp.where(~active|(value==0),Status.PHYSICAL_ZERO,Status.OK)))
    count_position=(mr+p[res_weak.WIDTH_KEYS[ir]]*wr-.001)/wr+.5
    tie=((w==cap)|(count_position==jnp.floor(count_position)))&options.normalize_bw
    tie |= (w==p['Wcut'])&options.use_join
    gradient=jnp.where(status>1,status,jnp.where(tie,Status.UNDEFINED_DERIVATIVE,Status.UNQUALIFIED))
    return Result(jnp.where(status<=1,jnp.where(active,value,0.),jnp.nan),status,gradient)

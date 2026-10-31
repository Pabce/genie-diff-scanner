"""Free MK2020 single-pion amplitudes and pion-angle densities.

Named NoPauliBlock angular profile: qualification and domain restrictions are
recorded in docs/WEAK_RES_PORT.md. Full totals are separate profiles.
Source: GENIE b230cbdd MKSPPPXSec2020.cxx,
KPhaseSpace.cxx SPP_iso methods. GENIE Collaboration; I. Kakorin, V. Naumov,
M. Kabirnezhad and C. Andreopoulos. All numerical production is pure JAX.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
import numpy as np
from . import res_weak as rs, res_mk_background as background, res_mk_resonance as resonance
from . import qel_form_factors as qel
from .free_weak import LEPTON_MASSES

TOP_KEYS=('RES-Omega','RES-Ma','RES-Mv','RES-CA50','GVCAL-Cv3','GVCAL-Cv4','GVCAL-Cv51','GVCAL-Cv52',
          'FermiConstant','MK-fPi','QEL-FA0','MK-Frho0','MK-NonResBkg-VWmin','MK-NonResBkg-VWmax',
          'MK-NonResBkg-V0','MK-NonResBkg-V1','MK-NonResBkg-V2','MK-NonResBkg-V3','Mass-rho770','MK-WMax')
HITS=(2212,2112,2112,2212,2212,2112,2112,2112,2212,2212,2212,2212,2112,2112)
DEFAULTS={'RES-Omega':1.05,'MK-fPi':.093,'QEL-FA0':-1.26,'MK-Frho0':1.,'MK-NonResBkg-VWmin':1.3,'MK-NonResBkg-VWmax':1.6,'MK-NonResBkg-V0':-32.5733,'MK-NonResBkg-V1':66.3419,'MK-NonResBkg-V2':-41.6767,'MK-NonResBkg-V3':8.08497,'Mass-rho770':.7758,'MK-WMax':-1.}


class Constants(NamedTuple):
    proton_mass:float=.938272081
    neutron_mass:float=.939565413
    pion_mass:float=(2*.13957018+.1349766)/3
    masses:tuple=rs.Constants().masses
    widths:tuple=rs.Constants().widths


def channel_info(channel,probe):
    if isinstance(channel,bool) or not isinstance(channel,int) or not 1<=channel<=14:raise ValueError('Native SPP channel must be an integer 1..14')
    if probe not in (12,-12,14,-14,16,-16) or (probe>0)!=(channel<=7):raise ValueError('Probe sign/flavor does not match SPP channel')
    current='CC' if channel<=3 or 8<=channel<=10 else 'NC'
    return current,HITS[channel-1]


def parameter_keys(current):
    if current not in ('CC','NC'):raise ValueError('Weak CC or NC current required')
    return tuple(dict.fromkeys(TOP_KEYS+('RES-'+current+'-XSecScale',)+(('CKM-Vud',) if current=='CC' else ('WeinbergAngle',))+qel.parameter_keys('MKCC')+(qel.parameter_keys('MKEM') if current=='NC' else ())))


def _nudge(lower,upper):
    eps=jnp.finfo(jnp.float64).eps;tied=(upper-lower)<(upper+lower)*eps
    harmonic=2*upper*lower/jnp.where(upper+lower!=0,upper+lower,1.)
    return jnp.where(tied,harmonic,lower*(1+eps)),jnp.where(tied,harmonic,upper*(1-eps))


def bounds(energy,w,*,final_mass,constants=Constants()):
    """Native SPP isospin-mean W/Q² bounds, including endpoint nudges."""
    m=(constants.proton_mass+constants.neutron_mass)/2;mpi=constants.pion_mass
    s=m*(m+2*energy);ecm=jnp.sqrt(jnp.where(s>0,s,1.));wl,wh=_nudge(m+mpi,ecm-final_mass)
    ei=(s-m*m)/(2*ecm);ef=(s+final_mass**2-w*w)/(2*ecm)
    pf=jnp.where(ef>final_mass,jnp.sqrt(jnp.where(ef>final_mass,ef*ef-final_mass**2,1.)),0.)
    ql,qh=_nudge(2*ei*(ef-pf)-final_mass**2,2*ei*(ef+pf)-final_mass**2)
    return wl,wh,ql,qh


def kinematics(energy,w,q2,cosine,*,final_mass,probe,author_code,constants):
    """Exact native isobar-frame currents; scalar C=0 is set to one natively."""
    m=(constants.proton_mass+constants.neutron_mass)/2;mpi2=constants.pion_mass**2;ml2=final_mass**2
    q0=(w*w-m*m+mpi2)/(2*w);k0=(w*w-m*m-q2)/(2*w);qm=jnp.sqrt(jnp.maximum(0.,q0*q0-mpi2));km=jnp.sqrt(k0*k0+q2)
    k2=(m*m+2*m*energy-w*w-ml2)/(2*w);k1=k2+k0;p10=(w*w+m*m+q2)/(2*w)
    # On the physical massless branch k2>0, native sqrt(k2²)=k2 and ap=0
    # identically. Resolve that identity before AD to avoid sqrt(0)'s 0/0.
    kl=k2 if final_mass==0. else jnp.sqrt(jnp.maximum(0.,k2*k2-ml2))
    ct=jnp.where(kl>0,(2*k1*k2-q2-ml2)/jnp.where(kl>0,2*k1*kl,1.),0.);ct=jnp.clip(ct,-1.,1.)
    ap=jnp.zeros_like(k1) if final_mass==0. else jnp.sqrt(k1*(k2-kl))
    am=jnp.sqrt(k1*(k2+kl));cm=jnp.sqrt(1-ct);cp=jnp.sqrt(1+ct)
    e1p=2*ap*(k1-kl)/km*cp;e1m=-2*am*(k1+kl)/km*cm;e2p=2*ap*cp;e2m=2*am*cm
    e0m=-2*am*cp;e0p=2*ap*cm;ezm=-2*am*(k1-kl)/km*cp;ezp=2*ap*(k1+kl)/km*cm
    if probe<0:
        e1p=2*am*(k1+kl)/km*cm;e1m=2*ap*(k1-kl)/km*cp;e2p=2*am*cm;e2m=-2*ap*cp
        e0m=2*ap*cm;e0p=2*am*cp;ezm=2*ap*(k1+kl)/km*cm;ezp=2*am*(k1-kl)/km*cp
        if author_code:e1p,e1m,e2p,e2m=-e1p,-e1m,-e2p,-e2m
    clp=(e1p-e2p)/2**.5;clm=(e1m-e2m)/2**.5;crp=-(e1p+e2p)/2**.5;crm=-(e1m+e2m)/2**.5
    csp=jnp.ones_like(k1) if final_mass==0. and probe>0 else jnp.sqrt(jnp.abs(e0p*e0p-ezp*ezp))
    csm=jnp.ones_like(k1) if final_mass==0. and probe<0 else jnp.sqrt(jnp.abs(e0m*e0m-ezm*ezm))
    csp=jnp.where(csp==0,1.,csp);csm=jnp.where(csm==0,1.,csm)
    wp,wm=w+m,w-m;qk=q0*k0-km*qm*cosine
    o1p=jnp.sqrt((wp*wp+q2)*(wp*wp-mpi2))/(2*w);o1m=jnp.sqrt(jnp.maximum(0.,(wm*wm+q2)*(wm*wm-mpi2)))/(2*w)
    o2p=jnp.sqrt((wp*wp+q2)/(wp*wp-mpi2));o2m=jnp.where(wm*wm>mpi2,jnp.sqrt((wm*wm+q2)/jnp.where(wm*wm>mpi2,wm*wm-mpi2,1.)),0.)
    kv=(wm*o1p,wp*o1m,jnp.where(wm*wm>mpi2,qm*qm*wp*o2m,0.),qm*qm*wm*o2p,1/o2p,jnp.sqrt(jnp.maximum(0.,wm*wm-mpi2)/(wm*wm+q2)))
    ka=(qm*o2p,jnp.where(wm*wm>mpi2,qm*o2m,1.),qm*o1m,qm*o1p,o1m,o1p,o1m,o1p)
    return dict(w=w,m=m,q2=q2,q0=q0,k0=k0,qm=qm,km=km,km_lab=w*km/m,p10=p10,qk=qk,mpi2=mpi2,mpi2q2=mpi2+q2,
                s=wp*wm,u=mpi2-2*(q0*p10+qm*km*cosine),t=-(q2+2*qk),sin_theta=jnp.sqrt(1-cosine*cosine),sin_half=jnp.sqrt((1-cosine)/2),cos_half=jnp.sqrt((1+cosine)/2),cos_theta_pion=cosine,
                eps_0_minus=e0m,eps_0_plus=e0p,eps_z_minus=ezm,eps_z_plus=ezp,cs_minus=csm,cs_plus=csp,cl_minus=clm,cl_plus=clp,cr_minus=crm,cr_plus=crp,vector_factors=kv,axial_factors=ka)


def raw(p,energy,w,q2,cosine,*,channel,probe,branching,constants=Constants(),resonances=tuple(range(18)),phi=None,author_code=False):
    current,hit=channel_info(channel,probe);mf=LEPTON_MASSES[abs(probe)] if current=='CC' else 0.
    energy,w,q2,cosine=jnp.broadcast_arrays(energy,w,q2,cosine)
    k=kinematics(energy,w,q2,cosine,final_mass=mf,probe=probe,author_code=author_code,constants=constants)
    options=dict(proton_mass=constants.proton_mass,neutron_mass=constants.neutron_mass,pion_mass=constants.pion_mass)
    cc=qel.form_factors('MKCC',{key:p[key] for key in qel.parameter_keys('MKCC')},q2,k['m'],**options)
    em=qel.form_factors('MKEM',{key:p[key] for key in qel.parameter_keys('MKEM')},q2,k['m'],**options) if current=='NC' else None
    b=background.amplitudes(p,k,channel=channel,current=current,probe=probe,cc_ff=tuple(cc[...,i] for i in range(3)),em_ff=tuple(em[...,i] for i in range(2)) if em is not None else None)
    r=resonance.amplitudes(p,k,constants,branching,channel=channel,current=current,probe=probe,hit=hit,resonances=resonances)
    a=b+r
    if phi is None:
        weights=jnp.stack((k['cl_minus']**2+k['cl_plus']**2,k['cr_minus']**2+k['cr_plus']**2,k['cs_minus']**2,k['cs_plus']**2),axis=-1)
        strength=2*jnp.pi*jnp.sum(weights[...,None,None]*jnp.abs(a)**2,axis=(-3,-2,-1))
    else:
        phi=-jnp.asarray(phi) if probe<0 and author_code else jnp.asarray(phi)
        phases=jnp.array([[[base-l2-l1 for l1 in range(2)] for l2 in range(2)] for base in (0,2,1,1)])
        a=a*jnp.exp(1j*phi[...,None,None,None]*phases)
        minus=k['cl_minus'][...,None,None]*a[...,0,:,:]+k['cr_minus'][...,None,None]*a[...,1,:,:]+k['cs_minus'][...,None,None]*a[...,2,:,:]
        plus=k['cl_plus'][...,None,None]*a[...,0,:,:]+k['cr_plus'][...,None,None]*a[...,1,:,:]+k['cs_plus'][...,None,None]*a[...,3,:,:]
        strength=jnp.sum(jnp.abs(minus)**2+jnp.abs(plus)**2,axis=(-2,-1))
    g=p['FermiConstant']*(p['CKM-Vud'] if current=='CC' else 1.)
    # Exact cancellation of native Lcoeff²/km_lab² away from km_lab=0.
    pref=(g/(8*jnp.pi*jnp.pi))**2*k['qm']/(16*energy*energy)
    return pref*strength*p['RES-'+current+'-XSecScale']


def density(parameters,energy,w,q2,cosine,*,channel,probe,branching,constants=Constants(),resonances=tuple(range(18)),phi=None,author_code=False):
    """d³σ/dW dQ² dcosθπ, or d⁴σ/...dφπ if phi is supplied (GeV^-5)."""
    current,hit=channel_info(channel,probe);p=parameters
    if set(p)!=set(parameter_keys(current)):raise ValueError('Exact active MK XML closure required')
    if any(isinstance(r,bool) or not isinstance(r,int) or not 0<=r<18 for r in resonances):raise ValueError('Invalid native resonance list')
    if len(branching)!=18:raise ValueError('Eighteen explicit PDG Nπ branching fractions required')
    e,w,q,c=map(jnp.asarray,(energy,w,q2,cosine));mf=LEPTON_MASSES[abs(probe)] if current=='CC' else 0.
    valid=jnp.isfinite(e)&jnp.isfinite(w)&jnp.isfinite(q)&jnp.isfinite(c)&(e>0)&(w>0)&(q>=0)&(c>=-1)&(c<=1)
    for value in (*p.values(),constants.proton_mass,constants.neutron_mass,constants.pion_mass,*constants.masses,*constants.widths,*branching):valid &= jnp.isfinite(value)
    if phi is not None:valid &= jnp.isfinite(phi)
    valid &= (p['RES-Omega']>0)&(p['RES-Ma']>0)&(p['RES-Mv']>0)&(p['MK-fPi']>0)&(p['Mass-rho770']>0)&(p['QEL-FA0']!=0)&(p['GVCAL-Cv3']!=0)&(p['GVCAL-Cv52']>0)
    valid &= (p['MK-NonResBkg-VWmax']>p['MK-NonResBkg-VWmin'])&(p['FermiConstant']>0)&(p['RES-'+current+'-XSecScale']>=0)
    valid &= (p['EL-Mv']>0)&(p['QEL-Ma']>0)
    valid &= (constants.proton_mass>0)&(constants.neutron_mass>0)&(constants.pion_mass>0)&jnp.all(jnp.asarray(constants.widths)>0)&jnp.all(jnp.asarray(branching)>=0)
    m=(constants.proton_mass+constants.neutron_mass)/2;threshold=((m+constants.pion_mass+mf)**2-m*m)/(2*m)
    valid &= jnp.all(jnp.asarray(constants.masses)>m+constants.pion_mass)
    wl,wh,ql,qh=bounds(e,w,final_mass=mf,constants=constants);wh=jnp.where(p['MK-WMax']>=wl,jnp.minimum(wh,p['MK-WMax']),wh)
    allowed=(e>=threshold)&(w>=wl)&(w<=wh)&(q>=ql)&(q<=qh)
    active=valid&allowed
    value=raw(p,jnp.where(active,e,20.),jnp.where(active,w,1.4),jnp.where(active,q,.3),jnp.where(active,c,0.),channel=channel,probe=probe,branching=branching,constants=constants,resonances=resonances,phi=phi,author_code=author_code)
    return jnp.where(valid,jnp.where(allowed,value,0.),jnp.nan)


def inclusive_density(parameters,energy,w,q2,*,pion_order=32,**kwargs):
    """Explicit pion-cosine integral of native phi-integrated density, GeV^-5."""
    if isinstance(pion_order,bool) or not isinstance(pion_order,int) or pion_order<2:raise ValueError('Pion quadrature order must be an integer >=2')
    nodes,weights=np.polynomial.legendre.leggauss(pion_order)
    return jnp.dot(jnp.asarray(weights),jax.vmap(lambda c:density(parameters,energy,w,q2,c,**kwargs))(jnp.asarray(nodes)))

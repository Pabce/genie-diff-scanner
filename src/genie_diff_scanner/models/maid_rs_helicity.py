"""Developing literal MAID RSOriginal and P33 RSLab/QStar providers.

GENIE b230cbdd MAIDHelicityAmplModelEMp::{ComputeRSOriginal,ComputeEMFKR,
ComputeRSOriginalP33}; GENIE Collaboration. EM spin amplitudes reuse the
unchanged independently ported RSHelicityAmplModelEMp/n polynomial kernel.
This provider has its own native vector-factor convention, distinct from the
ordinary ReinSehgalRESPXSec density. No cross-section qualification follows.
"""
import jax.numpy as jnp
from genie_diff_scanner.core.contracts import Status
from . import res_em
from .maid_helicity import Amplitudes,kcm

PARAMETERS=('DeltaMass','RSVectorMass','RES-Omega','RES-Zeta','RSOriginalPhase')
# Literal plus/minus parity in owning RSHelicityAmplModelEMp/n, NAMES order.
PARITY=(-1,-1,1,-1,1,-1,-1,1,1,-1,-1,1,1,-1,1,-1,1,-1)


def compute(parameters,w,q2,mass,*,resonance,neutron,source,pole_mass,alpha,
            q_convention='RSLab'):
    """Nine native AS/RSF components on an explicit positive-parameter domain.

    pole_mass is the selected BaryonResUtils mass for RSOriginal, not the
    configurable MAID DeltaMass. P33-only missing resonances retain native
    unavailable-zero semantics. All raw gradients remain UNQUALIFIED.
    """
    if set(parameters)!=set(PARAMETERS):raise ValueError('Five explicit resolved RS provider scalars required')
    if source not in ('RSOriginal','RSOriginalP33'):raise NotImplementedError('Explicit RS provider source required')
    if q_convention not in ('RSLab','QStar'):raise NotImplementedError('Explicit P33 momentum convention required')
    if type(neutron) is not bool or resonance not in res_em.NAMES:raise ValueError('Static p/n and known resonance required')
    p={key:jnp.asarray(value) for key,value in parameters.items()}
    w,q,m=jnp.broadcast_arrays(*map(jnp.asarray,(w,q2,mass)))
    valid=jnp.isfinite(w)&(w>0)&jnp.isfinite(q)&(q>=0)&jnp.isfinite(m)&(m>0)
    valid &= jnp.isfinite(alpha)&(alpha>0)&jnp.isfinite(p['RSVectorMass'])&(p['RSVectorMass']>0)
    ws=jnp.where(valid,w,1.4);qs=jnp.where(valid,q,.2);ms=jnp.where(valid,m,.94)
    mv=jnp.where(valid,p['RSVectorMass'],.84);zero=jnp.zeros_like(qs)
    native=jnp.ones_like(valid)
    if source=='RSOriginal':
        valid &= jnp.isfinite(p['RES-Omega'])&(p['RES-Omega']>0)&jnp.isfinite(pole_mass)&(pole_mass>0)
        omega=jnp.where(valid,p['RES-Omega'],1.05);mr=jnp.where(valid,pole_mass,1.232)
        index=res_em.NAMES.index(resonance);ir=res_em.INDEX[index]
        nu=(ws*ws-ms*ms+qs)/(2*ms);q3sq=nu*nu+qs
        q3=jnp.where(q3sq>0,jnp.sqrt(jnp.where(q3sq>0,q3sq,1.)),0.)
        gv=(1+qs/(4*ms*ms))**(.5-ir)/(1+qs/(mv*mv))**2
        root=jnp.sqrt(2/omega);mq=ms*q3/ws;den=(ws+ms)**2+qs
        lam=root*mq;r=jnp.sqrt(2.)*mq*(ws+ms)*gv/den;t=gv/(3*ws*root)
        scalar=jnp.where(q3sq>0,qs/jnp.where(q3sq>0,q3sq,1.)*(3*ws*ms-qs-ms*ms)*gv/(6*ms*ms),0.)
        a1,a3,a0=res_em.amplitudes(lam,r,t,scalar,neutron)
        fm1,fm3,f0m=a1[index],a3[index],a0[index];parity=PARITY[index]
        fp1,fp3,f0p=parity*fm1,parity*fm3,parity*f0m
        kr=kcm(mr,zero,ms);qstar=kcm(mr,qs,ms)
        native &= (kr>0)&(qstar>0)
        norm=jnp.sqrt(ms/mr*jnp.where(kr>0,kr,1.)/(2*jnp.pi*alpha))
        a12=-fm1/norm;a32=-fm3/norm
        s12=jnp.where(qs>0,f0p*qstar*qstar/(norm*jnp.where(qs>0,qs,1.)),0.)
    else:
        valid &= jnp.isfinite(p['DeltaMass'])&(p['DeltaMass']>0)&jnp.isfinite(p['RSOriginalPhase'])
        mr=jnp.where(valid,p['DeltaMass'],1.232)
        nu=(ws*ws-ms*ms+qs)/(2*ms)
        qrs=kcm(ws,qs,ms) if q_convention=='QStar' else jnp.sqrt(qs+nu*nu)
        gv=jnp.sqrt(1+qs/(4*ms*ms))/(1+qs/(mv*mv))**2
        r=p['RSOriginalPhase']*jnp.sqrt(2.)*(ms/ws)*(ws+ms)*qrs/((ws+ms)**2+qs)*gv
        fm1=-jnp.sqrt(2.)*r;fm3=-jnp.sqrt(6.)*r;fp1=-fm1;fp3=-fm3;f0m=f0p=zero
        kr=kcm(mr,zero,ms);norm=jnp.sqrt(ms/mr*jnp.where(kr>0,kr,1.)/(2*jnp.pi*alpha))
        a12=jnp.where(kr>0,-fm1/norm,0.);a32=jnp.where(kr>0,-fm3/norm,0.);s12=zero
        native &= resonance=='P33(1232)'
    values=jnp.stack((a12,a32,s12,fm1,fp1,fm3,fp3,f0m,f0p),axis=-1)
    values=jnp.where(native[...,None],values,0.)
    finite=jnp.all(jnp.isfinite(values),axis=-1)
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(~native|~finite,Status.UNQUALIFIED,Status.OK))
    return Amplitudes(jnp.where(valid[...,None],values,jnp.nan),valid&native,status,
                      jnp.where(status==Status.INVALID_INPUT,status,Status.UNQUALIFIED))

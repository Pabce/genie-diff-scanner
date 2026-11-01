"""Developing deterministic stationary nuclear RS/BRS supported integrals.

The owning density is unchanged pinned GENIE b230cbdd. No cache/spline or
nuclear-state average is represented. Numerical rules are raw until native
comparison and independent value/gradient refinement pass for a named scope.
Source and analytic Pauli surfaces are documented in NUCLEAR_RES_PORT.md.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
import numpy as np
from . import res_nuclear as nuclear,res_nuclear_xsec as full,res_weak as rs,res_bskln as bs
from .res_mk_panels import continuous_panels
from .free_weak import weak_q2_limits,LEPTON_MASSES


class RawIntegral(NamedTuple):
    value: object
    valid: object
    error: object


def pauli_interfaces(w,kf,*,family,nucleon_mass,pion_mass):
    """Two physical Q² candidates and their unsquared-domain validity.

    K(u) increases on u>=0. K(u)=c gives
    u=-(W²+M²)+2W sqrt(M²+c²). RS/BRS feed u=Q²+nu²;
    inversion then gives Q²=-(W²+M²)+2M sqrt(W²+u).
    Negative/absent roots are not clipped to physical endpoints.
    """
    if family not in ('RS','BSKLN','MK'):raise ValueError('Unknown Pauli family')
    w,kf,mass,pion=map(jnp.asarray,(w,kf,nucleon_mass,pion_mass))
    q0=(w*w-mass*mass+pion*pion)/(2*w);rad=q0*q0-pion*pion
    q=jnp.where(rad>0,jnp.sqrt(jnp.where(rad>0,rad,1.)),0.)
    c=jnp.stack((2*kf-q,2*kf+q),axis=-1)
    u=-(w*w+mass*mass)[...,None]+2*w[...,None]*jnp.sqrt(mass*mass+c*c)
    valid=(rad>0)[...,None]&(c>=0)&(u>=0)
    if family=='MK':return u,valid
    safe=jnp.where(w[...,None]**2+u>0,w[...,None]**2+u,1.)
    x=-(w*w+mass*mass)[...,None]+2*mass*jnp.sqrt(safe)
    return x,valid&(x>=0)


def integral(parameters,energy,*,spec,current,probe,hit,resonance,counts,
             constants=rs.Constants(),profile=bs.Profile(),tau_table=None,
             charged_pion_mass=.13957018,table=None,w_lower=None,w_upper=None,
             w_order=32,q_order=32):
    """Raw stationary RS/BRS supported-density integral, GeV^-2 per nucleus.

    All outer cuts and selected table cells remain live. Pauli's charged-pion
    jump is a retained W boundary. Its two positive-momentum Q² joins are C²
    and are still split to improve numerical convergence. Exact physical
    boundary ties have no ordinary derivative certificate here.
    """
    if spec.family not in ('RS','BSKLN'):raise ValueError('RS or BSKLN stationary profile required')
    full._check(spec,spec.family,hit,'WQ2');rs._selectors(current,probe,hit,resonance)
    if type(w_order) is not int or type(q_order) is not int or min(w_order,q_order)<2:
        raise ValueError('Static quadrature orders >=2 required')
    p=parameters;c=constants
    expected=rs.parameter_keys(current) if spec.family=='RS' else bs.parameter_keys(current,profile)
    if set(p)!=set(expected):raise ValueError('Complete elementary XML controls required')
    if len(counts)!=18 or any(type(n) is not int or n<3 or n%2!=1 for n in counts):raise ValueError('Invalid normalization counts')
    if spec.family=='RS' and current=='CC' and abs(probe)==16 and tau_table is None:
        raise ValueError('Native RS tau reduction table required')
    e=jnp.asarray(energy);mass=c.proton_mass if hit==2212 else c.neutron_mass
    ml=LEPTON_MASSES[abs(probe)] if current=='CC' else 0.
    valid=rs._valid(p,c,e,jnp.asarray(1.3),jnp.asarray(.2))
    valid &= jnp.isfinite(charged_pion_mass)&(charged_pion_mass>0)
    norm=rs.normalization(p,c,resonance,counts[resonance]);valid &= jnp.isfinite(norm)&(norm>0)
    if spec.family=='BSKLN' and profile.axial_model=='SaritaSchwinger':valid &= p['RES-Mb']>0
    if spec.family=='RS' and current=='CC' and abs(probe)==16:valid &= jnp.isfinite(rs.tau_reduction(5.,tau_table))
    kf,_=nuclear.fermi_momentum(spec,table)
    if kf is not None:valid &= jnp.isfinite(kf)&(kf>0)
    for bound in (w_lower,w_upper):
        if bound is not None:valid &= jnp.isfinite(bound)&(bound>0)
    if w_lower is not None and w_upper is not None:valid &= w_lower<=w_upper
    esafe=jnp.where(valid,e,5.);s=mass*mass+2*mass*esafe;root=jnp.sqrt(s)
    lower=c.neutron_mass+c.photon_test+c.small_number;upper=root-ml-c.small_number
    q_at_max=-ml*ml+2*mass*esafe*ml/root
    min_lepton=(c.q2_min+ml*ml)/(4*esafe)+esafe*ml*ml/(c.q2_min+ml*ml)
    cut_w2=mass*mass+2*mass*(esafe-min_lepton)-c.q2_min
    cut_w=jnp.where(cut_w2>0,jnp.sqrt(jnp.where(cut_w2>0,cut_w2,1.)),0.)
    upper=jnp.minimum(upper,jnp.where(c.q2_min>q_at_max,cut_w,upper))
    index=rs.res_em.INDEX[resonance];mr,wr=c.masses[resonance],c.widths[resonance]
    upper=jnp.minimum(upper,jnp.minimum(p['Wcut'],mr+jnp.minimum(p[rs.WIDTH_KEYS[index]],p[rs.WIDTH_KEYS[1]])*wr))
    if w_lower is not None:lower=jnp.maximum(lower,w_lower)
    if w_upper is not None:upper=jnp.minimum(upper,w_upper)
    threshold=jnp.maximum(0.,(((c.proton_mass+c.neutron_mass)/2+c.photon_test+ml)**2-mass*mass)/(2*mass))
    nonempty=(upper>lower)&(e>threshold)&valid
    safe_lower=jnp.where(nonempty,lower,1.2);safe_upper=jnp.where(nonempty,upper,1.2)
    moving=jnp.array([(c.proton_mass+c.neutron_mass)/2+c.neutral_pion_mass,mass+charged_pion_mass])
    edges=continuous_panels(safe_lower,safe_upper,moving,jnp.array([mr]))
    x,weight=np.polynomial.legendre.leggauss(w_order);t=jnp.asarray((x+1)/2);weight=jnp.asarray(weight/2)
    u=(1-jnp.cos(jnp.pi*t))/2;width=edges[1:]-edges[:-1]
    w=edges[:-1,None]+width[:,None]*u;wj=width[:,None]*jnp.pi*jnp.sin(jnp.pi*t)/2*weight
    eval_e=jnp.where(nonempty,esafe,10.)
    low,high,allowed=weak_q2_limits(eval_e,mass,w,ml,q2_min=c.q2_min)
    active=nonempty&(width[:,None]>0)&allowed
    low=jnp.where(active,low,1.);high=jnp.where(active,high,1.)
    # These endpoints are shared aliases of every absent partition. Preserve
    # their common rounded value under fused cancellation in massive Q²min.
    # The barrier is an identity with an ordinary identity derivative.
    low,high=jax.lax.optimization_barrier((low,high))
    if kf is None:
        cuts=jnp.stack((low,low),axis=-1)
    else:
        candidates,present=pauli_interfaces(w,jnp.where(valid,kf,.2),family=spec.family,
                                            nucleon_mass=mass,pion_mass=charged_pion_mass)
        cuts=jnp.where(present&(candidates>low[...,None])&(candidates<high[...,None]),candidates,low[...,None])
    qe=jnp.sort(jnp.concatenate((low[...,None],cuts,high[...,None]),axis=-1),axis=-1)
    qe=jax.lax.optimization_barrier(qe)
    qlo,qhi=qe[...,:-1],qe[...,1:];positive=qhi>qlo
    logwidth=jnp.log(jnp.where(positive,qhi/qlo,1.))
    xq,weightq=np.polynomial.legendre.leggauss(q_order);uq=jnp.asarray((xq+1)/2)
    q=qlo[...,None]*jnp.exp(logwidth[...,None]*uq)
    # A duplicate Q² interface creates a zero-width panel even when its outer
    # W node is supported. Replace the entire inactive kinematic point, since
    # q2=1 alone need not be physical at the original energy and W.
    point_active=active[...,None,None]&positive[...,None]
    eval_w=jnp.where(point_active,w[...,None,None],1.3)
    eval_q=jnp.where(point_active,q,1.)
    eval_energy=jnp.where(point_active,eval_e,10.)
    if spec.family=='RS':
        density=rs._raw(p,c,eval_energy,eval_w,eval_q,current=current,probe=probe,hit=hit,
                        resonance=resonance,norm=norm,tau_table=tau_table)
    else:
        density=bs.raw(p,c,eval_energy,eval_w,eval_q,current=current,probe=probe,hit=hit,
                       resonance=resonance,norm=norm,profile=profile,charged_pion_mass=charged_pion_mass)
    factor=nuclear.multiplier(eval_w,eval_q,spec=spec,nucleon_mass=mass,pion_mass=charged_pion_mass,table=table)
    measure=q*logwidth[...,None]*jnp.asarray(weightq/2)*wj[...,None,None]
    result=jnp.sum(density*factor.value*measure)
    valid &= jnp.isfinite(result)
    value=jnp.where(valid,jnp.where(nonempty,result,0.),jnp.nan)
    return RawIntegral(value,valid,jnp.asarray(jnp.nan))

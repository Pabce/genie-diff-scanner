"""Exact Omega basis for the EM resonance kernel, before physical Wcut.

Powers are (Omega, 1, Omega^-1, Omega^-2). The common Mv factor is
(1 + Q2/Mv^2)^-4. Used only on certified positive-helicity phase space.
This is algebraic factorization of the model, not interpolation of predictions.
"""
import jax.numpy as jnp
from genie_diff_scanner.models import res_em
from genie_diff_scanner.models.inelastic_common import mass
from genie_diff_scanner.models.tensor_em import GEV2_TO_NB


def leptonic_coefficients(c,w,q2,neutron):
    """Uncapped transverse/longitudinal Omega-by-resonance coefficients.

    Includes fixed W-dependent vector factors and nb conversion. Return also
    the native energy transfer v and three-momentum squared for contraction.
    BW, width norms/caps, Wcut, scale and Mv remain outside this helper.
    """
    m=mass(c,neutron);v=(w*w-m*m+q2)/(2*m);q=jnp.sqrt(v*v+q2)
    ir=jnp.asarray(res_em.INDEX);mq=m*q/w
    lam=jnp.sqrt(2.)*mq;r=jnp.sqrt(2.)*mq*(w+m)/((w+m)**2+q2)
    t=1/(3*w*jnp.sqrt(2.));s=q2/(q*q)*(3*w*m-q2-m*m)/(6*m*m)
    aa=res_em.amplitudes(lam,0.,t,0.,neutron)
    bb=res_em.amplitudes(lam,r,0.,s,neutron)
    a2=aa[0]**2+aa[1]**2;b2=bb[0]**2+bb[1]**2
    cross=2*(aa[0]*bb[0]+aa[1]*bb[1])
    tr=jnp.stack([jnp.where(ir==1,a2,0.),
                  jnp.where(ir==0,b2,jnp.where(ir==1,cross,a2)),
                  jnp.where(ir==1,b2,jnp.where(ir==2,cross,0.)),
                  jnp.where(ir==2,b2,0.)])
    lo=jnp.stack([jnp.zeros(18),jnp.where(ir==0,bb[2]**2,0.),
                  jnp.where(ir==1,bb[2]**2,0.),jnp.where(ir==2,bb[2]**2,0.)])
    sig0=c.alpha**2*jnp.pi/q2/(q*q)*w/m
    factor=(1+q2/(4*w*w))**(1-ir)*GEV2_TO_NB
    return sig0*w/m*tr*factor[None,:],sig0*m/w*(q*q)/q2*lo*factor[None,:],v,q*q


def energy_coefficients(c,w,q2,neutron):
    """Uncapped, unnormalised RES coefficients with axes (E power, Omega, RES).

    Contract the first axis with [1, 1/E*, 1/E*^2]. This includes the native
    fixed W-dependent vector factor and nb conversion, but excludes the running
    line shape, width normalizations/caps, Wcut, scale and Mv factor. Omega
    powers are (1, 0, -1, -2), as in ``coefficients`` below.
    """
    tr,lo,v,qq=leptonic_coefficients(c,w,q2,neutron)
    return jnp.stack([2*tr+4*lo,-2*v*tr-4*v*lo,(v*v+qq)/2*tr+(v*v-qq)*lo])


def coefficients(p,c,energy,w,q2,neutron,norms):
    m=mass(c,neutron);v=(w*w-m*m+q2)/(2*m);q=jnp.sqrt(v*v+q2)
    u=(2*energy-v+q)/(2*energy);vv=(2*energy-v-q)/(2*energy)
    ir=jnp.asarray(res_em.INDEX);mq=m*q/w
    lam=jnp.sqrt(2.)*mq;r=jnp.sqrt(2.)*mq*(w+m)/((w+m)**2+q2)
    t=1/(3*w*jnp.sqrt(2.));s=q2/(q*q)*(3*w*m-q2-m*m)/(6*m*m)
    aa=res_em.amplitudes(lam,0.,t,0.,neutron)
    bb=res_em.amplitudes(lam,r,0.,s,neutron)
    a2=aa[0]**2+aa[1]**2;b2=bb[0]**2+bb[1]**2
    cross=2*(aa[0]*bb[0]+aa[1]*bb[1])
    tr=jnp.stack([jnp.where(ir==1,a2,0.),
                  jnp.where(ir==0,b2,jnp.where(ir==1,cross,a2)),
                  jnp.where(ir==1,b2,jnp.where(ir==2,cross,0.)),
                  jnp.where(ir==2,b2,0.)])
    lo=jnp.stack([jnp.zeros(18),jnp.where(ir==0,bb[2]**2,0.),
                  jnp.where(ir==1,bb[2]**2,0.),jnp.where(ir==2,bb[2]**2,0.)])
    sig0=c.alpha**2*jnp.pi/q2/(q*q)*w/m
    value=sig0*((u*u+vv*vv)*w/m*tr+4*u*vv*m/w*(q*q)/q2*lo)
    mr=jnp.asarray(p.masses);wr=jnp.asarray(p.widths)
    upper=mr+jnp.minimum(jnp.asarray(p.nwidths)[ir],p.nwidths[1])*wr
    factor=(1+q2/(4*w*w))**(1-ir)
    factor*=res_em.line_shape(w,mr,wr,jnp.asarray(res_em.ORBITAL),c)/norms*GEV2_TO_NB
    return jnp.sum(jnp.where(w<=upper,value*factor,0.),axis=-1)

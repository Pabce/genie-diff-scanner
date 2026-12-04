"""Exact energy-polynomial contraction of the C12 azimuth quadrature.

The existing azimuth nodes and moving lower limit are unchanged. Hadronic
coefficients are contracted against three finite-electron-mass moments instead
of constructing an angle-by-resonance tensor. No angular approximation is added.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from genie_diff_scanner.models import nuclear_c12,res_em,res_basis,dis_em,dis_join
from genie_diff_scanner.models import inelastic_bound as b
from genie_diff_scanner.models.inelastic_common import mass
from genie_diff_scanner.models.tensor_em import GEV2_TO_NB
from genie_diff_scanner.observables import inelastic_c12 as f


class Angular(NamedTuple):
    mass: object
    q2: object
    kf: object
    q3: object
    center: object
    amplitude: object
    lower: object


def geometry(p,point,pn,w,neutron,dis=False):
    """E*(phi)=center-amplitude*cos(phi), with the native allowed interval."""
    c=p.common;e,ep,co=point
    ki,kf,q0,q3,q2,qvec=b.lab_kinematics(c,e,ep,co)
    en=nuclear_c12.bound_energy(p.nuclear,pn,neutron);m=jnp.sqrt(en*en-pn*pn)
    t=jnp.clip((m*m+2*en*q0-q2-w*w)/(2*pn*q3),-1.,1.)
    cosq=qvec[2]/q3;sinq=f._positive_sqrt(1-cosq*cosq)
    aa=(en*e-pn*t*cosq*ki)/m;bb=pn*f._positive_sqrt(1-t*t)*sinq*ki/m
    emin=b.minimum_energy(c,m,w,q2,neutron,dis)
    low=jnp.where(bb>0,f._acos_clipped((aa-emin)/jnp.where(bb>0,bb,1.)),
                  jnp.where(aa>emin,0.,jnp.pi))
    return Angular(m,q2,kf,q3,aa,bb,low)


def energy_nodes(g,rule):
    return g.center-g.amplitude*jnp.cos(g.lower+(jnp.pi-g.lower)*rule.phi.nodes)


def moments(c,g,rule,mask=1.):
    """Weighted sqrt(E*^2-me^2)/E*^k moments, including angular fraction.

    A supplied mask is used to retain native per-angle positivity clipping.
    The remaining common nuclear Jacobian is 6*m*kf/(p*q3).
    """
    energy=energy_nodes(g,rule)
    basis=jnp.stack([jnp.ones_like(energy),1/energy,1/(energy*energy)])
    weights=rule.phi.weights*jnp.sqrt(jnp.maximum(energy*energy-c.electron_mass**2,0.))
    return (1-g.lower/jnp.pi)*jnp.sum(basis*(weights*mask)[None,:],axis=1)


def _res_channels(p,point,pn,w,neutron,rule):
    g=geometry(p,point,pn,w,neutron,False);c=p.common
    tr,lo,v,qq=res_basis.leptonic_coefficients(c,w,g.q2,neutron)
    i0,i1,i2=moments(c,g,rule)
    transverse=2*i0-2*v*i1+(v*v+qq)/2*i2
    longitudinal=4*i0-4*v*i1+(v*v-qq)*i2
    channel=transverse*tr+longitudinal*lo
    channel*=res_em.line_shape(w,jnp.asarray(p.res.masses),jnp.asarray(p.res.widths),
                              jnp.asarray(res_em.ORBITAL),c)[None,:]
    channel*=6*g.mass*g.kf/(pn*g.q3)
    pdg=mass(c,neutron);v=(w*w-pdg*pdg+g.q2)/(2*pdg)
    minimum=g.center-g.amplitude*jnp.cos(g.lower)
    positive=((2*minimum-v)**2-(v*v+g.q2)>=-1e-12)|(g.lower>=jnp.pi)
    return channel,positive


def res_channels(p,point,pn,w,neutron,rule):
    """Unnormalised, uncapped angular integrals, shape (4 Omega powers,18 RES).

    Includes BW, nb conversion and angular/boost measure. Excludes histogram
    probability, width normalizations/caps, Mv/scale and Wcut. The p=0 atom must
    be handled separately. Invalid helicity-factorization support returns NaN.
    """
    values,positive=_res_channels(p,point,pn,w,neutron,rule)
    return jnp.where(positive,values,jnp.nan)


def res_node(grid,p,point,pn,w,neutron,rule,norms):
    """RES Omega-basis node and positivity certificate, before Wcut/Mv/scale."""
    channels,positive=_res_channels(p,point,pn,w,neutron,rule)
    ir=jnp.asarray(res_em.INDEX)
    upper=jnp.asarray(p.res.masses)+jnp.minimum(jnp.asarray(p.res.nwidths)[ir],p.res.nwidths[1])*jnp.asarray(p.res.widths)
    return jnp.sum(jnp.where(w<=upper,channels/norms[None,:],0.),axis=-1),positive


def res_value(p,point,pn,w,neutron,rule,norms):
    """Physical RES scalar with live Omega/Mv, avoiding the four-basis tensor.

    Includes caps, normalization, Mv and scale. Wcut is imposed by the caller,
    as for res_node; its moving-boundary derivative belongs to the integration.
    """
    c=p.common;r=p.res;g=geometry(p,point,pn,w,neutron,False)
    pdg=mass(c,neutron);v=(w*w-pdg*pdg+g.q2)/(2*pdg);qq=v*v+g.q2
    q=jnp.sqrt(qq);mq=pdg*q/w;root=jnp.sqrt(2/r.omega)
    lam=root*mq;rr=jnp.sqrt(2.)*mq*(w+pdg)/((w+pdg)**2+g.q2)
    tt=1/(3*w*root);ss=g.q2/qq*(3*w*pdg-g.q2-pdg*pdg)/(6*pdg*pdg)
    tr,lo=res_em.strengths(lam,rr,tt,ss,neutron)
    i0,i1,i2=moments(c,g,rule)
    transverse=(2*i0-2*v*i1+(v*v+qq)/2*i2)*w/pdg
    longitudinal=(4*i0-4*v*i1+(v*v-qq)*i2)*pdg/w*qq/g.q2
    ir=jnp.asarray(res_em.INDEX);mr=jnp.asarray(r.masses);wr=jnp.asarray(r.widths)
    factor=(1+g.q2/(4*w*w))**(1-ir)/(1+g.q2/r.mv**2)**4
    factor*=res_em.line_shape(w,mr,wr,jnp.asarray(res_em.ORBITAL),c)/norms
    upper=mr+jnp.minimum(jnp.asarray(r.nwidths)[ir],r.nwidths[1])*wr
    values=(transverse*tr+longitudinal*lo)*factor
    result=jnp.sum(jnp.where(w<=upper,values,0.))*c.alpha**2*jnp.pi/g.q2/qq*w/pdg
    result*=6*g.mass*g.kf/(pn*g.q3)*r.scale*GEV2_TO_NB
    minimum=g.center-g.amplitude*jnp.cos(g.lower)
    positive=((2*minimum-v)**2-qq>=-1e-12)|(g.lower>=jnp.pi)
    return result,positive


def dis_energy_coefficients(p,c,nd,x,q2,neutron,m,w,structure):
    """Three interior E*^-k coefficients and positive overall normalization.

    Includes the native nuclear factor in the coefficients, so positivity is
    applied to their polynomial before contraction. Requires un-clamped y.
    ``structure`` is the live (F1,F2,F5) tuple at this x and Q2.
    """
    pdg=mass(c,neutron);nu=(w*w-m*m+q2)/(2*m);ml2=c.electron_mass**2
    f1,f2,f5=structure
    coefficients=jnp.stack([f2,-nu*f2-ml2/(2*pdg)*f5,
                            nu*(x*nu+ml2/(2*pdg))*f1-(pdg*x*nu/2+ml2/4)*f2])
    coefficients*=b.nuclear_factor(nd,x)
    photon=2*pdg*x*nu
    factor=c.alpha**2*jnp.pi*pdg/(2*jnp.sin(p.weinberg_angle)**4*photon**2)
    factor*=w/(2*m*m*nu)*p.scale*GEV2_TO_NB
    return coefficients,factor


def dis_node_from_structure(p,point,pn,w,neutron,rule,join,structure,*,certified=False):
    """DIS angular contraction with externally supplied live structure functions.

    The default preserves general x/y clipping through a native-form fallback.
    ``certified=True`` avoids that fallback for checked physical DIS quadrature;
    unexpected nonempty clipped support then returns NaN, never a false value.
    For valid bound masses the DIS pion floor gives x in (0,1), and the native
    minimum-energy limit gives E*>nu and hence y<1. Empty support is exactly zero.
    """
    c=p.common;d=p.dis;g=geometry(p,point,pn,w,neutron,True)
    pdg=mass(c,neutron);energy=energy_nodes(g,rule);nu=(w*w-g.mass*g.mass+g.q2)/(2*g.mass)
    rawx=g.q2/(2*g.mass*nu);x=jnp.clip(rawx,0.,1.)
    coefficients,factor=dis_energy_coefficients(d,c,p.nuclear_dis,x,g.q2,neutron,g.mass,w,structure)
    polynomial=coefficients[0]+coefficients[1]/energy+coefficients[2]/energy**2
    # Match maximum(...,0), including its half derivative at an exact zero.
    positive=jnp.where(polynomial>0,1.,jnp.where(polynomial<0,0.,.5))
    angular=moments(c,g,rule,positive)
    wo=jnp.sqrt(pdg*pdg+2*pdg*nu*(1-x))
    sup=jnp.where(wo<c.wcut,d.nrb_scale*dis_join.evaluate(join,wo),1.)
    threshold=c.neutron_mass+c.charged_pion_mass+.001
    support=(wo>threshold)&(w>=c.neutron_mass+c.charged_pion_mass)
    fast=factor*jnp.dot(coefficients,angular)*6*g.mass*g.kf/(pn*g.q3)*sup
    fast=jnp.where(support,fast,0.)
    interior=(rawx>=0)&(rawx<=1)&jnp.all((nu/energy>=0)&(nu/energy<=1))
    empty=(g.lower>=jnp.pi)|(w<c.neutron_mass+c.charged_pion_mass)
    if certified:return jnp.where(empty,0.,jnp.where(interior,fast,jnp.nan))
    def general():
        y=jnp.clip(nu/energy,0.,1.);f1,f2,f5=structure;ml2=c.electron_mass**2
        photon=2*pdg*energy*x*y
        front=c.alpha**2*jnp.pi*pdg*energy/(2*jnp.sin(d.weinberg_angle)**4*photon**2)
        terms=y*(x*y+ml2/(2*energy*pdg))*f1+(1-y-pdg*x*y/(2*energy)-ml2/(4*energy**2))*f2-ml2/(2*pdg*energy)*f5
        bare=jnp.maximum(front*terms*b.nuclear_factor(p.nuclear_dis,x),0.)
        bare*=w/(2*g.mass*g.mass*energy*energy*y)*d.scale*GEV2_TO_NB
        reconstructed=jnp.sqrt(pdg*pdg+2*pdg*energy*y*(1-x))
        suppression=jnp.where(reconstructed<c.wcut,d.nrb_scale*jax.vmap(lambda v:dis_join.evaluate(join,v))(reconstructed),1.)
        allowed=(reconstructed>threshold)&(w>=c.neutron_mass+c.charged_pion_mass)
        jac=2*g.mass*jnp.sqrt(jnp.maximum(energy*energy-ml2,0.))*g.kf/w
        return jnp.sum(jnp.where(allowed,bare*suppression,0.)*jac*rule.phi.weights)*6*(1-g.lower/jnp.pi)*w/(2*pn*g.q3)
    # Explicit zero also avoids a fused 1-pi/pi leaving a roundoff-sized tail.
    return jnp.where(empty,0.,jax.lax.cond(interior,lambda:fast,general))


def dis_node(grid,p,point,pn,w,neutron,rule,join,*,certified=False):
    """DIS-only node compatible with sparse_c12.dis_node."""
    c=p.common;g=geometry(p,point,pn,w,neutron,True)
    x=jnp.clip(g.q2/(w*w-g.mass*g.mass+g.q2),0.,1.)
    structure=dis_em.structure_functions(grid,p.dis,c,x,g.q2,neutron)
    return dis_node_from_structure(p,point,pn,w,neutron,rule,join,structure,certified=certified)


def dis_x_moment(p,point,pn,x,neutron,rule,join,structure):
    """Reduced x-coordinate DIS density with the unchanged finite-mass angles.

    ``structure`` already includes the live nuclear factor at x. Multiplying
    this result by 3*alpha^2*pi*kf*scale*nb/(2*sin(thetaW)^4*M*Q^4*q3)
    and dp/p * dx/x gives the nuclear integral. Cancelling the W-change-of-
    variable factors before AD avoids reconstructing x from W at every node.
    Positivity, native support and the six (or configured) angle nodes remain.
    """
    c=p.common;d=p.dis;e,ep,co=point
    ki,kf,q0,q3,q2,qvec=b.lab_kinematics(c,e,ep,co)
    en=nuclear_c12.bound_energy(p.nuclear,pn,neutron)
    m2=en*en-pn*pn;m=jnp.sqrt(m2);nu=q2/(2*m*x)
    w=jnp.sqrt(m2+q2*(1/x-1));pdg=mass(c,neutron)
    t=jnp.clip((2*en*q0-q2/x)/(2*pn*q3),-1.,1.)
    cosq=qvec[2]/q3;sinq=f._positive_sqrt(1-cosq*cosq)
    aa=(en*e-pn*t*cosq*ki)/m;bb=pn*f._positive_sqrt(1-t*t)*sinq*ki/m
    emin=b.minimum_energy(c,m,w,q2,neutron,True)
    low=jnp.where(bb>0,f._acos_clipped((aa-emin)/jnp.where(bb>0,bb,1.)),
                  jnp.where(aa>emin,0.,jnp.pi))
    energy=aa-bb*jnp.cos(low+(jnp.pi-low)*rule.phi.nodes)
    f1,f2,f5=structure;ml2=c.electron_mass**2
    c1=-nu*f2-ml2/(2*pdg)*f5
    c2=nu*(x*nu+ml2/(2*pdg))*f1-(pdg*x*nu/2+ml2/4)*f2
    polynomial=f2+c1/energy+c2/(energy*energy)
    # maximum retains the native half derivative at an exactly zero term.
    integral=jnp.sum(jnp.maximum(polynomial,0.)*
                     jnp.sqrt(jnp.maximum(energy*energy-ml2,0.))*rule.phi.weights)
    wo=jnp.sqrt(pdg*pdg+pdg/m*q2*(1/x-1))
    suppression=jnp.where(wo<c.wcut,d.nrb_scale*dis_join.evaluate(join,wo),1.)
    floor=c.neutron_mass+c.charged_pion_mass
    result=m2*(1-low/jnp.pi)*integral*suppression
    support=(wo>floor+.001)&(w>=floor)
    interior=(x>=0)&(x<=1)&jnp.all((nu/energy>=0)&(nu/energy<=1))
    empty=(low>=jnp.pi)|(w<floor)
    return jnp.where(empty,0.,jnp.where(interior,jnp.where(support,result,0.),jnp.nan))

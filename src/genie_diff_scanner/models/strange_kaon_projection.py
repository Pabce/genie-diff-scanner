"""Developing single-kaon outgoing-lepton projection of the owning density.

Integrates native dTk dphi_kq with live two-body recoil support. The native
NP event geometry uses the neutron recoil mass, distinct from the proton in
its global threshold. No physical replacement of that convention is made.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
import numpy as np
from . import strange_kaon as density
from ..core.contracts import Prediction,Status


class KaonSupport(NamedTuple):
    lower: object
    upper: object
    valid: object
    nonempty: object
    supported: object


def support(energy,lepton_kinetic,costheta,*,reaction,hit_mass,lepton_mass,constants):
    """Native kaon-energy interval from the constrained recoil cosine."""
    if reaction not in ('NN','NP','PP'):raise ValueError('Explicit NN/NP/PP reaction required')
    e,tl,ct,mi,ml=map(jnp.asarray,(energy,lepton_kinetic,costheta,hit_mass,lepton_mass))
    if any(x.ndim for x in (e,tl,ct,mi,ml)):raise ValueError('Scalar outgoing state required')
    c=constants;m=c.proton_mass if reaction=='PP'else c.neutron_mass
    mf=c.neutron_mass if reaction=='NN'else c.proton_mass
    mk=c.kaon_neutral_mass if reaction=='NP'else c.kaon_charged_mass
    valid=jnp.all(jnp.isfinite(jnp.asarray(tuple(c)+(e,tl,ct,mi,ml))))&jnp.all(jnp.asarray(c)>0)&(e>0)&(tl>=0)&(ct>=-1)&(ct<=1)&(mi>0)&(ml>0)
    e,tl,ct,mi,ml=[jnp.where(valid,x,f) for x,f in ((e,2.),(tl,.6),(ct,.96),(mi,.939),(ml,.106))]
    el=tl+ml;pl=jnp.sqrt(jnp.maximum(0.,el*el-ml*ml));q2=pl*pl+e*e-2*e*pl*ct
    h=e-el+m;w2=h*h-q2;threshold=((mf+ml+mk)**2-mi*mi)/(2*mi)
    arithmetic=jnp.all(jnp.isfinite(jnp.asarray((pl,q2,h,w2,threshold))))
    opened=valid&arithmetic&(e>threshold)&(h>0)&(w2>(m+mk)**2)&(q2>=0)
    w2s=jnp.where(opened,w2,(m+mk+1.)**2);hs=jnp.where(opened,h,m+mk+1.);qs=jnp.sqrt(jnp.where(opened,q2,1.))
    momentum_product=jnp.sqrt(jnp.maximum(0.,(w2s-(m+mk)**2)*(w2s-(m-mk)**2)))
    # Boost the hadronic-rest-frame kaon interval. The exact source energy
    # veto and nonnegative Tk are retained as live physical intersections.
    center=hs*(w2s+mk*mk-m*m)/(2*w2s)
    half=qs*momentum_product/(2*w2s)
    lo=jnp.maximum(0.,center-half-mk);hi=jnp.minimum(center+half-mk,e-mk-ml-tl)
    finite_bounds=jnp.all(jnp.isfinite(jnp.asarray((momentum_product,center,half,lo,hi))))
    nonempty=opened&finite_bounds&(hi>lo)
    supported=arithmetic&finite_bounds&(~nonempty|((pl>0)&(q2>0)&(jnp.abs(ct)<1)))
    return KaonSupport(jnp.where(nonempty,lo,0.),jnp.where(nonempty,hi,0.),valid,nonempty,supported)


def prediction(parameters,energy,lepton_kinetic,costheta,*,reaction,target,probe_pdg,
               hit_mass,lepton_mass,constants,kaon_order=16,phi_order=16):
    """Raw dσ/dTl/dcos(theta_l), GeV⁻³ per nucleus; no extra azimuth factor."""
    if any(type(x)is not int or x<2 for x in (kaon_order,phi_order)):raise ValueError('Static quadrature orders >=2 required')
    if set(parameters)!=set(density.KEYS):raise ValueError('All six owning XML controls required')
    bounds=support(energy,lepton_kinetic,costheta,reaction=reaction,hit_mass=hit_mass,lepton_mass=lepton_mass,constants=constants)
    pvalid=jnp.all(jnp.isfinite(jnp.asarray(tuple(parameters.values()))))&(parameters['PionDecayConstant']>0)
    active=bounds.valid&pvalid&bounds.nonempty&bounds.supported
    z,w=np.polynomial.legendre.leggauss(kaon_order);tk=bounds.lower+(bounds.upper-bounds.lower)*jnp.asarray((z+1)/2);wt=(bounds.upper-bounds.lower)*jnp.asarray(w/2)
    z,w=np.polynomial.legendre.leggauss(phi_order);phi=jnp.pi*jnp.asarray(z+1);wp=jnp.pi*jnp.asarray(w)
    tks=jnp.broadcast_to(tk[:,None],(kaon_order,phi_order)).ravel();phis=jnp.broadcast_to(phi[None,:],(kaon_order,phi_order)).ravel();weights=jnp.where(active,(wt[:,None]*wp[None,:]).ravel(),0.)
    def evaluate(pair):
        result=density.prediction(parameters,energy,lepton_kinetic,pair[0],costheta,pair[1],reaction=reaction,target=target,probe_pdg=probe_pdg,hit_mass=hit_mass,lepton_mass=lepton_mass,constants=constants)
        return result.values[0],result.value_status[0]
    values,statuses=jax.lax.map(jax.checkpoint(evaluate),jnp.stack((tks,phis),axis=1),batch_size=8)
    value=jnp.sum(jnp.where(weights!=0,values*weights,0.));status=jnp.max(jnp.where(weights!=0,statuses,Status.OK))
    status=jnp.where(jnp.any((weights!=0)&(statuses==Status.INVALID_INPUT)),Status.INVALID_INPUT,status)
    status=jnp.where(~bounds.supported,Status.UNSUPPORTED,status)
    status=jnp.where(~bounds.valid|~pvalid,Status.INVALID_INPUT,status)
    status=jnp.where((status<=Status.PHYSICAL_ZERO)&~jnp.isfinite(value),Status.UNQUALIFIED,status)
    status=jnp.where(status<=Status.PHYSICAL_ZERO,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK),status)
    return Prediction(jnp.where(status<=Status.PHYSICAL_ZERO,value,jnp.nan)[None],status[None],jnp.where(status<=Status.PHYSICAL_ZERO,Status.UNQUALIFIED,status)[None],jnp.asarray([jnp.nan]))

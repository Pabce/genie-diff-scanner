"""Developing regular finite-Q2-bin Smith--Moniz integral.

Only the conservative full-Fermi nu interval with inactive occupancy floor is
supported. This raw quadrature has no convergence certificate and is not the
native adaptive total. XML scale and species count occur in the child once.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from genie_diff_scanner.core.contracts import Prediction, Status, Measure
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
from .res_mk_panels import continuous_panels
from . import nuclear_smith_moniz as sm
from . import nuclear_smith_moniz_projection as projection

MEASURE=Measure((), 'GeV^-2', 'per_nucleus')


class Geometry(NamedTuple):
    valid: object
    supported: object
    tie: object


def _surfaces(medium, residual_mass, energy, q):
    mi,mf,mt,ml,kf,er=medium
    u=jnp.sqrt(mi*mi+kf*kf)-er;b=u*u-kf*kf;a=(q+mf*mf-b)/2
    s=jnp.sqrt(a*a+b*q)
    low=(a*u-kf*s)/b;high=(a*u+kf*s)/b
    nuclear=((residual_mass+mf)**2+q-mt*mt)/(2*mt)
    lepton=energy*q/(q+ml*ml)-(q+ml*ml)/(4*energy)
    lower_slope=(u-kf*(a+b)/s)/(2*b)
    return low,high,nuclear,lepton,lower_slope


def geometry(medium,residual_mass,energy,q_lower,q_upper):
    """Prove the full requested box stays on one regular support profile."""
    mi,mf,mt,ml,kf,er=medium
    data=jnp.asarray((*medium,residual_mass,energy,q_lower,q_upper))
    if data.shape!=(10,):raise ValueError('Scalar medium, residual mass, energy and Q2 bounds required')
    u=jnp.sqrt(mi*mi+kf*kf)-er;b=u*u-kf*kf
    valid=(jnp.all(jnp.isfinite(data))&(mi>0)&(mf>0)&(mt>0)&(ml>0)
           &(kf>0)&(er>=0)&(residual_mass>0)&(energy>0)
           &(q_lower>0)&(q_upper>=q_lower)&(u>0)&(b>0)&(mi>er))
    low,_,nuclear,left_lepton,slope=_surfaces(medium,residual_mass,energy,q_lower)
    _,high,_,right_lepton,_=_surfaces(medium,residual_mass,energy,q_upper)
    floor=jnp.sqrt(mi*mi+kf*kf)-mi
    supported=(valid&(residual_mass+mf>mt)&(slope>1/(2*mt))&(low>nuclear)
               &(high<jnp.minimum(left_lepton,right_lepton))&(low>floor)
               &(q_lower+2*low*er-er*er>0))
    tie=((slope==1/(2*mt))|(low==nuclear)|(high==left_lepton)
         |(high==right_lepton)|(low==floor))
    return Geometry(valid,supported,valid&tie)


def integral(parameters,medium,spec,energy,residual_mass,q_lower,q_upper,*,
             constants=sm.Constants(),q_order=16,nu_order=16,momentum_order=96):
    """Raw finite-Q2 bin, complete nu interval, in GeV^-2 per nucleus.

    The sufficient geometry guard rejects unsupported boxes as UNQUALIFIED.
    Numerical error is unavailable; every successful gradient is UNQUALIFIED.
    Empty finite bins preserve physical zero after model-input validation.
    """
    if any(type(n) is not int or n<2 for n in (q_order,nu_order,momentum_order)):
        raise ValueError('Static Gaussian orders >=2 required')
    g=geometry(medium,residual_mass,energy,q_lower,q_upper)
    empty=jnp.asarray(q_lower)==jnp.asarray(q_upper)
    # Stable inactive evaluation cannot certify unsupported support. Parameter
    # and child invalidity are preserved independently of the geometric mask.
    base=sm.Medium(.939565413,.938272081,11.1748631,.1056583745,.221,.02)
    active=g.valid&g.supported&~empty
    m=sm.Medium(*(jnp.where(active,a,b) for a,b in zip(medium,base)))
    e=jnp.where(active,energy,8.);mr=jnp.where(active,residual_mass,10.2540193)
    lo=jnp.where(active,q_lower,.3);hi=jnp.where(active,q_upper,.6)
    z,w=gauss_legendre(q_order);nz,nw=gauss_legendre(nu_order)
    cuts=jnp.asarray(spec.form_factors.transfer_cuts(parameters))
    edges=continuous_panels(lo,hi,cuts,jnp.empty(0))
    span=jnp.log(edges[1:]/edges[:-1])[:,None]
    nodes=edges[:-1,None]*jnp.exp(span*z)
    qs=nodes.ravel();qw=(span*nodes*w).ravel()
    def ordinate(pair):
        q,weight=pair
        lower,upper,_,_,_=_surfaces(m,mr,e,q)
        mi,mf,mt,ml,kf,er=m
        zero=(q+mf*mf-(mi-er)**2)/(2*(mi-er))
        interior=(zero>lower)&(zero<upper)
        middle=jnp.where(interior,zero,lower)
        starts=jnp.stack((lower,middle));ends=jnp.stack((middle,upper))
        nu=starts[:,None]+(ends-starts)[:,None]*nz
        weights=(ends-starts)[:,None]*nw
        child=projection.density(parameters,m,spec,e,q,nu,constants=constants,order=momentum_order)
        good=jnp.all(child.value_status[0]<=Status.PHYSICAL_ZERO)
        bad=jnp.any(child.value_status[0]==Status.INVALID_INPUT)
        value=weight*jnp.sum(weights*child.values[0])
        return value,good,bad
    values,good,bad=jax.lax.map(jax.checkpoint(ordinate),(qs,qw))
    finite=jnp.isfinite(jnp.sum(values))
    valid=g.valid&~jnp.any(bad)
    accepted=valid&(empty|(g.supported&jnp.all(good)&finite))
    value=jnp.where(empty,0.,jnp.sum(values))
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(~accepted,Status.UNQUALIFIED,
                     jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK)))
    value=jnp.where(accepted,value,jnp.nan)
    derivative=jnp.where(status>1,status,jnp.where(g.tie,Status.UNDEFINED_DERIVATIVE,Status.UNQUALIFIED))
    return Prediction(value[None],status[None],derivative[None],jnp.full((1,),jnp.nan))

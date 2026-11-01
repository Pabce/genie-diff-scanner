"""Developing regular equation-domain Smith--Moniz nuclear total.

This is a raw deterministic projection of the unchanged public 2D density.
It is not a copy of the default adaptive integrator or finite-tolerance native
threshold minimizer. Refinement and native evidence are required separately.
"""
import jax
import jax.numpy as jnp
from diff_xsec.core.contracts import Prediction,Status,Measure
from diff_xsec.numerics.moving_boundary import gauss_legendre
from . import nuclear_smith_moniz as sm
from . import nuclear_smith_moniz_projection as projection
from . import nuclear_smith_moniz_threshold as opening
from . import nuclear_smith_moniz_q2 as qgeometry
from . import nuclear_smith_moniz_phase as phase
from . import nuclear_smith_moniz_total_geometry as outer
from . import nuclear_smith_moniz_inner_geometry as inner
from . import nuclear_smith_moniz_endpoint_geometry as endpoint
from .res_mk_panels import continuous_panels

MEASURE=Measure((),'GeV^-2','per_nucleus',support_description='Raw regular equation-defined nuclear Smith-Moniz Q2/nu integral; native96 momentum projection by default')


def integral(parameters,medium,spec,energy,residual_mass,*,constants=sm.Constants(),
             q_order=8,nu_order=12,momentum_order=96):
    """Raw regular A>=4 total with live physical boundaries and all controls.

    Positive regular endothermic nuclear inputs only. Native minimizer/fallback
    behavior, A<4, exact topology ties and all numerical convergence claims
    remain separate. Physical below-threshold zero requires valid model inputs;
    unsupported geometry is UNQUALIFIED, never an accepted zero. Species and
    XML normalization are already supplied once by the projected child.
    """
    if any(type(n) is not int or n<2 for n in (q_order,nu_order,momentum_order)):
        raise ValueError('Static Gaussian orders >=2 required')
    data=jnp.asarray((*medium,residual_mass,energy))
    if data.shape!=(8,):raise ValueError('Scalar medium, residual mass and energy required')
    mi,mf,mt,ml,kf,er,mr,e=data
    input_valid=(jnp.all(jnp.isfinite(data))&(mi>0)&(mf>0)&(mt>0)&(ml>0)
                 &(kf>0)&(er>=0)&(mi>er)&(mr>0)&(e>0))
    base=sm.Medium(.939565413,.938272081,11.1748631,.1056583745,.221,.025)
    # Model-input validation precedes every support/empty-domain shortcut.
    probe=projection.density(parameters,base,spec,8.,.3,.2,constants=constants,order=2)
    input_valid &= probe.value_status[0]!=Status.INVALID_INPUT
    threshold=opening.threshold(medium,residual_mass)
    below=threshold.valid&(e<=threshold.value)
    geometry_work=input_valid&threshold.valid&~below
    m=sm.Medium(*(jnp.where(geometry_work,a,b) for a,b in zip(medium,base)))
    se=jnp.where(geometry_work,e,8.);sr=jnp.where(geometry_work,mr,10.2540193)
    qrange=qgeometry.q2_bounds(m,sr,se)
    supported=threshold.valid&qrange.valid&~qrange.empty
    work=geometry_work&supported
    qlow=jnp.where(work,qrange.low,.3);qhigh=jnp.where(work,qrange.high,.6)
    cuts=outer.outer_switches(m,sr,se,qlow,qhigh)
    extra=endpoint.endpoint_switches(m,sr,se,qlow,qhigh)
    all_cuts=jnp.concatenate((cuts.cuts,extra.cuts));active=jnp.concatenate((cuts.active,extra.active))
    coincident=jnp.any((all_cuts[:,None]==all_cuts[None,:])&active[:,None]&active[None,:]
                       &jnp.triu(jnp.ones((22,22),dtype=bool),1))
    edges=continuous_panels(qlow,qhigh,all_cuts,jnp.empty(0))
    z,zw=gauss_legendre(q_order);v,vw=gauss_legendre(nu_order)
    def qpoint(q):
        bounds=phase.transfer_bounds(m,sr,se,q)
        joins=inner.inner_switches(m,q,bounds.low,bounds.high)
        vedges=continuous_panels(bounds.low,bounds.high,joins.cuts,jnp.empty(0))
        def nu_panel(pair):
            lo,hi=pair
            def compute(_):
                nu=lo+(hi-lo)*v
                child=projection.density(parameters,m,spec,se,q,nu,constants=constants,order=momentum_order)
                return (jnp.sum((hi-lo)*vw*child.values[0]),
                        jnp.all(child.value_status[0]<=Status.PHYSICAL_ZERO),
                        jnp.any(child.value_status[0]==Status.INVALID_INPUT))
            return jax.lax.cond(hi>lo,compute,lambda _:(jnp.asarray(0.),jnp.asarray(True),jnp.asarray(False)),None)
        values,good,bad=jax.lax.map(jax.checkpoint(nu_panel),jnp.stack((vedges[:-1],vedges[1:]),axis=1))
        return jnp.sum(values),bounds.valid&joins.valid&jnp.all(good),jnp.any(bad),bounds.tie|joins.tie
    def qpanel(pair):
        lo,hi=pair
        def compute(_):
            span=jnp.log(hi/lo);q=lo*jnp.exp(span*z);weights=span*q*zw
            values,good,bad,tie=jax.lax.map(jax.checkpoint(qpoint),q)
            return jnp.sum(weights*values),jnp.all(good),jnp.any(bad),jnp.any(tie)
        return jax.lax.cond(hi>lo,compute,lambda _:(jnp.asarray(0.),jnp.asarray(True),jnp.asarray(False),jnp.asarray(False)),None)
    def compute(_):
        values,good,bad,tie=jax.lax.map(jax.checkpoint(qpanel),jnp.stack((edges[:-1],edges[1:]),axis=1))
        return jnp.sum(values),cuts.valid&extra.valid&jnp.all(good),jnp.any(bad),cuts.tie|extra.tie|coincident|jnp.any(tie)
    value,good,bad,tie=jax.lax.cond(work,compute,lambda _:(jnp.asarray(0.),jnp.asarray(True),jnp.asarray(False),jnp.asarray(False)),None)
    accepted=input_valid&~bad&threshold.valid&(below|(supported&good&jnp.isfinite(value)&(value>=0)))
    status=jnp.where(~input_valid|bad,Status.INVALID_INPUT,jnp.where(~accepted,Status.UNQUALIFIED,
                    jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK)))
    boundary=threshold.tie|(e==threshold.value)|jnp.where(work,qrange.tie|tie,False)
    gradient=jnp.where(status>1,status,jnp.where(boundary,Status.UNDEFINED_DERIVATIVE,Status.UNQUALIFIED))
    return Prediction(jnp.atleast_1d(jnp.where(accepted,value,jnp.nan)),jnp.atleast_1d(status),jnp.atleast_1d(gradient),jnp.full((1,),jnp.nan))

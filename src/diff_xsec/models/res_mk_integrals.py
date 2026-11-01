"""Distinct MK2020 native-total and supported-density integral profiles.

Native SPPXSecWithCache::d3XSecMK_dWQ2CosTheta_E sets both skip bits,
uses its own Wcut, and bypasses MK-WMax. Supported-density integration retains
MK-WMax as well. All W panels, Q² limits and quadrature weights remain live.
These deterministic rules require native/refinement qualification per profile;
they do not reproduce the legacy optional energy-spline cache.
"""
import jax
import jax.numpy as jnp
import numpy as np
from . import res_mk as mk,res_mk_panels as panels


def _sqrt_nonnegative(value):
    return jnp.where(value>=0,jnp.where(value>0,jnp.sqrt(jnp.where(value>0,value,1.)),0.),jnp.nan)


def _geometry(parameters,energy,channel,probe,constants,wcut,retain_model_cut):
    current,_=mk.channel_info(channel,probe);mf=mk.LEPTON_MASSES[abs(probe)] if current=='CC' else 0.
    lo,hi,_,_=mk.bounds(energy,jnp.asarray(1.3),final_mass=mf,constants=constants)
    hi=jnp.where(wcut>=lo,jnp.minimum(hi,wcut),hi)
    if retain_model_cut:hi=jnp.where(parameters['MK-WMax']>=lo,jnp.minimum(hi,parameters['MK-WMax']),hi)
    m=(constants.proton_mass+constants.neutron_mass)/2;threshold=((m+constants.pion_mass+mf)**2-m*m)/(2*m)
    return lo,hi,mf,threshold


def unit_cube_density(parameters,energy,coordinates,*,channel,probe,branching,constants=mk.Constants(),resonances=tuple(range(18)),integrator_wcut=-1.,author_code=False):
    """CC fresh-total integrand, GeV^-2 per unit cube; no MK-WMax cut.

    NC evaluation is diagnostic only: the analytic zero lower Q² boundary here
    differs from undefined square roots of native floating-point residuals.
    The public native_total rejects that unresolved NC numerical profile.
    """
    e=jnp.asarray(energy);x=jnp.asarray(coordinates)
    if x.shape[-1:]!=(3,):raise ValueError('Expected three unit-cube coordinates')
    _,_,mf,threshold=_geometry(parameters,e,channel,probe,constants,integrator_wcut,False)
    safe_e=jnp.where(jnp.isfinite(e)&(e>=threshold),e,20.)
    lo,hi,_,_=_geometry(parameters,safe_e,channel,probe,constants,integrator_wcut,False)
    w2=lo*lo+(hi*hi-lo*lo)*x[...,0];w=jnp.sqrt(w2)
    _,_,ql,qh=mk.bounds(safe_e,w,final_mass=mf,constants=constants);sl,sh=_sqrt_nonnegative(ql),_sqrt_nonnegative(qh)
    sq=sl+(sh-sl)*x[...,1];q=sq*sq;c=-1+2*x[...,2]
    value=mk.raw(parameters,safe_e,w,q,c,channel=channel,probe=probe,branching=branching,constants=constants,resonances=resonances,author_code=author_code)
    result=value*sq*(hi*hi-lo*lo)*(sh-sl)*2/w
    valid=jnp.isfinite(e)&(e>0)&jnp.isfinite(integrator_wcut)&jnp.all(jnp.isfinite(x)&(x>=0)&(x<=1),axis=-1)
    # The density validation checks all numerical input domains even below threshold.
    valid &= jnp.isfinite(mk.density(parameters,20.,1.4,.3,0.,channel=channel,probe=probe,branching=branching,constants=constants,resonances=resonances,author_code=author_code))
    return jnp.where(valid,jnp.where(e<threshold,0.,result),jnp.nan)


def _integral(parameters,energy,*,retain_model_cut,channel,probe,branching,constants=mk.Constants(),resonances=tuple(range(18)),integrator_wcut=-1.,author_code=False,w_lower=None,w_upper=None,w_order=16,q_order=24,pion_order=24):
    for order in (w_order,q_order,pion_order):
        if isinstance(order,bool) or not isinstance(order,int) or order<2:raise ValueError('Quadrature orders must be integers >=2')
    e=jnp.asarray(energy);lo,hi,mf,threshold=_geometry(parameters,e,channel,probe,constants,integrator_wcut,retain_model_cut)
    valid=jnp.isfinite(e)&(e>0)&jnp.isfinite(integrator_wcut)
    valid &= jnp.isfinite(mk.density(parameters,20.,1.4,.3,0.,channel=channel,probe=probe,branching=branching,constants=constants,resonances=resonances,author_code=author_code))
    if w_lower is not None:valid &= jnp.isfinite(w_lower)&(w_lower>0);lo=jnp.maximum(lo,w_lower)
    if w_upper is not None:valid &= jnp.isfinite(w_upper)&(w_upper>0);hi=jnp.minimum(hi,w_upper)
    if w_lower is not None and w_upper is not None:valid &= w_upper>=w_lower
    nonempty=valid&(e>=threshold)&(hi>lo)
    xn,xw=np.polynomial.legendre.leggauss(w_order);qn,qw=np.polynomial.legendre.leggauss(q_order);cn,cw=np.polynomial.legendre.leggauss(pion_order)
    wt=jnp.asarray((xn+1)/2);ww=jnp.asarray(xw/2);qt=jnp.asarray((qn+1)/2);qw=jnp.asarray(qw/2);cn=jnp.asarray(cn);cw=jnp.asarray(cw)
    def calculate():
        edges=panels.continuous_panels(lo,hi,jnp.array([parameters['MK-NonResBkg-VWmin'],parameters['MK-NonResBkg-VWmax']]),jnp.asarray(constants.masses))
        def at_w(w):
            _,_,ql,qh=mk.bounds(e,w,final_mass=mf,constants=constants)
            # This is the supported-density NC profile, not native SPP's
            # numerically undefined sqrt of a signed zero-scale residual.
            if mf==0.:ql=jnp.asarray(0.)
            sl,sh=_sqrt_nonnegative(ql),_sqrt_nonnegative(qh)
            sq=sl+(sh-sl)*qt;q=sq*sq
            values=mk.raw(parameters,e,w,q[:,None],cn[None,:],channel=channel,probe=probe,branching=branching,constants=constants,resonances=resonances,author_code=author_code)
            return jnp.dot(qw*2*sq*(sh-sl),values@cw)
        def panel(pair):
            a,b=pair
            def nonzero():
                u=(1-jnp.cos(jnp.pi*wt))/2;w=a+(b-a)*u;wj=(b-a)*jnp.pi*jnp.sin(jnp.pi*wt)/2
                return jnp.dot(ww*wj,jax.lax.map(at_w,w))
            return jax.lax.cond(b>a,nonzero,lambda:jnp.asarray(0.))
        return jnp.sum(jax.lax.map(panel,(edges[:-1],edges[1:])))
    value=jax.lax.cond(nonempty,calculate,lambda:jnp.asarray(0.))
    return jnp.where(valid,value,jnp.nan)


def native_total(parameters,energy,**kwargs):
    """Deterministic integral of the native fresh-total integrand, GeV^-2.

    This profile supports CC only. MK-WMax is inactive here. The optional
    integrator_wcut is the distinct
    SPPXSec Wcut XML read. Numerical native GSL convergence is recorded separately.
    """
    current,_=mk.channel_info(kwargs['channel'],kwargs['probe'])
    if current=='NC':
        raise NotImplementedError('Pinned native MK NC total has undefined sqrt(Q2min) geometry; use the separately named supported-density integral profile')
    return _integral(parameters,energy,retain_model_cut=False,**kwargs)


def supported_integral(parameters,energy,**kwargs):
    """Integral retaining model MK-WMax and optional integrator Wcut, GeV^-2."""
    return _integral(parameters,energy,retain_model_cut=True,**kwargs)

"""Developing Bardin IMD expression with explicit truncated-Li2 quadrature.

Independent numerical expression of GENIE Collaboration's BardinIMDRadCorPXSec.
The native helper integrates log(1-z*t)/t over [0.01,0.99]; it is not the full
mathematical dilogarithm. Raw rules require refinement. Native compatibility and
kinematic derivatives are not yet qualified. No continuous physics XML is read.
"""
from typing import NamedTuple
import jax.numpy as jnp
import numpy as np
from . import leptonic,bardin_quadrature


class Constants(NamedTuple):
    electron_mass:float=leptonic.ELECTRON_MASS
    muon_mass:float=leptonic.MUON_MASS
    fermi_constant:float=leptonic.FERMI_CONSTANT
    alpha:float=1/137.03599976


def li2_truncated(z,*,order=64):
    """Converged-rule target for the native truncated integral; real z<=1."""
    if type(order) is not int or order<2:raise ValueError('Static Gaussian order >=2 required')
    z=jnp.asarray(z);valid=jnp.isfinite(z)&(z<=1);safe=jnp.where(valid,z,0.)
    x,w=np.polynomial.legendre.leggauss(order);t=jnp.asarray(.5+.49*x);weight=jnp.asarray(.49*w)
    value=jnp.sum(weight*jnp.log1p(-safe[...,None]*t)/t,axis=-1)
    return jnp.where(valid,value,jnp.nan)


def polynomials(r,y):
    """Literal decimal polynomial coefficients from the pinned implementation."""
    r2=r*r;r3=r2*r
    coefficients=jnp.asarray([
        [-.19444444*r3,(.083333333+.29166667*r)*r2,-.58333333*r-.5*r2-r3/6,-1.30555560+3.125*r+.375*r2,-.91666667-.25*r,.041666667],
        [0.,.5*r2,.5*r-2*r2,.25-.75*r+1.5*r2,.5,0.],
        [.16666667*r3,.25*r2*(1-r),r-.5*r2,.66666667,0.,0.],
        [0.,r2,r*(1-4*r),1.5*r2,1.,0.],
        [.16666667*r3,-.25*r2*(1+r),.5*r*(1+3*r),-1.9166667+2.25*r-1.5*r2,-.5,0.],
        [0.,.16666667*r2,-.25*r*(r+.33333333),1.25*(r+.33333333),.5,0.]])
    return coefficients@jnp.power(y,jnp.arange(-3,3,dtype=jnp.float64))


def radiative_term(re,r,y,*,li2_order=64,li2_profile='converged'):
    """Fa on the open internal domain 0<r<y<1 and re>0."""
    if li2_profile=='converged':li=lambda z:li2_truncated(z,order=li2_order)
    elif li2_profile=='native_qk31':li=lambda z:bardin_quadrature.native_li2(z).value
    elif li2_profile=='native_qk31_ordered':
        from jax.lax import optimization_barrier
        r,y=optimization_barrier((r,y))
        li=lambda z:bardin_quadrature.native_li2_ordered(optimization_barrier(z))[0]
    else:raise ValueError('Explicit converged or native_qk31 Li2 profile required')
    pp=polynomials(r,y);ry=r/y;yr=y/r
    return ((1-r)*(jnp.log(y*y/(r*re))*jnp.log1p(-ry)+jnp.log(yr)*jnp.log1p(-y)-li(r)+li(y)+li((r-y)/(1-y))+1.5*(1-r)*jnp.log1p(-r))
        +.5*(1+3*r)*(li((1-ry)/(1-r))-li((y-r)/(1-r))-jnp.log(yr)*jnp.log((y-r)/(1-r)))
        +pp[0]-pp[1]*jnp.log(r)-pp[2]*jnp.log(re)+pp[3]*jnp.log(y)+pp[4]*jnp.log1p(-y)+pp[5]*(1-ry)*jnp.log1p(-ry))


def support(energy,*,constants=Constants(),final_mass=leptonic.MUON_MASS,epsilon=leptonic.NATIVE_Y_EPSILON):
    """Intersection of native KPhaseSpace and the internal Bardin y guard."""
    e=jnp.asarray(energy);me=constants.electron_mass;mm=constants.muon_mass
    safe=jnp.where(e>0,e,1.);re=.5*me/safe;r=(mm*mm/(me*me))*re
    inner_max=jnp.minimum(1+re+r*re/(1+re),1-1e-5)
    lo=jnp.maximum(epsilon,1-inner_max)
    hi=jnp.minimum(1-r-re,1-(final_mass*final_mass+me*me)/(2*me*safe)-epsilon)
    threshold=jnp.maximum(0.,.5*(mm*mm-me*me)/me)
    return lo,hi,e>threshold


def density(parameters,energy,y,*,probe=14,electrons=1,constants=Constants(),
            final_mass=leptonic.MUON_MASS,epsilon=leptonic.NATIVE_Y_EPSILON,li2_order=64,
            li2_profile='converged'):
    """Raw dσ/dy_native in GeV^-2, y_native=1-E_mu/E for physical IMD.

    ``converged`` preserves the Gaussian truncated-integral target.
    ``native_qk31`` uses the separately bounded native numerical helper; its
    order is fixed, so li2_order applies only to the converged profile.
    Neither raw profile supplies a global derivative/convergence certificate.
    """
    if parameters:raise ValueError('Bardin density has no active continuous physics XML controls')
    if probe!=14:raise NotImplementedError('Only the physical native IMD nu_mu profile is declared')
    e,y=map(jnp.asarray,(energy,y));me,mm,gf,alpha=constants
    valid=(jnp.all(jnp.isfinite(jnp.asarray(tuple(constants)+(final_mass,epsilon,electrons))))&(me>0)&(mm>0)&(gf>0)&(alpha>0)&(final_mass>0)&(epsilon>=0)
           &jnp.isfinite(e)&(e>0)&jnp.isfinite(y)&(electrons>=0)&(electrons==jnp.floor(electrons)))
    lo,hi,above=support(e,constants=constants,final_mass=final_mass,epsilon=epsilon)
    safe_e=jnp.where(valid,e,20.);safe_me=jnp.where(valid,me,leptonic.ELECTRON_MASS);safe_mm=jnp.where(valid,mm,leptonic.MUON_MASS)
    re0=.5*safe_me/safe_e;r0=(safe_mm*safe_mm/(safe_me*safe_me))*re0;yb=1-y
    phase_hi=1-(final_mass*final_mass+me*me)/(2*me*safe_e)-epsilon
    # Preserve the native comparisons after y->1-y, including endpoint rounding.
    accepted=valid&above&(y>=epsilon)&(y<=phase_hi)&(yb>=r0+re0)&(yb<=jnp.minimum(1+re0+r0*re0/(1+re0),1-1e-5))
    es=jnp.where(accepted,e,20.);ys=jnp.where(accepted,1-y,.8)
    mes=jnp.where(valid,me,leptonic.ELECTRON_MASS);mms=jnp.where(valid,mm,leptonic.MUON_MASS)
    re=.5*mes/es;r=(mms*mms/(mes*mes))*re
    # Neutral inactive algebra protects both eager reverse mode and vmap.
    re=jnp.where(accepted,re,1e-5);r=jnp.where(accepted,r,.4)
    value=2*gf*gf*me*e/jnp.pi*((1-r)+alpha/jnp.pi*radiative_term(re,r,ys,li2_order=li2_order,li2_profile=li2_profile))*electrons
    return jnp.where(valid,jnp.where(accepted,value,0.),jnp.nan)


def native_mesh_density_envelope(energy,y,*,constants=Constants(),final_mass=leptonic.MUON_MASS,
                                 epsilon=leptonic.NATIVE_Y_EPSILON,electrons=1):
    """Radiative rate uncertainty from unresolved first-panel tie ordering."""
    e,y=map(jnp.asarray,(energy,y))
    me,mm,gf,alpha=constants
    safe_e=jnp.where(jnp.isfinite(e)&(e>0),e,20.)
    re=.5*me/safe_e
    r=(mm*mm/(me*me))*re
    yb=1-y
    threshold=jnp.maximum(0.,.5*(mm*mm-me*me)/me)
    phase_hi=1-(final_mass*final_mass+me*me)/(2*me*safe_e)-epsilon
    accepted=((e>threshold)&(y>=epsilon)&(y<=phase_hi)&(yb>=r+re)&
              (yb<=jnp.minimum(1+re+r*re/(1+re),1-1e-5)))
    es=jnp.where(accepted,e,20.)
    yb=jnp.where(accepted,yb,.8)
    r=jnp.where(accepted,r,.4)
    gap=bardin_quadrature.native_mesh_value_envelope
    first=gap(r)+gap(yb)+gap((r-yb)/(1-yb))
    second=gap((1-r/yb)/(1-r))+gap((yb-r)/(1-r))
    value=2*gf**2*me*es/jnp.pi*electrons*(alpha/jnp.pi)*(first+.5*(1+3*r)*second)
    return jnp.where(accepted,value,0.)

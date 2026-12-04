"""Moving-support quadrature of the fixed nuclear-state native CC QE measure.

A raw fixed rule reports no error estimate. The checked wrapper compares two
rules and reports value convergence only; gradient refinement is separate.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
import numpy as np
from . import nuclear_qel_angles as a,nuclear_qel_com as q,free_weak as w
from ..core.contracts import Prediction,Status,Measure

MEASURE=Measure((),'GeV^-2','per_nucleus',kind='total',support_description='Angular integral at one fixed nuclear state; no initial-state nuclear average')

class Panels(NamedTuple):
    edges: object
    above_threshold: object
    degenerate: object
    valid: object

class AngularRule(NamedTuple):
    q2: object
    phi: object
    weights: object
    valid: object
    supported_coordinate: object
    degenerate: object


@jax.custom_jvp
def _polynomial_roots(c):
    """Real quadratic/linear roots, with inactive roots at -1 (Q²>=0)."""
    aa,bb,cc=c;disc=bb*bb-4*aa*cc
    quadratic=aa!=0;linear=(aa==0)&(bb!=0)
    root=jnp.sqrt(jnp.where(disc>0,disc,1.));root=jnp.where(disc>=0,jnp.where(disc==0,0.,root),0.)
    t=-.5*(bb+jnp.where(bb>=0,1.,-1.)*root)
    r1=t/jnp.where(quadratic,aa,1.);r2=cc/jnp.where(t!=0,t,1.)
    r2=jnp.where(t!=0,r2,-bb/(2*jnp.where(quadratic,aa,1.)))
    line=-cc/jnp.where(linear,bb,1.)
    return jnp.where(quadratic&(disc>=0),jnp.array([r1,r2]),jnp.where(linear,jnp.array([line,line]),jnp.array([-1.,-1.])))


@_polynomial_roots.defjvp
def _polynomial_roots_jvp(primal,tangent):
    c,=primal;dc,=tangent;roots=_polynomial_roots(c);aa,bb,cc=c;da,db,dd=dc
    denominator=2*aa*roots+bb;real=((aa!=0)&(bb*bb-4*aa*cc>=0))|((aa==0)&(bb!=0));regular=real&(denominator!=0)
    dr=-(roots*roots*da+roots*db+dd)/jnp.where(regular,denominator,1.)
    return roots,jnp.where(regular,dr,0.)


def _constraints(f,state,spec,energy,final_mass):
    slope=jnp.where(f.q2_slope>0,f.q2_slope,1.)
    a0=f.gamma*(f.lepton_energy_star+f.pstar*f.beta_parallel*f.q2_center/slope)
    a1=-f.gamma*f.pstar*f.beta_parallel/slope
    scale=(f.gamma*f.pstar*f.beta_perpendicular)**2
    b2=-scale/slope**2;b1=2*scale*f.q2_center/slope**2;b0=scale*(1-f.q2_center**2/slope**2)
    eps=f.energy_shift
    # Each physical condition is C0+C1*Q²+D*B(Q²)*cos(phi)>0.
    q0=jnp.array([energy-eps-a0,-a1,-1.]) if spec.binding_mode!='OnShell' else jnp.array([1.,0.,0.])
    pauli=jnp.array([f.total_energy-jnp.sqrt(final_mass**2+state.pauli_kf**2)-a0,-a1,-1.]) if spec.do_pauli and spec.binding_mode!='OnShell' else jnp.array([1.,0.,0.])
    spacelike=jnp.array([2*eps*(energy-a0)-eps*eps,1-2*eps*a1,-2*eps])
    return jnp.stack((q0,pauli,spacelike)),jnp.array([b2,b1,b0])


def panels(f,state,spec,energy,*,final_mass=None):
    """All moving Q² crossings: azimuth endpoints and competing constraints."""
    mf=(w.PROTON_MASS if spec.target.neutron else w.NEUTRON_MASS) if final_mass is None else final_mass
    constraints,bpoly=_constraints(f,state,spec,energy,mf);roots=[];degenerate=jnp.asarray(False)
    low=f.q2_low;high=jnp.maximum(low,f.q2_high)
    for c0,c1,d in constraints:
        poly=jnp.array([c1*c1,2*c0*c1,c0*c0])-d*d*bpoly
        values=_polynomial_roots(poly);roots.append(values)
        disc=poly[1]**2-4*poly[0]*poly[2]
        degenerate=degenerate|((poly[0]!=0)&(disc==0)&jnp.any((values>low)&(values<high)))
    for i,j in ((0,1),(0,2),(1,2)):
        ci,cj=constraints[i],constraints[j];c0=ci[0]*cj[2]-cj[0]*ci[2];c1=ci[1]*cj[2]-cj[1]*ci[2]
        roots.append(_polynomial_roots(jnp.array([0.,c1,c0]))[:1])
        degenerate=degenerate|((ci[2]!=0)&(cj[2]!=0)&(c0==0)&(c1==0))
    edges=jnp.sort(jnp.concatenate((jnp.array([low,high]),jnp.clip(jnp.concatenate(roots),low,high))))
    valid=f.valid
    if spec.do_pauli and spec.binding_mode!='OnShell':valid=valid&jnp.isfinite(state.pauli_kf)&(state.pauli_kf>=0)
    return Panels(edges,f.above_threshold&(high>low),degenerate|(f.beta_perpendicular==0),valid)


def rule(state,spec,energy,*,order=24,phi_order=16,coordinate='log_q2',initial_mass=None,final_mass=None,lepton_mass=None,q2_min=w.NATIVE_Q2_MIN):
    """Quadrature nodes/weights after exact Q² and azimuth support splitting.

    A sin² map at each panel/azimuth endpoint regularizes algebraic endpoint
    behavior by a change of variables; it does not smooth the physical cuts.
    """
    if order<2 or phi_order<2:raise ValueError('Quadrature orders must be >=2')
    if coordinate not in ('log_q2','linear_q2'):raise ValueError('Unknown transfer coordinate')
    options=dict(initial_mass=initial_mass,final_mass=final_mass,lepton_mass=lepton_mass,q2_min=q2_min)
    f=a.frame(state,spec,energy,**options);p=panels(f,state,spec,energy,final_mass=final_mass)
    x,wx=map(jnp.asarray,np.polynomial.legendre.leggauss(order));v,wv=map(jnp.asarray,np.polynomial.legendre.leggauss(phi_order));u=(x+1)/2;v=(v+1)/2;wx=wx/2;wv=wv/2
    t=jnp.sin(jnp.pi*u/2)**2;dt=jnp.pi/2*jnp.sin(jnp.pi*u)
    lo,hi=p.edges[:-1,None],p.edges[1:,None];nonempty=(hi>lo)&p.above_threshold
    supported=(p.edges[0]>0) if coordinate=='log_q2' else jnp.asarray(True)
    if coordinate=='log_q2':
        safe_lo=jnp.where((lo>0)&nonempty,lo,1.);safe_hi=jnp.where((hi>0)&nonempty,hi,safe_lo)
        width=jnp.log(safe_hi/safe_lo);transfer=safe_lo*jnp.exp(width*t);jac=transfer*width*dt
    else:
        width=jnp.where(nonempty,hi-lo,0.);transfer=lo+width*t;jac=width*dt
    # Empty panels must not feed angular coordinate endpoints to inactive AD.
    transfer=jnp.where(nonempty,transfer,jnp.where(f.q2_low>0,f.q2_low+.37*jnp.maximum(f.q2_high-f.q2_low,0.),1.))
    intervals=jax.vmap(lambda value:a.azimuth_interval(f,state,spec,energy,value,final_mass=final_mass))(transfer.reshape(-1))
    phit=jnp.sin(jnp.pi*v/2)**2;phid=jnp.pi/2*jnp.sin(jnp.pi*v)
    width=intervals.high-intervals.low;phi=intervals.low[:,None]+width[:,None]*phit
    phi=jnp.where(intervals.nonempty[:,None],phi,.73)
    weights=2*(jac*wx).reshape(-1,1)*width[:,None]*phid*wv
    return AngularRule(jnp.broadcast_to(transfer.reshape(-1,1),phi.shape).reshape(-1),phi.reshape(-1),weights.reshape(-1),p.valid&jnp.all(intervals.valid),supported,p.degenerate)


def integral(parameters,state,spec,energy,*,order=24,phi_order=16,coordinate='log_q2',**options):
    """Raw fixed-rule angular integral; error and numerical acceptance unknown."""
    geometry={k:v for k,v in options.items() if k in ('initial_mass','final_mass','lepton_mass','q2_min')}
    r=rule(state,spec,energy,order=order,phi_order=phi_order,coordinate=coordinate,**geometry)
    predictions=jax.vmap(lambda transfer,phi:a.differential(parameters,state,spec,energy,transfer,phi,**options))(r.q2,r.phi)
    finite=jnp.all(jnp.isfinite(predictions.values[:,0]));valid=r.valid&finite
    value=jnp.where(valid&r.supported_coordinate,jnp.sum(r.weights*predictions.values[:,0]),jnp.nan)
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(~r.supported_coordinate,Status.UNSUPPORTED,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK)))
    boundary = r.degenerate
    if options.get('form_factors') is not None:
        boundary |= jnp.any((r.weights > 0) & (predictions.gradient_status[:, 0] == Status.UNDEFINED_DERIVATIVE))
    gradient=jnp.where(status==Status.INVALID_INPUT,Status.INVALID_INPUT,jnp.where(status==Status.UNSUPPORTED,Status.UNSUPPORTED,jnp.where(boundary,Status.UNDEFINED_DERIVATIVE,Status.OK)))
    return Prediction(jnp.atleast_1d(value),jnp.atleast_1d(status),jnp.atleast_1d(gradient),jnp.full((1,),jnp.nan))


def checked_integral(parameters,state,spec,energy,*,order=24,phi_order=16,rtol=1e-5,atol=0.,**options):
    """Two-rule value check. Error is an estimator, not a rigorous bound.

    This wrapper does not claim numerical gradient convergence. Inspecting AD
    of the raw rule and comparing derivative refinements remains separate.
    """
    coarse=integral(parameters,state,spec,energy,order=order,phi_order=phi_order,**options)
    fine=integral(parameters,state,spec,energy,order=2*order,phi_order=2*phi_order,**options)
    error=jnp.abs(fine.values-coarse.values);accepted=error<=atol+rtol*jnp.abs(fine.values)
    tolerances=jnp.isfinite(rtol)&(rtol>0)&jnp.isfinite(atol)&(atol>=0)
    valid=(fine.value_status==Status.OK)|(fine.value_status==Status.PHYSICAL_ZERO)
    status=jnp.where(~tolerances,Status.INVALID_INPUT,jnp.where(valid&~accepted,Status.NONCONVERGED,fine.value_status))
    accepted_status=(status==Status.OK)|(status==Status.PHYSICAL_ZERO)
    gradient=jnp.where(accepted_status,jnp.where(fine.gradient_status==Status.UNDEFINED_DERIVATIVE,Status.UNDEFINED_DERIVATIVE,Status.UNQUALIFIED),status)
    return Prediction(jnp.where(tolerances,fine.values,jnp.nan),status,gradient,error)

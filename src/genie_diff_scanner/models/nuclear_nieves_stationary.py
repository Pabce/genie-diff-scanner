"""Developing zero-momentum Nieves angular integral, no RPA/Coulomb/shift.

The native angular measure is projected through the exact physical COM map.
Two monotone Lindhard inequalities retain the literal positive imaginary veto
floor. This is neither a nuclear-state average nor native XSec(kPSQ2fE).
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
import numpy as np
from . import nuclear_qel_com as com, nuclear_nieves as point, free_weak as weak
from .nuclear_qel_stationary import State
from ..core.contracts import Prediction,Status,Measure

MEASURE=Measure((),'GeV^-2','per_nucleus',kind='total',
    support_description='Stationary bound Nieves angular integral; no RPA, Coulomb, Qvalue shift, debug average or nuclear-state average')


class Support(NamedTuple):
    low:object
    high:object
    q2_center:object
    q2_slope:object
    bound_energy:object
    q2_offset:object
    valid:object
    nonempty:object
    boundary:object
    roots:object
    active_roots:object


def _residuals(x,u):
    """Unsquared Lindhard inequalities in stationary recoil energy transfer.

    The algebraic form of g-M avoids subtracting nearly equal O(1) energies.
    The source derivation proves equality and strict monotonicity on u>=0,T>0.
    """
    mi,mf,k1,k2=x;mass=(mi+mf)/2;d=mi-mf
    transfer=2*mi*u+mi*mi-mf*mf
    dq=jnp.sqrt(u*u+transfer);ef1=jnp.sqrt(mass*mass+k1*k1);ef2=jnp.sqrt(mass*mass+k2*k2)
    delta=2*jnp.pi*point.NATIVE_SMALL/(mass*mass)
    g=mass+d*d/(4*mi)*(transfer+4*mass*mass)/(transfer+jnp.sqrt(transfer*(transfer+d*d)))
    return jnp.stack((ef2-ef1-u-delta*dq,g-ef1-delta*dq))


def _first(x,u):return _residuals(x,u)[0]
def _second(x,u):return _residuals(x,u)[1]


def _bisect(function,x,lo,hi):
    """Unique decreasing root; brackets are algorithmic, endpoints explicit."""
    left_zero=function(x,lo)==0;right_zero=function(x,hi)==0
    a=jnp.where(left_zero,lo,jnp.where(right_zero,hi,lo));b=jnp.where(left_zero,lo,hi)
    def step(_,ab):
        a,b=ab;mid=(a+b)/2;value=function(x,mid)
        return jnp.where(value==0,mid,jnp.where(value>0,mid,a)),jnp.where(value==0,mid,jnp.where(value>0,b,mid))
    a,b=jax.lax.fori_loop(0,80,step,(a,b));return (a+b)/2


@jax.custom_jvp
def _root1(x,lo,hi):return _bisect(_first,x,lo,hi)


@_root1.defjvp
def _root1_jvp(primals,tangents):
    x,lo,hi=primals;tx,_,_=tangents;u=_root1(x,lo,hi)
    slope=jax.grad(lambda y:_first(x,y))(u)
    return u,-jax.jvp(lambda y:_first(y,u),(x,),(tx,))[1]/slope


@jax.custom_jvp
def _root2(x,lo,hi):return _bisect(_second,x,lo,hi)


@_root2.defjvp
def _root2_jvp(primals,tangents):
    x,lo,hi=primals;tx,_,_=tangents;u=_root2(x,lo,hi)
    slope=jax.grad(lambda y:_second(x,y))(u)
    return u,-jax.jvp(lambda y:_second(y,u),(x,),(tx,))[1]/slope


def support(state,spec,energy,*,lindhard_kf_initial,lindhard_kf_final,
            initial_mass=None,final_mass=None,lepton_mass=None,
            q2_min=weak.NATIVE_Q2_MIN):
    """Exact interval in u=Erecoil-mi for the declared stationary nuclear law.

    Positive masses and nonnegative ordered Fermi momenta are required. The
    native antineutrino swap occurs after initial/final species resolution.
    Native threshold and competing boundary equalities remain unqualified.
    """
    if not isinstance(state,State):raise TypeError('An explicit zero-momentum stationary State is required')
    if not isinstance(spec,com.Spec):raise TypeError('Explicit native QEL target/binding specification required')
    if spec.binding_mode=='OnShell':raise NotImplementedError('First stationary nuclear profile excludes the native assume-free branch')
    mi=(weak.NEUTRON_MASS if spec.target.neutron else weak.PROTON_MASS) if initial_mass is None else initial_mass
    mf=(weak.PROTON_MASS if spec.target.neutron else weak.NEUTRON_MASS) if final_mass is None else final_mass
    ml=weak.LEPTON_MASSES[abs(spec.probe_pdg)] if lepton_mass is None else lepton_mass
    x=jnp.asarray((mi,mf,lindhard_kf_initial,lindhard_kf_final,energy,ml,q2_min))
    if x.shape!=(7,):raise ValueError('Scalar stationary masses, Fermi inputs, energy and cut required')
    bound=com.bind(state.fixed(),spec,mi)
    valid=bound.valid&jnp.all(jnp.isfinite(x))&(mi>0)&(mf>0)&(ml>=0)&(energy>0)&(q2_min>=0)
    valid &= (lindhard_kf_initial>=0)&(lindhard_kf_final>=0)
    if spec.do_pauli:valid &= jnp.isfinite(state.pauli_kf)&(state.pauli_kf>=0)
    safe=jnp.where(valid,x,jnp.asarray((.94,.939,.22,.22,2.,.105,1e-4)))
    smi,smf,k1,k2,e,sml,cut=safe;mb=jnp.where(valid,bound.energy,.915)
    if spec.probe_pdg<0:k1,k2=k2,k1
    low,high,allowed=weak.weak_q2_limits(e,mb,smf,sml,q2_min=cut)
    invariant=mb*mb+2*e*mb;threshold=(smf+sml)**2
    ss=jnp.where(invariant>threshold,invariant,(smf+sml+1.)**2);root_s=jnp.sqrt(ss)
    el=(ss-smf*smf+sml*sml)/(2*root_s);pstar=com._positive_sqrt(el*el-sml*sml);beam=e*mb/root_s
    center=2*beam*el-sml*sml;slope=2*beam*pstar
    delta=smi*smi-smf*smf;offset=delta-(smi-mb)**2
    physical_low=(low-offset)/(2*mb);upper=(high-offset)/(2*mb)
    candidates=[physical_low,jnp.asarray(0.),(point.NATIVE_SMALL-delta)/(2*smi)]
    if spec.do_pauli:candidates.append(jnp.sqrt(smf*smf+jnp.where(valid,state.pauli_kf,0.)**2)-smi)
    candidates=jnp.stack(candidates);lower=jnp.max(candidates)
    geometric=valid&allowed&(invariant>threshold)&(upper>lower)
    tie=(invariant==threshold)|(upper==lower)|(jnp.count_nonzero(candidates==lower)>1)
    xx=jnp.stack((smi,smf,k1,k2))
    def roots(_):
        flo=_residuals(xx,lower);fhi=_residuals(xx,upper)
        active=(flo>0)&(fhi<=0);empty=jnp.any(fhi>0)
        r1=jax.lax.cond(active[0],lambda _:_root1(xx,lower,upper),lambda _:lower,None)
        r2=jax.lax.cond(active[1],lambda _:_root2(xx,lower,upper),lambda _:lower,None)
        values=jnp.stack((r1,r2));selected=jnp.where(active,values,-jnp.inf)
        new_lower=jnp.maximum(lower,jnp.max(selected))
        root_tie=jnp.any(flo==0)|jnp.any(fhi==0)|jnp.all(active)&(r1==r2)
        return new_lower,~empty,root_tie,values,active
    lower,accepted,root_tie,root_values,active=jax.lax.cond(geometric,roots,
        lambda _:(lower,jnp.asarray(True),jnp.asarray(False),jnp.full((2,),lower),jnp.zeros(2,dtype=bool)),None)
    nonempty=geometric&accepted&(upper>lower);boundary=valid&(tie|root_tie)
    return Support(jnp.where(valid,lower,jnp.nan),jnp.where(valid,upper,jnp.nan),center,slope,mb,offset,
                   valid,nonempty,boundary,root_values,active)


def integral(parameters,state,spec,energy,*,lindhard_kf_initial,lindhard_kf_final,
             order=32,coordinate='log_q2',**options):
    """Raw stationary dOmega integral with live native Lindhard lower bounds.

    Errors are unavailable and every successful raw gradient is unqualified.
    This API does not implement RPA, Coulomb, Qvalue shift or PrintDebugData.
    The ordered Lindhard inputs are independent of binding and Pauli inputs.
    """
    if type(order) is not int or order<2:raise ValueError('Static integer order >=2 required')
    if coordinate not in ('log_q2','linear_q2'):raise ValueError('Unknown transfer coordinate')
    geometry={k:v for k,v in options.items() if k in ('initial_mass','final_mass','lepton_mass','q2_min')}
    region=support(state,spec,energy,lindhard_kf_initial=lindhard_kf_initial,lindhard_kf_final=lindhard_kf_final,**geometry)
    args=dict(options,lindhard_kf_initial=lindhard_kf_initial,lindhard_kf_final=lindhard_kf_final)
    preflight=point.differential(parameters,state.fixed(),spec,energy,.23,.71,**args)
    valid=region.valid&(preflight.value_status[0]!=Status.INVALID_INPUT)
    qlow=2*region.bound_energy*region.low+region.q2_offset;qhigh=2*region.bound_energy*region.high+region.q2_offset
    supported=(qlow>0)|~region.nonempty if coordinate=='log_q2' else jnp.asarray(True)
    x,w=np.polynomial.legendre.leggauss(order);nodes=jnp.asarray((x+1)/2);weights=jnp.asarray(w/2)
    def active(_):
        if coordinate=='log_q2':
            width=jnp.log(qhigh/qlow);transfer=qlow*jnp.exp(width*nodes);jacobian=transfer*width
        else:
            width=qhigh-qlow;transfer=qlow+width*nodes;jacobian=jnp.full_like(nodes,width)
        cosine=(region.q2_center-transfer)/region.q2_slope
        children=jax.vmap(lambda c:point.differential(parameters,state.fixed(),spec,energy,c,.71,**args))(cosine)
        statuses=children.value_status[:,0];accepted=(statuses==Status.OK)|(statuses==Status.PHYSICAL_ZERO)
        child_status=jnp.where(jnp.any(statuses==Status.INVALID_INPUT),Status.INVALID_INPUT,
            jnp.max(jnp.where(accepted,Status.OK,statuses)))
        value=jnp.sum(weights*jacobian*(2*jnp.pi/region.q2_slope)*children.values[:,0])
        return value,child_status
    value,child_status=jax.lax.cond(valid&supported&region.nonempty,active,
        lambda _:(jnp.asarray(0.),jnp.asarray(Status.OK)),None)
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(~supported,Status.UNSUPPORTED,
        jnp.where(child_status>Status.PHYSICAL_ZERO,child_status,
        jnp.where(~jnp.isfinite(value)|(value<0),Status.UNQUALIFIED,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK)))))
    accepted=(status==Status.OK)|(status==Status.PHYSICAL_ZERO)
    gradient=jnp.where(accepted,jnp.where(region.boundary,Status.UNDEFINED_DERIVATIVE,Status.UNQUALIFIED),status)
    return Prediction(jnp.atleast_1d(jnp.where(accepted,value,jnp.nan)),jnp.atleast_1d(status),jnp.atleast_1d(gradient),jnp.full((1,),jnp.nan))

"""Stationary nuclear CCQE angular measure in a restricted scalar state space.

Spatial momentum is identically zero and is not an input coordinate. This is
the native fixed-state contraction, including its physical form-factor masses
and shifted transfer. It is not a free-nucleon mass substitution. Raw numerical
rules require independent value and gradient refinement before acceptance.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
import numpy as np
from . import nuclear_qel_com as q, free_weak as w
from ..core.contracts import Measure, Prediction, Status

MEASURE=Measure((), 'GeV^-2', 'per_nucleus', kind='total',
                support_description='Zero-spatial-momentum nuclear state; no nuclear-state or vertex average')


class State(NamedTuple):
    removal: object
    nucleus_mass: object
    remnant_mass: object
    isobar_mass: object
    kf_initial: object
    kf_final: object
    pauli_kf: object

    def fixed(self):
        return q.State(jnp.zeros(3), *self)


class Support(NamedTuple):
    low: object
    high: object
    center: object
    slope: object
    nonempty: object
    valid: object
    boundary: object
    lower_candidates: object


def support(state, spec, energy, *, initial_mass=None, final_mass=None,
            lepton_mass=None, q2_min=w.NATIVE_Q2_MIN):
    """Physical Q² interval intersected with exact stationary nuclear cuts.

    Ordinary derivatives apply only within the zero-momentum state space.
    Threshold equality and competing active-boundary ties remain unqualified.
    """
    if not isinstance(state,State):
        raise TypeError('An explicit stationary State without a momentum coordinate is required')
    mi=(w.NEUTRON_MASS if spec.target.neutron else w.PROTON_MASS) if initial_mass is None else initial_mass
    mf=(w.PROTON_MASS if spec.target.neutron else w.NEUTRON_MASS) if final_mass is None else final_mass
    ml=w.LEPTON_MASSES[abs(spec.probe_pdg)] if lepton_mass is None else lepton_mass
    bound=q.bind(state.fixed(),spec,mi)
    valid=bound.valid&jnp.isfinite(energy)&(energy>0)&jnp.isfinite(mf)&(mf>0)
    valid=valid&jnp.isfinite(ml)&(ml>=0)&jnp.isfinite(q2_min)&(q2_min>=0)
    if spec.do_pauli and spec.binding_mode!='OnShell':
        valid=valid&jnp.isfinite(state.pauli_kf)&(state.pauli_kf>=0)
    mb=jnp.where(bound.valid,bound.energy,mi)
    e=jnp.where(jnp.isfinite(energy)&(energy>0),energy,1.)
    low,high,allowed=w.weak_q2_limits(e,mb,mf,ml,q2_min=q2_min)
    invariant=mb*mb+2*e*mb;threshold=(mf+ml)**2
    safe_s=jnp.where(invariant>threshold,invariant,(mf+ml+1.)**2)
    root=jnp.sqrt(safe_s);el=(safe_s-mf*mf+ml*ml)/(2*root)
    pstar=q._positive_sqrt(el*el-ml*ml);beam_star=e*mb/root
    center=2*beam_star*el-ml*ml;slope=2*beam_star*pstar
    epsilon=mi-mb
    # q0=(Q²+mf²-mb²)/(2mb), Qtilde²=Q²+2epsilon*q0-epsilon².
    shifted=(epsilon*epsilon-epsilon*(mf*mf-mb*mb)/mb)/(1+epsilon/mb)
    candidates=[low,shifted]
    if spec.binding_mode!='OnShell':
        candidates.append(2*mb*epsilon-mf*mf+mb*mb)
        if spec.do_pauli:
            candidates.append(2*mb*jnp.sqrt(mf*mf+state.pauli_kf**2)-mb*mb-mf*mf)
    candidates=jnp.stack(candidates);lower=jnp.max(candidates)
    nonempty=allowed&(invariant>threshold)&(high>lower)&valid
    tied=jnp.count_nonzero(candidates==lower)>1
    boundary=(invariant==threshold)|(high==lower)|tied
    return Support(jnp.where(valid,lower,jnp.nan),jnp.where(valid,high,jnp.nan),
                   center,slope,nonempty,valid,boundary,candidates)


def integral(parameters,state,spec,energy,*,order=32,coordinate='log_q2',**options):
    """Raw stationary angular integral using dΩ=2π dQ²/(2 E* p*).

    Values retain physical zeros and invalid inputs separately. Error estimates
    are unavailable, and numerical gradient convergence is not inferred. Use
    explicit coarse/fine rules in validation; no high-energy dispatch occurs.
    """
    if type(order) is not int or order<2:raise ValueError('A static integer order >=2 is required')
    if coordinate not in ('log_q2','linear_q2'):raise ValueError('Unknown transfer coordinate')
    geometry={key:value for key,value in options.items() if key in ('initial_mass','final_mass','lepton_mass','q2_min')}
    region=support(state,spec,energy,**geometry)
    preflight=q.differential(parameters,state.fixed(),spec,energy,.23,.71,**options)
    valid=region.valid&(preflight.value_status[0]!=Status.INVALID_INPUT)
    supported=(region.low>0)|~region.nonempty if coordinate=='log_q2' else jnp.asarray(True)
    x,weights=np.polynomial.legendre.leggauss(order);u=jnp.asarray((x+1)/2);weights=jnp.asarray(weights/2)
    def active(_):
        if coordinate=='log_q2':
            width=jnp.log(region.high/region.low)
            transfer=region.low*jnp.exp(width*u);jacobian=transfer*width
        else:
            width=region.high-region.low;transfer=region.low+width*u;jacobian=jnp.full_like(u,width)
        cosine=(region.center-transfer)/region.slope
        children=jax.vmap(lambda c:q.differential(parameters,state.fixed(),spec,energy,c,.71,**options))(cosine)
        accepted=(children.value_status[:,0]==Status.OK)|(children.value_status[:,0]==Status.PHYSICAL_ZERO)
        finite=jnp.all(accepted)&jnp.all(jnp.isfinite(children.values[:,0]))
        value=jnp.sum(weights*jacobian*(2*jnp.pi/region.slope)*children.values[:,0])
        return jnp.where(finite,value,jnp.nan),finite
    value,child_valid=jax.lax.cond(valid&supported&region.nonempty,active,
                                  lambda _:(jnp.asarray(0.),jnp.asarray(True)),operand=None)
    valid=valid&child_valid&jnp.isfinite(value)
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(~supported,Status.UNSUPPORTED,
        jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK)))
    gradient=jnp.where((status==Status.OK)|(status==Status.PHYSICAL_ZERO),
        jnp.where(region.boundary,Status.UNDEFINED_DERIVATIVE,Status.UNQUALIFIED),status)
    return Prediction(jnp.atleast_1d(jnp.where(valid&supported,value,jnp.nan)),
                      jnp.atleast_1d(status),jnp.atleast_1d(gradient),jnp.full((1,),jnp.nan))

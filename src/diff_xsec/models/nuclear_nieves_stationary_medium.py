"""Developing stationary Nieves RPA-on, Coulomb-off angular projection.

Pinned GENIE b230cbdd, NievesQELCCPXSec::LmunuAnumu/CNCTCLimUcalc and
QELUtils COM measure. Uses actual empty-target provider selection and explicit
binding/Pauli state inputs; no nuclear-state average or debug tensor.
"""
import jax
import jax.numpy as jnp
import numpy as np
from . import nuclear_nieves_stationary as stationary
from . import nuclear_nieves_provider as point,nuclear_nieves_fermi as fermi
from ..core.contracts import Prediction,Status,Measure

State=stationary.State
MEASURE=Measure((),'GeV^-2','per_nucleus',kind='total',
    support_description='Stationary bound Nieves RPA angular integral; no Coulomb, shift, debug averaging or nuclear-state average')


def integral(parameters,state,spec,energy,*,radius,local_branch,table=None,
             hbarc=.19732698040000002,order=32,coordinate='log_q2',**options):
    """Raw RPA-on stationary angular projection with actual provider inputs.

    Coulomb, Qvalue shifts, OnShell and debug averaging are outside this API.
    The support theorem is unchanged by RPA coefficients. Polarization branch
    convergence and positive child status require their own evidence; a signed
    child keeps the whole projection UNQUALIFIED. No native Integral claim.
    """
    if type(order) is not int or order<2:raise ValueError('Static integer order >=2 required')
    if coordinate not in ('log_q2','linear_q2'):raise ValueError('Unknown transfer coordinate')
    geometry={k:v for k,v in options.items() if k in ('initial_mass','final_mass','lepton_mass','q2_min')}
    inputs=fermi.resolve(spec.target,radius,local_branch=local_branch,hbarc=hbarc,table=table)
    region=stationary.support(state,spec,energy,lindhard_kf_initial=inputs.kf_initial,lindhard_kf_final=inputs.kf_final,**geometry)
    args=dict(options,radius=radius,local_branch=local_branch,table=table,hbarc=hbarc,
              do_rpa=True,do_coulomb=False,relative_q_shift=0.,potential=0.)
    preflight=point.differential_at_potential(parameters,state.fixed(),spec,energy,.23,.71,**args)
    valid=inputs.valid&region.valid&(preflight.value_status[0]!=Status.INVALID_INPUT)
    qlow=2*region.bound_energy*region.low+region.q2_offset;qhigh=2*region.bound_energy*region.high+region.q2_offset
    supported=(qlow>0)|~region.nonempty if coordinate=='log_q2' else jnp.asarray(True)
    x,w=np.polynomial.legendre.leggauss(order);nodes=jnp.asarray((x+1)/2);weights=jnp.asarray(w/2)
    def active(_):
        if coordinate=='log_q2':
            width=jnp.log(qhigh/qlow);transfer=qlow*jnp.exp(width*nodes);jacobian=transfer*width
        else:
            width=qhigh-qlow;transfer=qlow+width*nodes;jacobian=jnp.full_like(nodes,width)
        cosine=(region.q2_center-transfer)/region.q2_slope
        children=jax.vmap(lambda c:point.differential_at_potential(parameters,state.fixed(),spec,energy,c,.71,**args))(cosine)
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

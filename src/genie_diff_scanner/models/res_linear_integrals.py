"""Developing fresh-density totals of the explicit physical RESXSec recipe.

This is an ordered sum of the two live free-hit child integrals. Native cached
energy splines and unequal-width BWNorm histories are separate contracts.
Raw fixed-order values have no convergence or derivative certificate.
"""
import jax.numpy as jnp
from ..core.contracts import Prediction,Status
from . import res_linear as composition,res_weak as rs,res_bskln as brs,native_dispatch


def integral(parameters,energy,*,current,probe,hit,resonance,counts,
             normalise=False,constants=rs.Constants(),charged_pion_mass=.13957018,
             tau_table=None,w_order=32,q_order=48):
    """Raw scalar free-hit total in GeV^-2; both required children execute.

    All continuous leaves, child-specific W caps and shared normalization
    widths stay live. A separate refinement/native profile must qualify the
    supplied orders and fixed Simpson topology. Energy is hit-rest energy.
    """
    if jnp.asarray(energy).ndim:raise ValueError('Scalar total energy required; use vmap')
    pr,pb=composition.child_parameters(parameters,current=current)
    opts=dict(current=current,probe=probe,hit=hit,resonance=resonance,counts=counts,
              constants=constants,w_order=w_order,q_order=q_order)
    vr=rs.integral(pr,energy,tau_table=tau_table,**opts)
    vb=brs.integral(pb,energy,profile=composition.BRS_PROFILE,charged_pion_mass=charged_pion_mass,**opts)
    valid=rs._valid(pr,constants,jnp.asarray(energy),jnp.asarray(1.2),jnp.asarray(.2))
    valid &= rs._valid(pb,constants,jnp.asarray(energy),jnp.asarray(1.2),jnp.asarray(.2))
    valid &= jnp.isfinite(charged_pion_mass)&(charged_pion_mass>0)
    def child(value):
        status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(~jnp.isfinite(value),Status.UNQUALIFIED,
                    jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK)))
        return Prediction(jnp.asarray(value)[None],status[None],
                          jnp.where(status<=Status.PHYSICAL_ZERO,Status.UNQUALIFIED,status)[None],jnp.asarray([jnp.nan]))
    result=native_dispatch.linear_prediction(parameters['coefficients'],(child(vr),child(vb)),normalise=normalise,integral=True)
    return Prediction(jnp.where(valid,result.values,jnp.nan),jnp.where(valid,result.value_status,Status.INVALID_INPUT),
                      jnp.where(valid,result.gradient_status,Status.INVALID_INPUT),result.errors)

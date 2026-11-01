"""Developing physical XSecLinearCombinations/RESXSec density composition.

The actual child order is RS/NoPauliBlock, then BRS/NoPauliBlock. The three
normalization-width controls are explicitly shared: native BWNorm caches by
resonance only, so unequal widths would introduce first-use history. All nodes
and normalization values stay live inside each child's fixed Simpson cell.
This bounded schema does not certify arbitrary native cache histories.
"""
import jax.numpy as jnp
from ..core.contracts import Prediction,Status
from . import res_weak as rs,res_bskln as brs,native_dispatch


BRS_PROFILE=brs.Profile('BRS','MiniBooNE','MiniBooNE')


def child_parameters(parameters,*,current):
    """Resolve explicit consumer namespaces; equal defaults imply no binding."""
    expected={'coefficients','normalization_widths','rs','brs'}
    if current=='NC':expected.add('helicity')
    if set(parameters)!=expected:raise ValueError('Explicit RESXSec namespaces required')
    shared=parameters['normalization_widths']
    if set(shared)!=set(rs.WIDTH_KEYS):raise ValueError('All three shared normalization widths required')
    angle={'WeinbergAngle':parameters['helicity']['WeinbergAngle']} if current=='NC' else {}
    if current=='NC' and set(parameters['helicity'])!={'WeinbergAngle'}:raise ValueError('Named shared NC helicity angle required')
    common=shared|angle
    if set(parameters['rs'])!=set(rs.parameter_keys(current))-set(common):raise ValueError('Wrong RS consumer controls')
    if set(parameters['brs'])!=set(brs.parameter_keys(current,BRS_PROFILE))-set(common):raise ValueError('Wrong BRS consumer controls')
    for x in (*shared.values(),*angle.values(),*parameters['rs'].values(),*parameters['brs'].values()):
        if jnp.asarray(x).ndim:raise ValueError('XML scalar leaves must be scalar')
    coefficients=jnp.asarray(parameters['coefficients'])
    if coefficients.shape!=(2,):raise ValueError('Exactly two ordered linear coefficients required')
    return parameters['rs']|common,parameters['brs']|common


def density(parameters,energy,w,q2,*,current,probe,hit,resonance,counts,
            normalise=False,constants=rs.Constants(),charged_pion_mass=.13957018,
            tau_table=None):
    """Raw free-hit d²sigma/dW dQ² in GeV^-5, with a leading component axis.

    Normalise is discrete. Both required children execute even at zero weight.
    Native support masks and ordered coefficient arithmetic are retained;
    malformed inputs override a zero support mask. Raw derivatives/numerical
    errors need the separate native/refinement certificate. No native Integral.
    """
    pr,pb=child_parameters(parameters,current=current)
    vr=rs.density(pr,energy,w,q2,current=current,probe=probe,hit=hit,
                  resonance=resonance,counts=counts,constants=constants,tau_table=tau_table)
    vb=brs.density(pb,energy,w,q2,current=current,probe=probe,hit=hit,
                   resonance=resonance,counts=counts,constants=constants,
                   profile=BRS_PROFILE,charged_pion_mass=charged_pion_mass)
    e,w,q=map(jnp.asarray,(energy,w,q2))
    valid=rs._valid(pr,constants,e,w,q)&rs._valid(pb,constants,e,w,q)
    valid &= jnp.isfinite(charged_pion_mass)&(charged_pion_mass>0)
    support=rs.support(constants,e,w,q,current=current,probe=probe,hit=hit)
    def child(v):
        status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(~jnp.isfinite(v),Status.UNQUALIFIED,jnp.where(v==0,Status.PHYSICAL_ZERO,Status.OK)))
        return Prediction(v[None],status[None],jnp.where(status<=Status.PHYSICAL_ZERO,Status.UNQUALIFIED,status)[None],jnp.full_like(v[None],jnp.nan))
    result=native_dispatch.linear_prediction(parameters['coefficients'],(child(vr),child(vb)),normalise=normalise,kinematic_support=jnp.stack((support[None],support[None])))
    status=jnp.where(valid[None],result.value_status,Status.INVALID_INPUT)
    return Prediction(jnp.where(valid[None],result.values,jnp.nan),status,
                      jnp.where(valid[None],result.gradient_status,Status.INVALID_INPUT),result.errors)

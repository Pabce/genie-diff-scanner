"""Numerical acceptance wrappers for the unchanged direct Patton CEvNS kernel.

Density moments and transfer quadrature are refined separately. Differences
are error estimators, not rigorous bounds. Value acceptance never silently
qualifies derivatives; the upper-limit XML derivative has a separate check.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from . import cevns as c
from ..core.contracts import Prediction,Status
from ..numerics.moving_boundary import gauss_legendre


class ValueAssessment(NamedTuple):
    prediction: Prediction
    moment_relative_changes: object
    density_error: object
    transfer_error: object


class UpperDerivativeAssessment(NamedTuple):
    prediction: Prediction
    derivative: object
    status: object
    errors: object

    @property
    def parameter_name(self):
        return 'nuclear-density-moment-gsl-upper-limit'


def _success(status):
    return (status==Status.OK)|(status==Status.PHYSICAL_ZERO)


def _assess(coarse,middle,fine,moments0,moments1,rtol,atol,moment_rtol):
    density_error=jnp.abs(middle.values-coarse.values)
    transfer_error=jnp.abs(fine.values-middle.values)
    error=density_error+transfer_error
    moment_scale=jnp.where(moments1>0,moments1,1.)
    moment_change=jnp.abs(moments1-moments0)/moment_scale
    moments_ok=jnp.all(jnp.isfinite(moments0)&jnp.isfinite(moments1)&(moments0>0)&(moments1>0))
    moments_ok=moments_ok&jnp.all(moment_change<=moment_rtol)
    controls=jnp.isfinite(rtol)&(rtol>0)&jnp.isfinite(atol)&(atol>=0)&jnp.isfinite(moment_rtol)&(moment_rtol>0)
    accepted=moments_ok&jnp.isfinite(error)&(error<=atol+rtol*jnp.abs(fine.values))
    accepted=accepted&_success(coarse.value_status)&_success(middle.value_status)
    status=jnp.where(~controls,Status.INVALID_INPUT,
        jnp.where(_success(fine.value_status)&~accepted,Status.NONCONVERGED,fine.value_status))
    gradient=jnp.where(_success(status),
        jnp.where(fine.gradient_status==Status.UNDEFINED_DERIVATIVE,Status.UNDEFINED_DERIVATIVE,Status.UNQUALIFIED),status)
    result=Prediction(jnp.where(controls,fine.values,jnp.nan),status,gradient,jnp.where(controls,error,jnp.nan))
    return ValueAssessment(result,moment_change,density_error,transfer_error)


def assess_differential(p,target,mass,energy,q2,*,moment_order=512,rtol=1e-7,atol=0.,moment_rtol=1e-8,**options):
    """Assess differential values, retaining the leading component/point axes."""
    low,high=gauss_legendre(moment_order),gauss_legendre(2*moment_order)
    coarse=c.differential(p,target,mass,energy,q2,low,**options)
    fine=c.differential(p,target,mass,energy,q2,high,**options)
    return _assess(coarse,fine,fine,c.density_moments(p,target,low),c.density_moments(p,target,high),rtol,atol,moment_rtol)


def checked_differential(*args,**kwargs):
    return assess_differential(*args,**kwargs).prediction


def _rules(moment_order,q_order):
    return gauss_legendre(moment_order),gauss_legendre(2*moment_order),gauss_legendre(q_order),gauss_legendre(2*q_order)


def _assess_integral(fn,p,target,moment_order,q_order,rtol,atol,moment_rtol):
    m0,m1,q0,q1=_rules(moment_order,q_order)
    coarse,middle,fine=fn(p,m0,q0),fn(p,m1,q0),fn(p,m1,q1)
    return _assess(coarse,middle,fine,c.density_moments(p,target,m0),c.density_moments(p,target,m1),rtol,atol,moment_rtol)


def assess_integral(p,target,mass,energy,*,moment_order=512,q_order=64,rtol=1e-7,atol=0.,moment_rtol=1e-8,lower=None,upper=None):
    """Separate moment and Q² refinement of a total or finite Q² bin."""
    fn=lambda parameters,m,q:c.integral(parameters,target,mass,energy,m,q,lower=lower,upper=upper)
    return _assess_integral(fn,p,target,moment_order,q_order,rtol,atol,moment_rtol)


def checked_integral(*args,**kwargs):
    return assess_integral(*args,**kwargs).prediction


def assess_recoil_bin(p,target,mass,energy,lower,upper,*,moment_order=512,q_order=64,rtol=1e-7,atol=0.,moment_rtol=1e-8):
    fn=lambda parameters,m,q:c.recoil_bin(parameters,target,mass,energy,lower,upper,m,q)
    return _assess_integral(fn,p,target,moment_order,q_order,rtol,atol,moment_rtol)


def checked_recoil_bin(*args,**kwargs):
    return assess_recoil_bin(*args,**kwargs).prediction


def checked_upper_derivative(p,target,mass,energy,*,moment_order=512,q_order=64,
        rtol=1e-7,atol=0.,moment_rtol=1e-8,gradient_rtol=1e-6,gradient_atol=0.,lower=None,upper=None):
    """Separately assess the one active XML derivative of a Q² integral.

    The derivative error budget is scaled by max(|derivative|,|value|/scale),
    with scale=max(1,|upper_multiplier|), so a nearly inactive coordinate has
    an explicit absolute sensitivity budget. The returned prediction retains
    UNQUALIFIED generic gradient status; ``status`` covers only the named XML
    coordinate and does not qualify second derivatives or phase-two constants.
    """
    m0,m1,q0,q1=_rules(moment_order,q_order)
    def evaluate(u,m,q):return c.integral(p._replace(upper_multiplier=u),target,mass,energy,m,q,lower=lower,upper=upper)
    values=[];derivatives=[]
    upper_value=jnp.asarray(p.upper_multiplier,dtype=jnp.result_type(p.upper_multiplier,1.))
    for m,q in ((m0,q0),(m1,q0),(m1,q1)):
        values.append(evaluate(p.upper_multiplier,m,q))
        derivatives.append(jax.jvp(lambda u:evaluate(u,m,q).values,(upper_value,),(jnp.ones_like(upper_value),))[1])
    assessment=_assess(*values,c.density_moments(p,target,m0),c.density_moments(p,target,m1),rtol,atol,moment_rtol)
    error=jnp.abs(derivatives[1]-derivatives[0])+jnp.abs(derivatives[2]-derivatives[1])
    scale=jnp.maximum(1.,jnp.abs(p.upper_multiplier))
    sensitivity=jnp.maximum(jnp.abs(derivatives[2]),jnp.abs(values[2].values)/scale)
    controls=jnp.isfinite(gradient_rtol)&(gradient_rtol>0)&jnp.isfinite(gradient_atol)&(gradient_atol>=0)
    passed=jnp.isfinite(error)&jnp.isfinite(derivatives[2])&(error<=gradient_atol+gradient_rtol*sensitivity)
    status=jnp.where(~controls,Status.INVALID_INPUT,
        jnp.where(~_success(assessment.prediction.value_status),assessment.prediction.value_status,
        jnp.where(values[2].gradient_status==Status.UNDEFINED_DERIVATIVE,Status.UNDEFINED_DERIVATIVE,
        jnp.where(passed,Status.OK,Status.NONCONVERGED))))
    return UpperDerivativeAssessment(assessment.prediction,jnp.where(controls,derivatives[2],jnp.nan),status,jnp.where(controls,error,jnp.nan))

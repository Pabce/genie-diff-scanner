"""Paired-rule numerical checks for explicit stationary Nieves profiles.

These estimates do not certify native equivalence or a support topology.
The generic Prediction never acquires gradient qualification from a value
check. Named-coordinate derivatives have their own numerical status array.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..core.contracts import Prediction, Status


class ValueAssessment(NamedTuple):
    prediction: Prediction
    coarse: Prediction
    fine: Prediction


class CoordinateAssessment(NamedTuple):
    value: ValueAssessment
    derivatives: object
    coordinate_status: object
    derivative_errors: object


def _rules(coarse_order, fine_order):
    if type(coarse_order) is not int or type(fine_order) is not int:
        raise TypeError('Static integer quadrature orders required')
    if coarse_order < 2 or fine_order <= coarse_order:
        raise ValueError('Require fine_order > coarse_order >= 2')


def _scalar(value, name):
    value = jnp.asarray(value)
    if value.ndim:
        raise ValueError(name+' must be scalar')
    return value


def _success(status):
    return (status == Status.OK) | (status == Status.PHYSICAL_ZERO)


def _compare(coarse, fine, rtol, atol):
    if not isinstance(coarse, Prediction) or not isinstance(fine, Prediction):
        raise TypeError('Rule evaluator must return shared Prediction')
    if coarse.values.shape != fine.values.shape or fine.values.ndim == 0:
        raise ValueError('Matching explicit component-first values required')
    for result in (coarse, fine):
        if result.value_status.shape != result.values.shape or result.gradient_status.shape != result.values.shape:
            raise ValueError('Status axes must match component-first values')
    rtol, atol = _scalar(rtol,'rtol'), _scalar(atol,'atol')
    controls = jnp.isfinite(rtol) & (rtol > 0) & jnp.isfinite(atol) & (atol >= 0)
    error = jnp.abs(fine.values-coarse.values)
    malformed = (_success(fine.value_status) & ~jnp.isfinite(fine.values))
    malformed |= (_success(coarse.value_status) & ~jnp.isfinite(coarse.values))
    malformed |= ((fine.value_status == Status.PHYSICAL_ZERO) & (fine.values != 0))
    malformed |= ((coarse.value_status == Status.PHYSICAL_ZERO) & (coarse.values != 0))
    invalid = malformed | (fine.value_status == Status.INVALID_INPUT) | (coarse.value_status == Status.INVALID_INPUT)
    converged = jnp.isfinite(error) & (error <= atol+rtol*jnp.abs(fine.values))
    status = jnp.where(~_success(fine.value_status), fine.value_status,
        jnp.where(~_success(coarse.value_status), coarse.value_status,
        jnp.where(converged, fine.value_status, Status.NONCONVERGED)))
    status = jnp.where(invalid | ~controls, Status.INVALID_INPUT, status)
    undefined = (coarse.gradient_status == Status.UNDEFINED_DERIVATIVE) | (fine.gradient_status == Status.UNDEFINED_DERIVATIVE)
    gradient = jnp.where(_success(status),
        jnp.where(undefined, Status.UNDEFINED_DERIVATIVE, Status.UNQUALIFIED), status)
    prediction = Prediction(jnp.where(invalid | ~controls,jnp.nan,fine.values),status,gradient,
                            jnp.where(controls & ~invalid,error,jnp.nan))
    return ValueAssessment(prediction,coarse,fine)


def assess_integral(parameters,state,spec,energy,*,do_rpa=False,
                    coarse_order=64,fine_order=128,rtol=3e-7,atol=0.,**options):
    """Compare raw no-RPA or RPA stationary angular rules at the same inputs.

    The selected raw kernel's restrictions and invalid statuses remain in
    force. This is not an initial-state average or the owning native Integral.
    """
    _rules(coarse_order,fine_order)
    if type(do_rpa) is not bool:
        raise TypeError('RPA selection must be an explicit static bool')
    if do_rpa:
        from . import nuclear_nieves_stationary_medium as model
    else:
        from . import nuclear_nieves_stationary as model
    a=model.integral(parameters,state,spec,energy,order=coarse_order,**options)
    b=model.integral(parameters,state,spec,energy,order=fine_order,**options)
    return _compare(a,b,rtol,atol)


def checked_integral(*args,**kwargs):
    return assess_integral(*args,**kwargs).prediction


def assess_coordinates(evaluate,coordinates,*,coordinate_names,scales,
                       coarse_order=64,fine_order=128,rtol=3e-7,atol=0.,
                       gradient_rtol=3e-6,gradient_atol=0.):
    """Refine every explicitly named coordinate of a caller-bound profile.

    ``evaluate(theta, order)`` must return the raw component-first Prediction
    with all moving physical boundaries live. Coordinate names and positive
    scales define exactly the returned Jacobian's final axis. The caller owns
    that mapping and its native/profile qualification. No numerical result
    from another state or parameter vector is reused.

    Each derivative difference is multiplied by its coordinate scale. Its
    tolerance is gradient_atol + gradient_rtol times the larger of the scaled
    fine derivative and fine value magnitude. This remains meaningful at zero
    amplitude and for inactive coordinates. Prediction.gradient_status stays
    UNQUALIFIED; coordinate_status covers only these first derivatives.
    """
    _rules(coarse_order,fine_order)
    if not callable(evaluate):
        raise TypeError('An explicit raw profile evaluator is required')
    if (not isinstance(coordinate_names,tuple) or not coordinate_names
        or any(not isinstance(k,str) or not k for k in coordinate_names)
        or len(set(coordinate_names)) != len(coordinate_names)):
        raise ValueError('Unique nonempty coordinate names required as a tuple')
    coordinates=jnp.asarray(coordinates)
    coordinates=coordinates.astype(jnp.result_type(coordinates,1.))
    scales=jnp.asarray(scales)
    if coordinates.shape != (len(coordinate_names),) or scales.shape != coordinates.shape:
        raise ValueError('Coordinate and scale vectors must match named columns')
    coarse=evaluate(coordinates,coarse_order);fine=evaluate(coordinates,fine_order)
    assessment=_compare(coarse,fine,rtol,atol)
    j0=jax.jacrev(lambda theta:evaluate(theta,coarse_order).values)(coordinates)
    j1=jax.jacrev(lambda theta:evaluate(theta,fine_order).values)(coordinates)
    error=jnp.abs(j1-j0)*scales
    sensitivity=jnp.maximum(jnp.abs(j1)*scales,jnp.abs(fine.values)[...,None])
    grtol,gatol=_scalar(gradient_rtol,'gradient_rtol'),_scalar(gradient_atol,'gradient_atol')
    controls=jnp.all(jnp.isfinite(coordinates)) & jnp.all(jnp.isfinite(scales)&(scales>0))
    controls &= jnp.isfinite(grtol)&(grtol>0)&jnp.isfinite(gatol)&(gatol>=0)
    passed=jnp.isfinite(j0)&jnp.isfinite(j1)&jnp.isfinite(error)&(error<=gatol+grtol*sensitivity)
    value_status=assessment.prediction.value_status[...,None]
    undefined=assessment.prediction.gradient_status[...,None]==Status.UNDEFINED_DERIVATIVE
    status=jnp.where(~_success(value_status),value_status,
        jnp.where(undefined,Status.UNDEFINED_DERIVATIVE,jnp.where(passed,Status.OK,Status.NONCONVERGED)))
    status=jnp.where(controls,status,Status.INVALID_INPUT)
    return CoordinateAssessment(assessment,jnp.where(controls,j1,jnp.nan),status,
                                jnp.where(controls,error,jnp.nan))

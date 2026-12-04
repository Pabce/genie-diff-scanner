"""Explicit two-rule value check for the raw LocalFGM vertex average.

The difference is a numerical estimator, not a rigorous bound or a model
uncertainty. This wrapper confers no native profile qualification and never
infers gradient convergence from value convergence.
"""
from dataclasses import dataclass
from typing import NamedTuple
import jax.numpy as jnp
from . import nuclear_qel_radial as radial
from ..core.contracts import Prediction, Status


@dataclass(frozen=True)
class Rule:
    radial: int
    momentum: int
    orientation: int
    angular: int
    phi: int

    def __post_init__(self):
        if any(type(value) is not int or value<2 for value in self.counts):
            raise ValueError('Every quadrature count must be a static integer >=2')

    @property
    def counts(self):
        return (self.radial,self.momentum,self.orientation,self.angular,self.phi)

    def options(self):
        return dict(zip(('radial_order','momentum_order','orientation_order','angular_order','phi_order'),self.counts))


class Comparison(NamedTuple):
    prediction: Prediction
    coarse: radial.RadialAverage
    fine: radial.RadialAverage

    @property
    def total(self):
        return self.prediction.total


def average(parameters,local,radial_parameters,medium,spec,radial_spec,energy,
            *,coarse:Rule,fine:Rule,rtol=3e-7,atol=0.,**options):
    """Compare two explicit rules while retaining both raw diagnostics.

    Every refined axis must have at least the coarse count and one axis must
    strictly increase. The caller must separately establish which axes need
    refinement for the requested profile; this API does not infer that scope.
    Accepted values retain UNQUALIFIED gradient status, including physical zero.
    A stronger undefined-derivative flag from either rule is preserved.
    """
    if not isinstance(coarse,Rule) or not isinstance(fine,Rule):
        raise TypeError('Explicit coarse and fine Rule specifications required')
    if any(b<a for a,b in zip(coarse.counts,fine.counts)) or coarse==fine:
        raise ValueError('Refinement cannot decrease any count and must increase at least one')
    rtol,atol=jnp.asarray(rtol),jnp.asarray(atol)
    if rtol.ndim or atol.ndim:
        raise ValueError('Scalar relative and absolute tolerances required')
    a=radial.average(parameters,local,radial_parameters,medium,spec,radial_spec,energy,**coarse.options(),**options)
    b=radial.average(parameters,local,radial_parameters,medium,spec,radial_spec,energy,**fine.options(),**options)
    ap,bp=a.prediction,b.prediction
    good_a=(ap.value_status==Status.OK)|(ap.value_status==Status.PHYSICAL_ZERO)
    good_b=(bp.value_status==Status.OK)|(bp.value_status==Status.PHYSICAL_ZERO)
    errors=jnp.abs(bp.values-ap.values)
    tolerances=jnp.isfinite(rtol)&(rtol>=0)&jnp.isfinite(atol)&(atol>=0)
    converged=jnp.isfinite(errors)&(errors<=atol+rtol*jnp.abs(bp.values))
    status=jnp.where(~good_b,bp.value_status,jnp.where(~good_a,ap.value_status,
        jnp.where(converged,bp.value_status,Status.NONCONVERGED)))
    status=jnp.where(tolerances,status,Status.INVALID_INPUT)
    success=(status==Status.OK)|(status==Status.PHYSICAL_ZERO)
    undefined=(ap.gradient_status==Status.UNDEFINED_DERIVATIVE)|(bp.gradient_status==Status.UNDEFINED_DERIVATIVE)
    gradient=jnp.where(success,jnp.where(undefined,Status.UNDEFINED_DERIVATIVE,Status.UNQUALIFIED),status)
    prediction=Prediction(jnp.where(tolerances,bp.values,jnp.nan),status,gradient,errors)
    return Comparison(prediction,a,b)

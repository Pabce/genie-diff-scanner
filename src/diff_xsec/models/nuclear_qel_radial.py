"""Live-shell vertex average of the LocalFGM nuclear CCQE state integral.

The radial law is normalized independently of the positive-removal condition
at each radius. All sampled states, including physical zero cross sections,
retain their original probability. This raw fixed-rule layer has no numerical
acceptance; assess value and derivative convergence separately.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from . import nuclear_qel_local as local_qel, nuclear_radial as radial
from . import free_weak as weak
from ..core.contracts import Prediction, Status, Measure
from ..numerics.moving_boundary import gauss_legendre

MEASURE=Measure((), 'GeV^-2', 'per_nucleus', kind='total',
                support_description='Ordinary nuclear NewQEL state average with a live LocalFGM vertex law; high-energy branch separate')


class RadialAverage(NamedTuple):
    prediction: Prediction
    partial_value: object
    unresolved_radial_probability: object
    radial_normalization: object
    active_radial_nodes: object

    @property
    def total(self):
        return self.prediction.total


def average(parameters, local, radial_parameters, medium, spec, radial_spec,
            energy, *, radial_order=2, momentum_order=8, orientation_order=8,
            angular_order=16, phi_order=12, **options):
    """Raw ordinary-branch expectation over radius, momentum and direction.

    The finite vertex interval and every histogram activation/clipping shell
    remain live. Empty or invalid conditional measures contribute to an
    unresolved radial probability and invalidate the total; diagnostic partial
    values do not replace it. This function does not dispatch the native
    high-energy zero-momentum branch or the AverageOverNucleons=false branch.
    """
    mass=options.get('initial_mass')
    if mass is None:mass=weak.NEUTRON_MASS if spec.target.neutron else weak.PROTON_MASS
    radii,weights,normalization=radial.radial_rule(
        local,radial_parameters,spec.target,mass,radial_spec,gauss_legendre(radial_order),
        hbarc=medium.local_hbarc)
    def step(carry,entry):
        radius,weight=entry
        prediction=local_qel.fixed_radius(parameters,local,radial_parameters,medium,spec,
            radial_spec,energy,radius,momentum_order=momentum_order,
            orientation_order=orientation_order,angular_order=angular_order,
            phi_order=phi_order,**options)
        status=prediction.value_status[0]
        accepted=(status==Status.OK)|(status==Status.PHYSICAL_ZERO)
        return (carry[0]+weight*jnp.where(accepted,prediction.values[0],0.),
                carry[1]+weight*jnp.where(accepted,0.,1.),
                carry[2]|(status==Status.INVALID_INPUT),
                carry[3]|(status==Status.UNSUPPORTED),
                carry[4]|(prediction.gradient_status[0]==Status.UNDEFINED_DERIVATIVE)),None
    def active(carry,entry):
        return jax.lax.cond(entry[1]>0,lambda _:step(carry,entry),lambda _:(carry,None),operand=None)
    value,unresolved,invalid,unsupported,undefined=jax.lax.scan(jax.checkpoint(active),
        (jnp.asarray(0.),jnp.asarray(0.),jnp.asarray(False),jnp.asarray(False),jnp.asarray(False)),
        (radii,weights))[0]
    radial_valid=jnp.isfinite(radial_parameters.r0)&(radial_parameters.r0>0)
    radial_valid &= jnp.isfinite(normalization)&(normalization>0)&jnp.all(jnp.isfinite(weights))&jnp.all(weights>=0)
    radial_valid &= jnp.isfinite(value)&jnp.isfinite(energy)&(energy>0)&jnp.isfinite(mass)&(mass>0)
    valid=radial_valid&~invalid&(unresolved==0)
    status=jnp.where(~radial_valid|invalid,Status.INVALID_INPUT,
        jnp.where(unsupported,Status.UNSUPPORTED,jnp.where(unresolved>0,Status.NONCONVERGED,
        jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK))))
    gradient=jnp.where(~valid|unsupported,status,
        jnp.where(undefined,Status.UNDEFINED_DERIVATIVE,Status.UNQUALIFIED))
    prediction=Prediction(jnp.atleast_1d(jnp.where(valid&~unsupported,value,jnp.nan)),
        jnp.atleast_1d(status),jnp.atleast_1d(gradient),jnp.full((1,),jnp.nan))
    return RadialAverage(prediction,value,unresolved,normalization,jnp.count_nonzero(weights>0))

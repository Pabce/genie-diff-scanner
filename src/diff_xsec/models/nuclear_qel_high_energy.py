"""Expected retained-removal law of the native zero-momentum nuclear branch.

NewQELXSec generates a LocalFGM state at radius zero and then resets its spatial
momentum, retaining the sampled removal energy. This module computes the
expectation over that latent draw. One native Integral call is a random draw,
not this expectation. Branch dispatch and numerical acceptance are separate.
"""
from dataclasses import dataclass
from typing import NamedTuple
import jax
import jax.numpy as jnp
from . import nuclear_general as n, nuclear_histogram_quadrature as h
from . import nuclear_qel_stationary as stationary, free_weak as weak
from . import nuclear_local_mb as mb
from . import nuclear_qel_mb_geometry as mb_geometry
from .nuclear_qel_boundaries import Boundary, marker
from ..core.contracts import Measure, Prediction, Status

MEASURE=Measure((), 'GeV^-2', 'per_nucleus', kind='total',
                support_description='LocalFGM retained-removal expectation at radius zero and physical momentum zero; no vertex average')


class RemovalParameters(NamedTuple):
    removal: object


@dataclass(frozen=True)
class RemovalSpec:
    histogram: n.HistogramSpec
    momentum_dependent: bool = False
    force_positive: bool = False

    def __post_init__(self):
        if not isinstance(self.histogram,n.HistogramSpec):
            raise TypeError('An explicit native histogram count cell is required')
        if not isinstance(self.momentum_dependent,bool) or not isinstance(self.force_positive,bool):
            raise TypeError('Removal switches are static booleans')


class RetainedExpectation(NamedTuple):
    prediction: Prediction
    partial_value: object
    unresolved_probability: object
    positive_removal_acceptance: object

    @property
    def total(self):
        return self.prediction.total


def expectation(parameters,local,removal,medium,spec,removal_spec,energy,*,
                momentum_order=16,angular_order=32,maxwell_boltzmann=None,mb_order=16,
                _boundary_details=False,**options):
    """Raw expectation over the latent momentum draw, with live Er correlation.

    The physical state always has exactly zero spatial momentum. The latent
    draw is not an input to its two-body kinematics. No radial parameter,
    directional measure, nucleon-throw count or cutoff selector is consumed.
    Constant Er (or a binding mode independent of it) reduces to one stationary
    integral after validating the generated-state measure. Errors are unknown;
    raw gradients remain unqualified even where the value vanishes.
    """
    if not isinstance(removal,RemovalParameters) or not isinstance(removal_spec,RemovalSpec):
        raise TypeError('Explicit retained-removal parameters and static spec required')
    mi=options.get('initial_mass',weak.NEUTRON_MASS if spec.target.neutron else weak.PROTON_MASS)
    radius=jnp.asarray(0.)
    replacement = maxwell_boltzmann is not None and not removal_spec.force_positive
    correlated=(removal_spec.momentum_dependent or replacement) and spec.binding_mode=='UseNuclearModel'
    final_target=n.Target(spec.target.a,spec.target.z,not spec.target.neutron)
    initial_kf=n.local_fermi_momentum(radius,spec.target,hbarc=medium.local_hbarc)
    final_kf=n.local_fermi_momentum(radius,final_target,hbarc=medium.local_hbarc)
    pauli_kf=n.local_fermi_momentum(radius,final_target,hbarc=medium.pauli_hbarc)
    removal_edges = None
    if replacement:
        if correlated:
            geometry = {key: value for key, value in options.items()
                        if key in ('final_mass', 'lepton_mass', 'q2_min')}
            removal_edges = mb_geometry.stationary_removal_breakpoints(spec, energy, pauli_kf,
                                                                        initial_mass=mi, **geometry)
        rule, activation_boundary, _ = mb.momentum_rule(local, removal, spec.target,
            mi, radius, removal_spec, nucleus_mass=medium.nucleus_mass,
            bound_replacement=False, order=momentum_order, hbarc=medium.local_hbarc,
            replacement_parameters=maxwell_boltzmann, removal_edges=removal_edges)
    else:
        rule=h.local_rule(local,removal,spec.target,mi,radius,removal_spec,
                          order=momentum_order,hbarc=medium.local_hbarc)
        activation_boundary = jnp.asarray(False)
    def evaluate(offset):
        state=stationary.State(offset,medium.nucleus_mass,medium.remnant_mass,
            medium.isobar_mass,initial_kf,final_kf,pauli_kf)
        return stationary.integral(parameters,state,spec,energy,order=angular_order,**options)
    if correlated or replacement:
        def angular_parts(offset, weight):
            child=evaluate(offset)
            accepted=(child.value_status[0]==Status.OK)|(child.value_status[0]==Status.PHYSICAL_ZERO)
            return (weight*jnp.where(accepted,child.values[0],0.),
                    weight*jnp.where(accepted,0.,1.),
                    (weight>0)&(child.value_status[0]==Status.INVALID_INPUT),
                    (weight>0)&(child.value_status[0]==Status.UNSUPPORTED),
                    (weight>0)&(child.gradient_status[0]==Status.UNDEFINED_DERIVATIVE))

        def at_node(entry):
            momentum, offset, weight = entry
            if not replacement:
                return angular_parts(offset, weight)

            def replace():
                limit = mb.upper_limit(medium.nucleus_mass, mi, momentum)
                draw = mb.rule(maxwell_boltzmann, limit, order=mb_order, support_edges=removal_edges)
                valid = draw.value_status == Status.OK
                if not correlated:
                    a, b, c, d, e = angular_parts(offset, weight)
                    return a, b, c | ~valid, d, e

                def add(carry, sample):
                    er, er_weight = sample

                    def response():
                        a, b, c, d, e = angular_parts(er, weight * er_weight)
                        return carry[0] + a, carry[1] + b, carry[2] | c, carry[3] | d, carry[4] | e

                    return jax.lax.cond(valid & (er_weight > 0), response, lambda: carry), None

                initial = (jnp.asarray(0.), jnp.asarray(0.), ~valid, jnp.asarray(False), jnp.asarray(False))
                return jax.lax.scan(jax.checkpoint(add), initial, (draw.removal, draw.weights))[0]

            empty = lambda: (jnp.asarray(0.), jnp.asarray(0.), jnp.asarray(False),
                             jnp.asarray(False), jnp.asarray(False))
            return jax.lax.cond(weight > 0, lambda: jax.lax.cond(offset < 0, replace,
                lambda: angular_parts(offset, weight)), empty)

        values,unresolved,invalid,unsupported,undefined=jax.lax.map(
            at_node,(rule.momentum,rule.removal,rule.weights))
        value=jnp.sum(values);unresolved=jnp.sum(unresolved)
        invalid=jnp.any(invalid);unsupported=jnp.any(unsupported);undefined=jnp.any(undefined)
    else:
        child=evaluate(removal.removal)
        accepted=(child.value_status[0]==Status.OK)|(child.value_status[0]==Status.PHYSICAL_ZERO)
        value=jnp.where(accepted,child.values[0],0.)
        unresolved=jnp.where(accepted,0.,1.)
        invalid=child.value_status[0]==Status.INVALID_INPUT
        unsupported=child.value_status[0]==Status.UNSUPPORTED
        undefined=child.gradient_status[0]==Status.UNDEFINED_DERIVATIVE
    valid=rule.valid&jnp.isfinite(value)&jnp.isfinite(medium.pauli_hbarc)&(medium.pauli_hbarc>0)
    status=jnp.where(~valid|invalid,Status.INVALID_INPUT,jnp.where(unsupported,Status.UNSUPPORTED,
        jnp.where(unresolved>0,Status.NONCONVERGED,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK))))
    complete=(status==Status.OK)|(status==Status.PHYSICAL_ZERO)
    flags = marker(undefined, Boundary.ANGULAR) | marker(activation_boundary, Boundary.MB_ACTIVATION)
    gradient=jnp.where(complete,jnp.where(flags != 0,
        Status.UNDEFINED_DERIVATIVE,Status.UNQUALIFIED),status)
    prediction=Prediction(jnp.atleast_1d(jnp.where(complete,value,jnp.nan)),
                          jnp.atleast_1d(status),jnp.atleast_1d(gradient),jnp.full((1,),jnp.nan))
    result = RetainedExpectation(prediction,value,jnp.where(rule.valid,unresolved,jnp.nan),rule.acceptance)
    return (result, flags) if _boundary_details else result

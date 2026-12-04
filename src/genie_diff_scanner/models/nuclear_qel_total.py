"""Deterministic expectations for the native NewQELXSec LocalFGM branches."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from . import free_weak as weak
from . import nuclear_local_mb as mb
from . import nuclear_qel_com as com
from . import nuclear_qel_high_energy as high
from . import nuclear_qel_invariants as angular
from . import nuclear_qel_local as local_qel
from . import nuclear_qel_radial as fold
from . import nuclear_qel_radial_boundary as boundary
from . import nuclear_radial as radial
from . import nuclear_vertex_policy as vertex
from .nuclear_qel_boundaries import Boundary, marker
from .nuclear_qel_radial_checked import Rule
from ..core.contracts import Measure, Prediction, Status

MEASURE = Measure((), 'GeV^-2', 'per_nucleus', kind='total',
    support_description='Expectation of NewQELXSec initial-state sampling, or angular total at a supplied held state')
DEFAULT_MB = mb.Parameters(.120, .100)


@dataclass(frozen=True)
class Spec:
    interaction: com.Spec
    radial: radial.RadialSpec
    average_over_nucleons: bool = True
    use_maxwell_boltzmann: bool = False
    momentum_partition: str = 'native-bins'

    def __post_init__(self):
        if not isinstance(self.interaction, com.Spec) or not isinstance(self.radial, radial.RadialSpec):
            raise TypeError('Explicit LS CC interaction and LocalFGM radial specification required')
        if type(self.average_over_nucleons) is not bool or type(self.use_maxwell_boltzmann) is not bool:
            raise TypeError('Native averaging and removal selectors must be booleans')
        if self.momentum_partition not in ('native-bins', 'support', 'kinematic', 'join'):
            raise ValueError('Unknown momentum partition for the owning total')


def _failure(status):
    return Prediction(jnp.full((1,), jnp.nan), jnp.full((1,), status),
                      jnp.full((1,), status), jnp.full((1,), jnp.nan))


def _accepted(status):
    return (status == Status.OK) | (status == Status.PHYSICAL_ZERO)


def _ordinary(parameters, local, radial_parameters, medium, spec, energy, rule, mb_order,
              options, boundary_details):
    radius_options = dict(momentum_order=rule.momentum, orientation_order=rule.orientation,
                          angular_order=rule.angular, phi_order=rule.phi,
                          momentum_partition=spec.momentum_partition, angular_method='shifted-transfer',
                          mb_order=mb_order)
    envelope = (vertex.realistic_envelope(radial_parameters.r0, spec.interaction.target)
                if spec.radial.method == 'density' else None)
    clipped = envelope.clipped if envelope is not None else jnp.asarray(False)
    # Unclipped R0 transport comes from the continuous boundary term. All
    # other coordinates still differentiate the live quadrature. A clipped
    # native law also moves the rejection height and its clipping shells.
    r0 = radial_parameters.r0
    interior_r0 = jnp.where(clipped, r0, jax.lax.stop_gradient(r0))
    result = fold.average(parameters, local, radial_parameters._replace(r0=interior_r0),
        medium, spec.interaction, spec.radial, energy, radial_order=rule.radial,
        native_vertex=envelope, _boundary_details=boundary_details, **radius_options, **options)
    average, flags = result if boundary_details else (result, None)
    primal = average.prediction

    @jax.custom_jvp
    def with_boundary(primal, p, l, rp, m, e, opts, clipped):
        return primal

    @with_boundary.defjvp
    def transport(primals, tangents):
        primal, p, l, rp, m, e, opts, clipped = primals
        tangent, _, _, radial_tangent, *_ = tangents

        def ordinary_boundary():
            cutoff_radius = radial.radius_limit(rp, spec.interaction.target, spec.radial)
            endpoint = local_qel.fixed_radius(p, l, rp, m, spec.interaction, spec.radial,
                                              e, cutoff_radius, **radius_options, **opts)
            derivative = boundary.normalized_boundary(l, rp, spec.interaction.target, spec.radial,
                                                      primal, endpoint, local_hbarc=m.local_hbarc)
            # The checked operator reports endpoint topology per requested
            # R0 column while preserving regular derivative columns.
            return jnp.where(derivative.status == Status.OK, derivative.derivative, 0.)

        r0_column = jax.lax.cond(clipped, lambda: jnp.zeros_like(rp.r0), ordinary_boundary)
        return primal, tangent._replace(values=tangent.values + radial_tangent.r0 * r0_column)

    prediction = with_boundary(primal, parameters, local, radial_parameters, medium, energy, options, clipped)
    return (prediction, flags) if boundary_details else prediction


def predict_rule(parameters, local, radial_parameters, medium, spec, energy,
                 influence_cutoff, *, rule: Rule, held_state=None, maxwell_boltzmann=None,
                 mb_order=16, _mark_switch=True, _boundary_details=False, **options):
    """Raw owning expectation using a declared finite rule and native selectors.

    Equality takes the ordinary branch. Above the cutoff a draw at r=0 retains
    removal while the struck nucleon's spatial momentum is reset to zero.
    With averaging disabled the caller supplies the held state explicitly.
    """
    if not isinstance(spec, Spec) or not isinstance(rule, Rule):
        raise TypeError('Explicit NewQELXSec expectation spec and Rule required')

    mb_parameters = DEFAULT_MB if maxwell_boltzmann is None else maxwell_boltzmann
    if not isinstance(mb_parameters, mb.Parameters):
        raise TypeError('Native replacement controls require nuclear_local_mb.Parameters')
    # LocalFGM checks a resolved sigma even when replacement is inactive.
    mb_config_valid = jnp.asarray(True)
    if maxwell_boltzmann is not None:
        mb_config_valid = (jnp.isfinite(mb_parameters.center) & jnp.isfinite(mb_parameters.sigma) &
                           ((local.src_fraction <= 0) | (mb_parameters.sigma > 0)))

    def invalid():
        prediction = _failure(Status.INVALID_INPUT)
        return (prediction, jnp.int32(0)) if _boundary_details else prediction

    if not spec.average_over_nucleons:
        if not isinstance(held_state, com.State):
            raise TypeError('The native held-state branch requires an explicit nuclear state')

        def held():
            prediction = angular.integral(parameters, held_state, spec.interaction, energy,
                                          order=rule.angular, **options)
            flags = marker(prediction.gradient_status[0] == Status.UNDEFINED_DERIVATIVE, Boundary.ANGULAR)
            return (prediction, flags) if _boundary_details else prediction

        return jax.lax.cond(mb_config_valid, held, invalid) if maxwell_boltzmann is not None else held()
    if held_state is not None:
        raise ValueError('A held state is used only when native averaging is disabled')
    mb_enabled = spec.use_maxwell_boltzmann and not spec.radial.force_positive
    constant_removal = mb_enabled and not spec.radial.momentum_dependent
    if mb_enabled and spec.radial.momentum_dependent:
        options = options | {'maxwell_boltzmann': mb_parameters}

    removal_spec = high.RemovalSpec(spec.radial.histogram, spec.radial.momentum_dependent,
                                   spec.radial.force_positive)

    def evaluate(opts, rp=radial_parameters):
        def retained():
            removal = high.RemovalParameters(rp.removal)
            result = high.expectation(parameters, local, removal, medium, spec.interaction,
                removal_spec, energy, momentum_order=rule.momentum, angular_order=rule.angular,
                mb_order=mb_order, _boundary_details=_boundary_details, **opts)
            if _boundary_details:
                average, flags = result
                return average.prediction, flags
            return result.prediction

        def ordinary():
            return _ordinary(parameters, local, rp, medium, spec, energy, rule, mb_order,
                             opts, _boundary_details)

        return jax.lax.cond(energy > influence_cutoff, retained, ordinary)

    def valid():
        tie = jnp.asarray(False)
        if constant_removal:
            replace = radial_parameters.removal < 0.
            zero = radial_parameters.removal == 0.
            replacement_options = options | {'maxwell_boltzmann': mb_parameters}
            result = jax.lax.cond(replace, lambda: evaluate(replacement_options),
                                 lambda: evaluate(options))
            if spec.interaction.binding_mode == 'UseNuclearModel':
                tie = zero
            else:
                # At zero, the alternate binding ignores removal but still
                # needs a valid generating law on the negative side. Its
                # conditional replacement depends on the sign alone.
                def invalid_replacement():
                    probe = radial_parameters._replace(removal=-1.)
                    active = evaluate(replacement_options, probe)
                    active_prediction = active[0] if _boundary_details else active
                    return ~_accepted(active_prediction.value_status[0])

                tie = jax.lax.cond(zero, invalid_replacement, lambda: jnp.asarray(False))
        else:
            result = evaluate(options)
        prediction, flags = result if _boundary_details else (result, None)
        if constant_removal:
            tie &= _accepted(prediction.value_status[0])
            prediction = prediction._replace(gradient_status=jnp.where(
                tie, Status.UNDEFINED_DERIVATIVE, prediction.gradient_status))
            if _boundary_details:
                flags |= marker(tie, Boundary.MB_CONSTANT_ACTIVATION)
        if _mark_switch:
            equality = (energy == influence_cutoff) & _accepted(prediction.value_status)
            prediction = prediction._replace(gradient_status=jnp.where(
                equality, Status.UNDEFINED_DERIVATIVE, prediction.gradient_status))
        return (prediction, flags) if _boundary_details else prediction

    return jax.lax.cond(jnp.isfinite(influence_cutoff) & jnp.isfinite(energy) & (energy > 0) & mb_config_valid,
                        valid, invalid)


def predict(parameters, local, radial_parameters, medium, spec, energy, influence_cutoff,
            *, coarse: Rule, fine: Rule, held_state=None, rtol=3e-7, atol=0.,
            maxwell_boltzmann=None, mb_orders=(16, 32), _mark_switch=True,
            _boundary_details=False, **options):
    """Compare independently specified rules and retain value/status diagnostics."""
    if not isinstance(coarse, Rule) or not isinstance(fine, Rule):
        raise TypeError('Two explicit Rule specifications required')
    if len(mb_orders) != 2 or any(type(n) is not int or n < 2 for n in mb_orders):
        raise ValueError('Explicit coarse and fine replacement counts must be integers >=2')
    mb_enabled = spec.average_over_nucleons and spec.use_maxwell_boltzmann and not spec.radial.force_positive
    mb_refined = mb_enabled and mb_orders[1] > mb_orders[0]
    if (any(b < a for a, b in zip(coarse.counts, fine.counts)) or
            (mb_enabled and mb_orders[1] < mb_orders[0]) or (coarse == fine and not mb_refined)):
        raise ValueError('Refinement cannot decrease any count and must increase at least one')
    data = (parameters, local, radial_parameters, medium, spec, energy, influence_cutoff)
    def evaluate(rule, mb_order):
        return predict_rule(*data, rule=rule, held_state=held_state, _mark_switch=_mark_switch,
            maxwell_boltzmann=maxwell_boltzmann, mb_order=mb_order,
            _boundary_details=_boundary_details, **options)

    lower, upper = evaluate(coarse, mb_orders[0]), evaluate(fine, mb_orders[1])
    if _boundary_details:
        lower, lower_flags = lower
        upper, upper_flags = upper
    if spec.average_over_nucleons:
        distinct = jnp.where(energy > influence_cutoff,
            (fine.momentum > coarse.momentum) | (fine.angular > coarse.angular),
            fine.counts[:4] != coarse.counts[:4])
    else:
        distinct = fine.angular > coarse.angular
    errors = jnp.abs(upper.values - lower.values)
    tolerance = jnp.isfinite(rtol) & (rtol >= 0) & jnp.isfinite(atol) & (atol >= 0)
    mb_distinct = mb_refined & (spec.radial.momentum_dependent | (radial_parameters.removal < 0.))
    convergence = (distinct | mb_distinct) & jnp.isfinite(errors) & (errors <= atol + rtol * jnp.abs(upper.values))
    status = jnp.where(~_accepted(upper.value_status), upper.value_status,
        jnp.where(~_accepted(lower.value_status), lower.value_status,
        jnp.where(convergence, upper.value_status, Status.NONCONVERGED)))
    status = jnp.where(tolerance, status, Status.INVALID_INPUT)
    undefined = ((lower.gradient_status == Status.UNDEFINED_DERIVATIVE) |
                 (upper.gradient_status == Status.UNDEFINED_DERIVATIVE))
    gradient = jnp.where(_accepted(status),
        jnp.where(undefined, Status.UNDEFINED_DERIVATIVE, Status.UNQUALIFIED), status)
    prediction = Prediction(jnp.where(tolerance, upper.values, jnp.nan), status, gradient, errors)
    return (prediction, lower_flags | upper_flags) if _boundary_details else prediction


def boundary_affects(flags, name, spec, ordinary, *, constant_replacement=False):
    """Whether a flagged support boundary depends on the selected coordinate."""
    angles = (flags & int(Boundary.MOMENTUM | Boundary.ANGULAR)) != 0
    if name == 'energy':
        return angles
    if not spec.average_over_nucleons:
        return jnp.zeros_like(flags, dtype=bool)
    nuclear_binding = spec.interaction.binding_mode == 'UseNuclearModel'
    replacement = ((flags & int(Boundary.MB_ACTIVATION)) != 0) & nuclear_binding
    if name == 'r0':
        return ((flags & int(Boundary.VERTEX)) != 0) | (ordinary & (angles | replacement))
    if name == 'pmax':
        retained_depends = nuclear_binding & (spec.radial.momentum_dependent | constant_replacement)
        return (angles & (ordinary | retained_depends)) | replacement
    if name == 'removal':
        clipped = spec.radial.momentum_dependent and spec.radial.force_positive
        switch = (flags & int(Boundary.MB_CONSTANT_ACTIVATION)) != 0
        return (angles & ((nuclear_binding & ~jnp.asarray(constant_replacement)) | (ordinary & clipped))) | replacement | switch
    return jnp.zeros_like(flags, dtype=bool)

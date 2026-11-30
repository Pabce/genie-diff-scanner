"""Checked stationary Nieves owner over the retained LocalFGM replacement law."""
from dataclasses import dataclass, fields, replace

import jax
import jax.numpy as jnp

from ..models import nuclear_general as general
from ..models import nuclear_binding_domain as domain
from ..models import nuclear_local_mb as mb
from ..models import nuclear_nieves_total as total
from ..models import nuclear_qel_high_energy as retained
from ..models import nuclear_qel_mb_geometry as geometry
from .contracts import Status
from .nieves_scaled_operators import ScaledNievesPrediction
from .prediction_adapter import valid_status


@dataclass(frozen=True)
class RetainedMbPrediction(ScaledNievesPrediction):
    score_kernels: tuple = ()
    score_coordinates: tuple = ()

    def _checked_score(self, parameters, points):
        p, x = self._validate(parameters, points)
        (coarse, coarse_columns), (fine, columns) = [kernel(p, x) for kernel in self.score_kernels]
        prediction = self._qualify_predictions(fine, coarse, p, x)
        if not bool(jnp.all(valid_status(prediction.gradient_status))):
            raise ValueError('Derivative unavailable for the retained MB source')
        selected = tuple(self.score_coordinates.index(name) for name in self.free_parameters)
        indices = jnp.asarray(selected, dtype=jnp.int32)
        scale = jnp.asarray([jnp.maximum(jnp.abs(p[name]), .01) for name in self.free_parameters])
        rate = prediction.total
        columns = self._paired(columns[:, indices], coarse_columns[:, indices],
                               scale, jnp.abs(rate)[:, None])
        return rate, columns

    def jacobian(self, parameters, points):
        return self._checked_score(parameters, points)[1]

    def jvp(self, parameters, points, direction):
        direction = jnp.asarray(direction, dtype=jnp.float64)
        if direction.shape != (len(self.free_parameters),) or not bool(jnp.all(jnp.isfinite(direction))):
            raise ValueError('JVP direction must match selected coordinates')
        rate, columns = self._checked_score(parameters, points)
        return rate, self._checked_derivative(columns @ direction, None)

    def vjp(self, parameters, points, cotangent):
        rate, columns = self._checked_score(parameters, points)
        cotangent = jnp.asarray(cotangent, dtype=jnp.float64)
        if cotangent.shape != rate.shape or not bool(jnp.all(jnp.isfinite(cotangent))):
            raise ValueError('VJP cotangent must match prediction points')
        return rate, self._checked_derivative(cotangent @ columns, None)


def compile_retained_mb(adapter, *, declaration, resolved, apply_ff, template,
                        spec, config, controls, physics, hbarc, angular_rules):
    """Explicit above-cutoff local C12 owner with checked MB shape columns."""
    child = resolved.child
    if (child.selection.algorithm.name != 'genie::LocalFGM' or
            not child.flags['momentum_dependent'] or child.flags['force_positive'] or not child.flags['use_mb'] or
            child.target.a != 12 or child.target.z != 6 or spec.probe_pdg != 14 or
            spec.binding_mode != 'UseNuclearModel' or not spec.do_pauli or
            config.do_rpa or config.do_coulomb or config.use_averaged_tensor or
            not (config.average_over_nucleons and config.lindhard_local and config.pauli_local)):
        raise ValueError('Expected the declared C12 MB replacement branch')

    if not isinstance(declaration, dict) or set(declaration) != {'coarse', 'fine'}:
        raise ValueError('Declare complete paired MB momentum and replacement rules')
    rules = []
    for name in ('coarse', 'fine'):
        settings = declaration[name]
        if not isinstance(settings, dict) or set(settings) != {'momentum', 'replacement'}:
            raise ValueError('Declare MB momentum and replacement orders')
        orders = settings['momentum'], settings['replacement']
        if any(type(o) is not int or o < 2 for o in orders):
            raise ValueError('Positive integer MB orders required')
        rules.append(orders)
    if any(a >= b for a, b in zip(*rules, strict=True)):
        raise ValueError('Refine both independent MB axes')

    roles = []
    for field in ('src_removal_center', 'src_removal_sigma'):
        choices = [f.coordinate for f in resolved.parameter_fields if f.field == field]
        if len(choices) != 1 or sum(f.coordinate == choices[0] for f in resolved.parameter_fields) != 1:
            raise ValueError('Retained source needs independent MB center and width')
        roles.append(choices[0])
    if set(roles) & (set(controls.values()) | {'QEL-CC-XSecScale'}):
        raise ValueError('MB source coordinates must be independent of medium controls')
    cutoff, shift = controls['influence_cutoff'], controls['qvalue_shift']
    if cutoff is None or shift is None:
        raise ValueError('Declare the influence cutoff and live Q-value shift')
    if any(rule.uses_transfer_ring or not rule.cosine_scan for rule in angular_rules):
        raise ValueError('Retained MB angular rules require explicit COM cosine bracketing')
    angular_physics = {**physics, 'hbarc': hbarc}
    mi = physics['initial_mass']
    removal_limits = {k: physics[k] for k in ('initial_mass', 'final_mass', 'lepton_mass', 'q2_min')}
    radius = jnp.asarray(0.)
    kf = general.local_fermi_momentum(radius, child.target, hbarc=hbarc)
    template = template._replace(pauli_kf=kf, momentum=jnp.zeros(3))
    settings = retained.RemovalSpec(child.spec, momentum_dependent=True)

    def available(p, points, selected):
        return (set(selected) <= set(roles)) & (points[:,0] > p[cutoff])

    def fold(p, row, angular_rule, momentum_order, mb_order):
        current = resolved.rebind(p)
        energy = row[0]
        source = current.parameters
        parameters = apply_ff(p)
        limits = geometry.stationary_removal_breakpoints(spec, energy, kf, **removal_limits)
        replacement = mb.Parameters(source.src_removal_center, source.src_removal_sigma)
        law = general.local_histogram(source.momentum, kf, current.spec)
        upper_momentum = jnp.max(jnp.where(law.masses > 0., law.edges[1:], 0.))
        positive_proposal = mb.upper_limit(template.nucleus_mass, mi, upper_momentum) > 0.
        source_domain = domain.local_mb_proposal_domain(current, template.nucleus_mass, mi,
                                                      radius=radius, hbarc=hbarc)
        admissible = source_domain.valid & ~source_domain.has_nonreal_support
        distribution, activation, _ = mb.momentum_rule(source.momentum,
            retained.RemovalParameters(source.removal), current.target, mi, radius, settings,
            nucleus_mass=template.nucleus_mass, bound_replacement=False, order=momentum_order,
            hbarc=hbarc, replacement_parameters=replacement, removal_edges=limits)
        zero = total._status(jnp.asarray(0.), True)
        zero_score = jnp.zeros(2)

        def response(w):
            return total.angular_integral(parameters, template._replace(removal=w),
                spec, energy, radius=radius, potential=0., relative_q_shift=p[shift],
                config=config, rule=angular_rule, **angular_physics)

        def evaluate_node(item):
            latent, binding, weight = item

            def replaced():
                proposal = mb.rule(replacement, mb.upper_limit(template.nucleus_mass, mi, latent),
                                   order=mb_order, support_edges=limits)
                values = jax.lax.map(lambda r: jax.lax.cond(r[1] > 0.,
                    lambda: response(r[0]), lambda: zero), (proposal.removal, proposal.weights))
                result = total._collapse(proposal.weights, values)
                invalid = proposal.value_status == Status.INVALID_INPUT
                result = jax.lax.cond(invalid, lambda: total._status(jnp.asarray(jnp.nan), False), lambda: result)
                # The proposal endpoint is fixed at this latent momentum.
                # The clipped density meets continuously at saturation.
                # Therefore the derivative uses normalized score covariance,
                # with no correction for numerical panel motion.
                center, sigma = replacement
                u = (proposal.removal-center+sigma)/sigma
                safe_u = jnp.where(u != 0., u, 1.)
                log_acceptance = jnp.log(4./(jnp.sqrt(jnp.pi)*sigma)) + 2.*jnp.log(jnp.abs(safe_u)) - safe_u**2
                slope = 2.*(1./safe_u-safe_u)/sigma
                scores = jnp.stack((-slope, -1./sigma+slope*(1.-safe_u)), axis=1)
                scores = jnp.where(((u != 0.) & (log_acceptance < 0.) & (proposal.weights > 0.))[:,None],
                                   scores, 0.)
                columns = (proposal.weights*(values.values[:,0]-result.total)) @ scores
                return result, columns

            return jax.lax.cond(weight > 0.,
                lambda: jax.lax.cond(binding < 0., replaced, lambda: (response(binding), zero_score)),
                lambda: (zero, zero_score))

        def evaluate():
            values, scores = jax.lax.map(evaluate_node, (distribution.momentum, distribution.removal, distribution.weights))
            result = total._collapse(distribution.weights, values)
            status = result.gradient_status
            regular = valid_status(result.value_status) & ~activation & ~source_domain.touches_proposal_edge
            result = result._replace(gradient_status=jnp.where(regular & (status == Status.UNQUALIFIED),
                                                               result.value_status, status))
            return result, distribution.weights @ scores

        invalid = (~source_domain.valid | source_domain.has_nonreal_support | ~distribution.valid
                   | ~jnp.isfinite(p[cutoff]) | ~jnp.isfinite(energy) | (energy <= 0.))
        return jax.lax.cond(~invalid & admissible & positive_proposal & (energy > p[cutoff]),
            evaluate, lambda: (total._status(jnp.asarray(jnp.nan), ~invalid, Status.UNSUPPORTED), zero_score))

    def batch(angular_rule, source_rule):
        @jax.jit
        def evaluate(p, x):
            result, columns = jax.lax.map(lambda row: fold(p, row, angular_rule, *source_rule), x)
            return jax.tree_util.tree_map(lambda a: a.T, result), columns
        return evaluate

    coarse, fine = (batch(angular, source) for angular, source in zip(angular_rules, rules, strict=True))
    adapter = replace(adapter, kernel=lambda p,x: fine(p,x)[0].total,
        coarse_kernel=lambda p,x: coarse(p,x)[0].total, prediction_kernel=lambda p,x: fine(p,x)[0],
        coarse_prediction_kernel=lambda p,x: coarse(p,x)[0], availability_kernel=available)
    return RetainedMbPrediction(**{field.name: getattr(adapter, field.name) for field in fields(adapter)},
        score_kernels=(coarse, fine), score_coordinates=tuple(roles))

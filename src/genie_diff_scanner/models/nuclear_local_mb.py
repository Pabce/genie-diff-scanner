"""Conditional law of the native LocalFGM Maxwell–Boltzmann replacement draw.

This is the accepted law of a uniform proposal with the source's acceptance
comparison. Its saturated regions are part of that native sampling policy.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from ..core.contracts import Status
from ..numerics.moving_boundary import gauss_legendre
from . import nuclear_general as nuclear
from . import nuclear_histogram_quadrature as histogram
from . import nuclear_radial as radial


class Parameters(NamedTuple):
    center: object
    sigma: object


class ReplacementRule(NamedTuple):
    removal: object
    weights: object
    proposal_acceptance: object
    value_status: object
    gradient_status: object
    acceptance_gradient_status: object


def upper_limit(nucleus_mass, hit_mass, momentum):
    """Return the native off-shell timelike upper limit for the replacement."""
    argument = nucleus_mass * nucleus_mass - 2 * nucleus_mass * momentum
    valid = ((nucleus_mass > 0) & (hit_mass > 0) & (momentum >= 0) &
             (argument >= 0) & jnp.isfinite(argument))
    root = jnp.sqrt(jnp.where(valid, argument, 1.))
    return jnp.where(valid, root - (nucleus_mass - hit_mass), jnp.nan)


def _saturation_roots(log_normalization):
    """Squared argument at each intersection of the acceptance with one."""
    saturated = log_normalization > 1.
    limit = jnp.where(saturated, log_normalization, 2.)

    def equation(log_z):
        return jnp.exp(log_z) - log_z - limit

    def one_root(left, right, rising):
        def solve(f, initial):
            def step(_, bounds):
                lo, hi = bounds
                middle = (lo + hi) / 2
                move_left = (f(middle) < 0.) if rising else (f(middle) > 0.)
                return jnp.where(move_left, middle, lo), jnp.where(move_left, hi, middle)
            lo, hi = jax.lax.fori_loop(0, 64, step, (left, right))
            return (lo + hi) / 2

        return jax.lax.custom_root(equation, (left + right) / 2, solve,
                                   lambda f, y: y / f(jnp.ones_like(y)))

    low = one_root(-limit - 1., jnp.zeros_like(limit), False)
    high = one_root(jnp.zeros_like(limit), jnp.log(2 * (limit + 1.)), True)
    return saturated, jnp.exp(jnp.array([low, high]) / 2)


def rule(parameters, upper, *, order=16, support_edges=None):
    """Quadrature of a normalized replacement conditional on a fixed p.

    ROOT's uniform proposal spans the two supplied endpoints, including a
    finite reversed interval when upper is negative. The consuming binding
    mode decides whether that signed law produces valid nuclear states.
    """
    rule = gauss_legendre(order)
    upper = jnp.asarray(upper)
    center, sigma = parameters
    valid = (jnp.isfinite(upper) & jnp.isfinite(center) &
             jnp.isfinite(sigma) & (sigma > 0.))
    sigma = jnp.where(valid, sigma, 1.)
    upper = jnp.where(valid, upper, 1.)
    center = jnp.where(valid, center, 0.)
    shift = center - sigma
    log_normalization = jnp.log(4.) - jnp.log(jnp.pi) / 2 - jnp.log(sigma)
    saturated, roots = _saturation_roots(log_normalization)
    lo, hi = roots
    boundaries = shift + sigma * jnp.array([-hi, -lo, lo, hi])
    left, right = jnp.minimum(0., upper), jnp.maximum(0., upper)
    boundaries = jnp.where(saturated, boundaries, left)
    edges = jnp.concatenate((jnp.atleast_1d(left), jnp.clip(boundaries, left, right),
                             jnp.atleast_1d(right)))
    nodes, weights = rule.nodes, rule.weights
    if support_edges is not None:
        edges = jnp.sort(jnp.concatenate((edges, jnp.clip(support_edges, left, right))))
        nodes = jnp.sin(jnp.pi * rule.nodes / 2)**2
        weights = rule.weights * jnp.pi / 2 * jnp.sin(jnp.pi * rule.nodes)
    width = jnp.diff(edges)
    removal = edges[:-1, None] + width[:, None] * nodes

    def acceptance_terms(x):
        argument = (x - shift) / sigma
        squared = argument * argument
        log_density = log_normalization + jnp.log(jnp.where(squared > 0, squared, 1.)) - squared
        return squared, log_density

    def acceptance(x):
        squared, log_density = acceptance_terms(x)
        return jnp.where(squared > 0, jnp.exp(jnp.minimum(log_density, 0.)), 0.)

    weight = width[:, None] * weights * acceptance(removal)
    normalization = jnp.sum(weight)
    atom = upper == 0
    # The signed interval has first moment upper/2 at zero width. This
    # single atom gives the exact first-order weak limit for a smooth response.
    midpoint = upper / 2
    removal = jnp.where(atom, midpoint, removal)
    acceptance_probability = jnp.where(atom, acceptance(midpoint),
                                        normalization / jnp.where(atom, 1., right - left))
    well_defined = valid & (acceptance_probability > 0) & jnp.isfinite(acceptance_probability)
    atom_weights = jnp.zeros(weight.size).at[0].set(1.)
    weights = jnp.where(atom, atom_weights, weight.reshape(-1) /
                        jnp.where(normalization > 0, normalization, 1.))
    status = jnp.where(well_defined, Status.OK, Status.INVALID_INPUT)
    gradient = jnp.where(well_defined, Status.UNQUALIFIED, status)
    _, midpoint_log = acceptance_terms(midpoint)
    acceptance_gradient = jnp.where(well_defined & atom & (midpoint_log == 0),
                                    Status.UNDEFINED_DERIVATIVE, gradient)
    return ReplacementRule(jnp.where(well_defined, removal.reshape(-1), jnp.nan),
        jnp.where(well_defined, weights, jnp.nan),
        jnp.where(well_defined, acceptance_probability, jnp.nan), status, gradient, acceptance_gradient)


def momentum_rule(local, radial_parameters, target, mass, radius, spec, *,
                  nucleus_mass, bound_replacement, order=16, hbarc=.1973269804,
                  support_edges=None, replacement_parameters=None, removal_edges=None):
    """Native histogram split at the live negative-removal activation."""
    if spec.force_positive:
        raise ValueError('ForcePositive takes precedence over replacement')
    kf = nuclear.local_fermi_momentum(radius, target, hbarc=hbarc)
    measure = nuclear.local_histogram(local, kf, spec.histogram)
    lo, hi = measure.edges[:-1], measure.edges[1:]
    cap = (nuclear.positive_removal_cap(kf, mass, radial_parameters.removal)
           if spec.momentum_dependent else jnp.where(radial_parameters.removal >= 0., local.pmax, 0.))
    split = jnp.minimum(cap, local.pmax)
    edges = jnp.array([0., split, local.pmax])
    if support_edges is not None:
        edges = jnp.concatenate((edges, jnp.clip(support_edges, 0., local.pmax)))
    if replacement_parameters is not None:
        center, sigma = replacement_parameters
        center = jnp.where(jnp.isfinite(center), center, 0.)
        sigma = jnp.where(jnp.isfinite(sigma) & (sigma > 0.), sigma, 1.)
        saturated, (lower_root, upper_root) = _saturation_roots(
            jnp.log(4.) - jnp.log(jnp.pi)/2 - jnp.log(sigma))
        thresholds = center - sigma + sigma * jnp.array([-upper_root, -lower_root, lower_root, upper_root])
        thresholds = jnp.concatenate((jnp.zeros(1), jnp.where(saturated, thresholds, 0.)))
        if removal_edges is not None:
            thresholds = jnp.concatenate((thresholds, removal_edges))
        # Invert the native U(p)=Er panel crossings on the live replacement
        # interval. U is monotone until the proposal becomes nonfinite.
        nucleus = jnp.where(jnp.isfinite(nucleus_mass) & (nucleus_mass > 0), nucleus_mass, 1.)
        remnant = nucleus - mass + thresholds
        latent = (nucleus*nucleus - remnant*remnant)/(2*nucleus)
        latent = jnp.where((remnant >= 0.) & jnp.isfinite(latent), latent, split)
        edges = jnp.concatenate((edges, jnp.clip(latent, split, local.pmax)))
    edges = jnp.sort(edges)
    def piece(interval):
        left, right = interval
        lower = jnp.maximum(lo, left)
        upper = jnp.maximum(lower, jnp.minimum(hi, right))
        weights = measure.masses * ((upper - lower) / (hi - lo))
        positive = (measure.masses > 0.) & (upper > lower)

        def filled():
            result = histogram.uniform_bins(lower, upper, weights, order=order,
                                            fixed_support=True)
            return result._replace(valid=result.valid & jnp.all(~positive | (weights > 0.)))

        def empty():
            return histogram.HistogramRule(jnp.zeros(order), jnp.zeros(order),
                                           jnp.asarray(0.), jnp.asarray(True))

        return jax.lax.cond(jnp.sum(weights) > 0, filled, empty)

    pieces = jax.lax.map(piece, (edges[:-1], edges[1:]))
    momentum = pieces.nodes.reshape(-1)
    weights = pieces.weights.reshape(-1)
    removal = nuclear.local_removal_energy(momentum, kf, mass, radial_parameters.removal,
                                           momentum_dependent=spec.momentum_dependent)
    bad_from = nucleus_mass / 2
    if bound_replacement:
        # A reversed interval supplies Er >= maxBind. At nonzero physical
        # momentum all such values are outside the strict timelike domain.
        bad_from = jnp.minimum(bad_from, mass - mass * mass / (2 * nucleus_mass))
    bad_from = jnp.clip(jnp.maximum(cap, bad_from), 0., local.pmax)
    bad_probability = nuclear.interval_probability(measure, bad_from, local.pmax)
    pieces_valid = jnp.all(pieces.valid)
    valid = (measure.valid & pieces_valid & (bad_probability == 0) &
             jnp.isfinite(nucleus_mass) & (nucleus_mass > 0) &
             jnp.isfinite(radial_parameters.removal) &
             jnp.isfinite(radius) & (radius >= 0) & jnp.isfinite(hbarc) & (hbarc > 0))
    derivative_boundary = spec.momentum_dependent & jnp.any(measure.edges == cap) & (cap > 0.)
    result = radial.ConditionalRule(jnp.where(valid, momentum, jnp.nan),
        jnp.where(valid, removal, jnp.nan), jnp.where(valid, weights, jnp.nan),
        jnp.where(valid, 1., jnp.nan), valid)
    return result, derivative_boundary, bad_probability

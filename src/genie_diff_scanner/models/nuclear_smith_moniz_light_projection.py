"""Outgoing-lepton projections of the stationary A<4 Smith–Moniz Q² law."""
import jax
import jax.numpy as jnp

from ..core.contracts import Status
from . import free_weak_projection as two_body
from . import nuclear_smith_moniz_light as light


def _transfer(energy, outgoing, mi, mf, qlow, qhigh):
    """Preserve an exact support endpoint across the coordinate round trip."""
    q = two_body.q2_from_energy(energy, outgoing, mi, mf)
    q = jnp.where(outgoing == two_body.energy_from_q2(energy, qlow, mi, mf), qlow, q)
    return jnp.where(outgoing == two_body.energy_from_q2(energy, qhigh, mi, mf), qhigh, q)


def energy_density(parameters, spec, energy, outgoing, **options):
    mi, mf, ml, low, high, allowed, valid, opening = light._kinematics(
        energy, spec, options['initial_mass'], options['final_mass'], options['lepton_mass'], options['q2_min'])
    q = _transfer(energy, outgoing, mi, mf, low, high)
    child = light.differential(parameters, spec, energy, jnp.maximum(q, 0.), **options)
    valid &= jnp.isfinite(outgoing) & (outgoing >= 0.) & (child.value_status[0] != Status.INVALID_INPUT)
    supported = allowed & (q >= low) & (q <= high) & (outgoing >= ml)
    boundary = (energy == opening) | (supported & (child.gradient_status[0] == Status.UNDEFINED_DERIVATIVE))
    return light._prediction(jnp.where(supported, 2*mi*child.values[0], 0.), valid, boundary)


def energy_angle_bin(parameters, spec, energy, lower, upper, cosine_lower, cosine_upper, *, order, **options):
    mi, mf, ml, low, high, allowed, valid, opening = light._kinematics(
        energy, spec, options['initial_mass'], options['final_mass'], options['lepton_mass'], options['q2_min'])
    panels = two_body.energy_panels(energy, lower, upper, cosine_lower, cosine_upper, mi, mf, ml, options['q2_min'])
    physical_lower = two_body.energy_from_q2(energy, high, mi, mf)
    physical_upper = two_body.energy_from_q2(energy, low, mi, mf)
    valid &= panels.valid
    boundary = (energy == opening) | panels.angle_fold_tie
    for edge in (lower, upper):
        boundary |= allowed & ((edge == physical_lower) | (edge == physical_upper))
        angle = two_body.lab_cosine(energy, edge, mi, mf, ml)
        inside = allowed & (edge >= physical_lower) & (edge <= physical_upper) & (edge > ml)
        for cut in (cosine_lower, cosine_upper):
            boundary |= inside & (jnp.abs(cut) < 1.) & (angle == cut)

    def piece(a, b, active):
        # The Q² interval reverses as Eprime increases. Empty panels call the
        # underlying law with a valid zero-width interval for input validation.
        left = jnp.where(active, jnp.clip(_transfer(energy, b, mi, mf, low, high),low,high), 0.)
        right = jnp.where(active, jnp.clip(_transfer(energy, a, mi, mf, low, high),low,high), 0.)
        child = light.integral(parameters, spec, energy, q2_lower=left, q2_upper=right, order=order, **options)
        return child.values[0], child.value_status[0]

    values, statuses = jax.vmap(piece)(panels.edges[:-1], panels.edges[1:], panels.active)
    valid &= jnp.all(statuses != Status.INVALID_INPUT)
    return light._prediction(jnp.sum(values), valid, boundary)

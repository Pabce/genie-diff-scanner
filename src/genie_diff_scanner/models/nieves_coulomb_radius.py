"""Moving vertex endpoint for the shared LocalFGM and Coulomb radius."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp

from ..core.contracts import Status
from ..numerics.moving_boundary import gauss_legendre
from . import free_weak, nuclear_coulomb, nuclear_general, nuclear_nieves_total
from . import nuclear_vertex_policy as vertex
from .nuclear_qel_radial_boundary import vertex_normalization


def radius_endpoint(doc, resolved, state, spec, config, controls, rule):
    """Return the normalized density endpoint and its two stationary rates.

    Where the outer histogram is empty, only its p=0 atom reaches the moving
    edge. The normalized mean of any piece contributes -factor times its
    value. At fixed physical radius the separate Coulomb-potential derivative
    is already in the signed-bin response.
    """
    target = resolved.child.target
    physical = doc['constants']
    options = {k:physical[k] for k in ('initial_mass', 'final_mass', 'lepton_mass',
                                       'gf', 'pion_mass', 'q2_min', 'hbarc')}
    speed = 3. * target.a**(1./3.)
    potential_rule = gauss_legendre(64)
    density = SimpleNamespace(method='density')

    @jax.jit
    def geometry(parameters):
        r0 = parameters[controls['vertex_r0']]
        edge = speed * r0
        local = resolved.rebind(parameters)
        momentum = local.parameters.momentum
        kf = nuclear_general.local_fermi_momentum(edge, target, hbarc=physical['hbarc'])
        envelope = vertex.realistic_envelope(r0, target)
        fill = nuclear_general._native_fill_grid(jnp.asarray(momentum.pmax), local.spec)[1]
        empty = nuclear_general.local_empty_histogram(momentum, kf, local.spec)
        valid = envelope.valid & ~envelope.clipped & empty & (kf < fill)
        boundary = envelope.derivative_boundary | (kf == fill)
        return edge, kf, valid, boundary

    @jax.jit
    def evaluate(parameters, points):
        edge, kf, valid, boundary = geometry(parameters)
        norm = vertex_normalization(target, density, edge)
        factor = edge**2 * nuclear_general.density(edge, target) * speed / norm
        local = resolved.rebind(parameters)
        stationary = state._replace(momentum=jnp.zeros(3), removal=local.parameters.removal, pauli_kf=kf)
        coulomb = nuclear_coulomb.Parameters(parameters[controls['coulomb_r0']],
            parameters[controls['coulomb_scale']], physical['alpha'], physical['hbarc'])
        voltage = nuclear_coulomb.potential(coulomb, target, edge, potential_rule, mode=config.coulomb_rmax_mode)
        ff = {name:parameters[name] for name in free_weak.cc_parameter_keys()}
        def at(row):
            def rate(potential):
                return nuclear_nieves_total.angular_integral(ff, stationary, spec, row[0],
                    radius=edge, potential=potential, relative_q_shift=parameters[controls['qvalue_shift']],
                    config=config, rule=rule, **options)
            bare, active = rate(0.), rate(voltage.total)
            good = ((bare.value_status[0] <= Status.PHYSICAL_ZERO)
                    & (active.value_status[0] <= Status.PHYSICAL_ZERO)
                    & (voltage.value_status[0] <= Status.PHYSICAL_ZERO))
            return bare.total, active.total - bare.total, good
        bare, signed, good = jax.lax.map(at, points)
        good &= valid & jnp.isfinite(factor) & (factor > 0.)
        flags = jnp.where(boundary, Status.UNDEFINED_DERIVATIVE,
                          jnp.where(good, Status.OK, Status.UNQUALIFIED))
        return factor, bare, signed, flags

    return geometry, evaluate

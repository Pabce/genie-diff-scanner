"""Candidate live response for one globally weighted generated RPA packet."""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from genie_diff_scanner.core.contracts import Status
from genie_diff_scanner.models import nuclear_coulomb, nuclear_general
from genie_diff_scanner.models.nuclear_nieves_local_coulomb import moving_response
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre


class DeltaPacket(NamedTuple):
    values: object
    columns: object
    flags: object
    source_mass: object


def make_delta_piece(template, profile, physics, *, transfer, alpha, potential_order=64):
    """Each line retains its signed RPA-on minus RPA-off numerator."""
    potential_rule = gauss_legendre(potential_order)
    hbarc=physics['hbarc']

    @jax.jit
    def packet(form_factors, controls, energy, vertex_r0, radii, radial_weights, momenta, momentum_weights):
        def quantities(qshift_and_scale):
            shift, scale = qshift_and_scale

            def at_radius(inputs):
                radius, weight = inputs
                kf=nuclear_general.local_fermi_momentum(radius,profile.target,hbarc=hbarc)
                state=template._replace(pauli_kf=kf)
                potential=nuclear_coulomb.potential(
                    nuclear_coulomb.Parameters(vertex_r0,scale,alpha,hbarc),profile.target,radius,potential_rule)

                def at_momentum(momentum):
                    args=(form_factors,state,profile,energy,radius,momentum,potential.total,shift,transfer)
                    on=moving_response(*args,do_rpa=True,split_rpa_outer=True,**physics)
                    off=moving_response(*args,**physics)
                    flags=jnp.stack([on.value_status[0],off.value_status[0],
                                     on.gradient_status[0],off.gradient_status[0],potential.value_status[0]])
                    return on.total-off.total, flags

                def active():
                    rates, flags=jax.lax.map(at_momentum,momenta)
                    return weight*(momentum_weights@rates),flags

                def inactive():
                    return jnp.asarray(0.),jnp.full((momenta.size,5),Status.PHYSICAL_ZERO,dtype=jnp.int64)
                return jax.lax.cond(weight>0.,active,inactive)

            rates,flags=jax.lax.map(at_radius,(radii,radial_weights))
            return rates,(rates,flags)

        columns,(values,flags)=jax.jacfwd(quantities,has_aux=True)(controls)
        return DeltaPacket(values,columns,flags,jnp.sum(radial_weights))

    return packet

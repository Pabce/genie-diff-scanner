"""Candidate live stationary response for the generated LocalFGM finite atom."""
import jax
import jax.numpy as jnp

from genie_diff_scanner.models import nuclear_coulomb, nuclear_general
from genie_diff_scanner.models import nuclear_nieves_total as total
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre

from .generated_rpa_delta_piece import DeltaPacket


def make_atom_piece(template, profile, physics, *, rule, alpha, potential_order=64):
    potential_rule=gauss_legendre(potential_order)
    hbarc=physics['hbarc']
    on=total.NativeConfig(do_rpa=True)
    off=total.NativeConfig(do_rpa=False)

    @jax.jit
    def packet(form_factors, controls, energy, vertex_r0, radii, radial_weights):
        def quantities(qshift_and_scale):
            shift,scale=qshift_and_scale
            def at_radius(radius):
                kf=nuclear_general.local_fermi_momentum(radius,profile.target,hbarc=hbarc)
                state=template._replace(momentum=jnp.zeros(3),pauli_kf=kf)
                potential=nuclear_coulomb.potential(nuclear_coulomb.Parameters(
                    vertex_r0,scale,alpha,hbarc),profile.target,radius,potential_rule)
                def response(config):
                    return total.angular_integral(form_factors,state,profile,energy,radius=radius,
                        potential=potential.total,relative_q_shift=shift,config=config,rule=rule,**physics)
                yes,no=response(on),response(off)
                flags=jnp.stack((yes.value_status[0],no.value_status[0],yes.gradient_status[0],
                                 no.gradient_status[0],potential.value_status[0]))
                return yes.total-no.total,flags
            values,flags=jax.lax.map(at_radius,radii)
            rates=radial_weights*values
            return rates,(rates,flags)
        columns,(values,flags)=jax.jacfwd(quantities,has_aux=True)(controls)
        return DeltaPacket(values,columns,flags,jnp.sum(radial_weights))
    return packet

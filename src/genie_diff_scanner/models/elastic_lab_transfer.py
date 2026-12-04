"""Positive-momentum Ahrens phase space resolved in laboratory transfer."""

import jax
import jax.numpy as jnp

from ..core.contracts import Status
from . import nuclear_elastic as elastic
from .elastic_outgoing import _positive_root
from .nuclear_qel_angular_integral import _polynomial_roots


def _momentum_squared(energy, center, half, mass):
    difference = energy - center
    return jnp.array([(difference-mass)*(difference+mass), -2*half*difference, half*half])


def outgoing_contacts(beam, lower, upper, cosines, momentum_edges, recoil_levels, *,
                      nucleus_mass, remnant_mass, recoil_mass, floor, hit_energies=None):
    """Split the massless rectangle at held phase and ground-remnant Pauli faces."""
    if hit_energies is not None and len(recoil_levels):
        raise ValueError('Source-integrated Pauli levels require ground-remnant contact energies')
    systems = (beam+nucleus_mass-jnp.hypot(remnant_mass,momentum_edges)
               if hit_energies is None else beam+hit_energies)
    center, half = (lower+upper)/2., (upper-lower)/2.
    omega2 = _momentum_squared(beam,center,half,0.)
    angles = jnp.asarray(cosines)
    angle_q2 = 2*beam*(1.-angles)
    transfer2 = jnp.concatenate((omega2.at[0].add(floor)[None,:],
        omega2+jnp.pad(angle_q2[:,None]*jnp.array([center,half]),((0,0),(0,1)))))
    recoil_energies = jnp.hypot(recoil_mass,recoil_levels)
    from_floor = floor/jnp.where(angle_q2>0.,angle_q2,1.)
    from_floor = jnp.where(angle_q2>0.,from_floor,0.)

    def quadratic(difference, momentum2, multiplier):
        # Both constituent energy squares have the same Eprime^2 term.
        a,b = difference[:2]
        c0,c1,c2 = momentum2
        coefficient = jnp.array([b*b-multiplier*c2,2*a*b-multiplier*c1,a*a-multiplier*c0])
        return _polynomial_roots(coefficient)

    def roots_to_energy(roots, square):
        momentum2 = jnp.polyval(square[::-1],roots)
        real = (roots>-1.) & (roots<1.) & (momentum2>=0.)
        return jnp.where(real,center+half*roots,0.), momentum2

    def at_face(momentum, system):
        recoil2 = _momentum_squared(system,center,half,recoil_mass)

        def at_transfer(d2):
            offset = (recoil2-d2).at[0].add(-momentum*momentum)
            roots = quadratic(offset,d2,4*momentum*momentum)
            return roots_to_energy(roots,recoil2)[0]

        return jnp.concatenate((jnp.array([system-recoil_mass]),system-recoil_energies,
                                jax.vmap(at_transfer)(transfer2).ravel()))

    def at_pauli_level(momentum, energy):
        hit2 = _momentum_squared(beam+nucleus_mass-energy,center,half,remnant_mass)

        def at_transfer(d2):
            offset = (d2-hit2).at[0].add(-momentum*momentum)
            roots = quadratic(offset,hit2,4*momentum*momentum)
            candidates,p2 = roots_to_energy(roots,hit2)
            return jnp.where(p2<=momentum_edges[-1]**2,candidates,0.)

        return jax.vmap(at_transfer)(transfer2).ravel()

    return jnp.concatenate((from_floor, jax.vmap(at_face)(momentum_edges,systems).ravel(),
                            jax.vmap(at_pauli_level)(recoil_levels,recoil_energies).ravel()))


def fixed_pauli_momentum_contacts(beam,cosines,cap,kf,*,nucleus_mass,remnant_mass,recoil_mass,floor):
    """Momentum contacts between the fixed Pauli recoil and lab angular faces."""
    pauli_energy = jnp.hypot(recoil_mass,kf)
    intercept = beam+nucleus_mass-remnant_mass-pauli_energy
    upper_t = cap**2/(jnp.hypot(remnant_mass,cap)+remnant_mass)

    def angle(c):
        slope = 2*beam*(1-c)
        d2 = (beam-intercept)**2+slope*intercept
        a = d2-kf*kf
        b = 2*(beam*c-intercept-remnant_mass)
        coeff = jnp.asarray([b*b-4*kf*kf,2*a*b-8*kf*kf*remnant_mass,a*a])
        roots = _polynomial_roots(coeff)
        floor_join = intercept-floor/jnp.where(slope>0.,slope,1.)
        roots = jnp.concatenate((roots,jnp.atleast_1d(jnp.where(slope>0.,floor_join,-1.))))
        active = jnp.isfinite(roots)&(roots>0.)&(roots<upper_t)&(intercept>roots)
        t = jnp.where(active,roots,0.)
        return _positive_root(t*(2*remnant_mass+t))

    return jax.vmap(angle)(jnp.asarray(cosines)).ravel()


def density(parameters, profile, beam, outgoing, momentum, hit_energy, radius, *,
            cosine_limits, transfer_rule, azimuth_rule, fixed_phase=False, **rate_options):
    """dσ/dEprime from a normalized azimuthal average of native dσ/dQ²."""
    floor = parameters.get('EM-Q2-min',profile.q2_min)
    c_lo,c_hi = cosine_limits
    valid = ((beam>0.) & (outgoing>=0.) & (momentum>0.) & (hit_energy>momentum) &
             (floor>0.) & (c_lo>=-1.) & (c_lo<=c_hi) & (c_hi<=1.) &
             jnp.all(jnp.isfinite(jnp.stack((beam,outgoing,momentum,hit_energy,radius,floor,c_lo,c_hi)))))
    omega = beam-outgoing
    recoil_energy = hit_energy+omega
    recoil_mass = profile.pdg_mass
    recoil = _positive_root((recoil_energy-recoil_mass)*(recoil_energy+recoil_mass))
    q2_low = jnp.maximum(floor,2*beam*outgoing*(1.-c_hi))
    q2_high = 2*beam*outgoing*(1.-c_lo)
    low = jnp.maximum(jnp.abs(momentum-recoil),_positive_root(omega**2+q2_low))
    high = jnp.minimum(momentum+recoil,_positive_root(omega**2+q2_high))
    angular_contact = (high==low) | (recoil_energy==recoil_mass)

    def occupied():
        mass = jnp.sqrt((hit_energy-momentum)*(hit_energy+momentum))
        phase = jnp.cos(jnp.pi*azimuth_rule.nodes)
        def at_transfer(transfer):
            beam_z = (beam**2+transfer**2-outgoing**2)/(2*transfer)
            beam_x = _positive_root((beam-beam_z)*(beam+beam_z))
            pz = ((recoil-momentum)*(recoil+momentum)-transfer**2)/(2*transfer)
            px = _positive_root((momentum-pz)*(momentum+pz))
            parallel = (beam_z*pz+beam_x*px*phase)/beam
            q2 = (transfer-omega)*(transfer+omega)

            def at_azimuth(lab_z):
                state = elastic.State(beam*(hit_energy-lab_z)/mass,mass,radius,beam)
                rate = elastic.differential(parameters,state,q2,profile,**rate_options)
                return rate._replace(value=rate.value*(hit_energy-lab_z)/momentum)

            return jax.vmap(at_azimuth)(parallel)

        def panel(a,b):
            width = b-a
            rate = jax.vmap(at_transfer)(a+width*transfer_rule.nodes)
            value = width*(transfer_rule.weights@rate.value@azimuth_rule.weights)
            status = jnp.max(rate.value_status)
            status = jnp.where(status<=Status.PHYSICAL_ZERO,
                               jnp.where(value==0.,Status.PHYSICAL_ZERO,Status.OK),status)
            gradient = jnp.maximum(status,jnp.max(jnp.where(rate.gradient_status<=Status.PHYSICAL_ZERO,
                                                            Status.OK,rate.gradient_status)))
            return elastic.Result(value,status,gradient)

        if profile.suppression=='none':
            return panel(low,high)
        fixed_radius = elastic.State(beam,mass,radius,beam)
        transfers = elastic.suppression_transfer_joins(fixed_radius,profile,rate_options)
        joins = _positive_root(omega**2+transfers)
        edges = jnp.sort(jnp.concatenate((jnp.stack((low,high)),jnp.clip(joins,low,high))))

        def occupied_panel(bounds):
            a,b = bounds
            return jax.lax.cond(b>a,lambda:panel(a,b),
                lambda:elastic.Result(jnp.asarray(0.),jnp.asarray(Status.PHYSICAL_ZERO),
                                      jnp.asarray(Status.PHYSICAL_ZERO)))

        pieces = jax.lax.map(occupied_panel,(edges[:-1],edges[1:]))
        value = jnp.sum(pieces.value)
        status = jnp.max(jnp.where(pieces.value_status<=Status.PHYSICAL_ZERO,Status.OK,pieces.value_status))
        status = jnp.where((status==Status.OK)&(value==0.),Status.PHYSICAL_ZERO,status)
        gradient = jnp.maximum(status,jnp.max(jnp.where(pieces.gradient_status<=Status.PHYSICAL_ZERO,
                                                         Status.OK,pieces.gradient_status)))
        return elastic.Result(value,status,gradient)

    def empty():
        status = jnp.where(valid,Status.PHYSICAL_ZERO,Status.INVALID_INPUT)
        # A radius-only tangent changes Pauli survival but neither the
        # initial BR state nor these lepton/recoil transfer limits.
        gradient = jnp.where(valid & angular_contact & ~jnp.asarray(fixed_phase),
                             Status.UNDEFINED_DERIVATIVE,status)
        return elastic.Result(jnp.where(valid,0.,jnp.nan),status,gradient)

    return jax.lax.cond(valid & (recoil_energy>recoil_mass) & (high>low),occupied,empty)

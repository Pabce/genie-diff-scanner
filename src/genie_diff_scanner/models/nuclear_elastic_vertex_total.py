"""Radius-independent elastic state with the native local-Pauli vertex CDF.

Only the Pauli veto may depend on radius. The elementary dSigma/dQ2 already
contains the full azimuth, so its multiplier is the CDF azimuth average.
"""
import jax
import jax.numpy as jnp
from ..core.contracts import Status
from . import nuclear_elastic as elastic, nuclear_vertex_cdf, nuclear_general
from . import elastic_outgoing, elastic_quadratic_binding_contacts, nuclear_effective
from . import nuclear_qel_invariants as angular
from . import elastic_polynomial_binding_contacts
from .elastic_outgoing import _positive_root as elastic_outgoing_root


class _ConstantMeasure:
    def __init__(self,levels,value):
        self.levels,self.value=levels,value
    def recoil_boundaries(self):
        return self.levels
    def __call__(self,momentum):
        return jnp.full_like(momentum,self.value)


def eligible(child,profile,method,local_pauli):
    return (child.selection.algorithm.name in ('genie::FGMBodekRitchie','genie::EffectiveSF',
        'genie::SpectralFunc1d','genie::SpectralFunc') and profile.assume_free and
        profile.suppression=='none' and profile.cc_recoil_mass is None and local_pauli and
        method in ('uniform_volume','density'))


def momentum_contacts(child, medium, profile, energy, levels, cutoff, *, keep_on_shell, momentum_dependent, support_upper):
    """Incoming momentum joins for each active FermiMover energy law."""
    family = child.selection.algorithm.name
    mass = profile.pdg_mass
    effective = family == 'genie::EffectiveSF'
    fixed_removal = family == 'genie::FGMBodekRitchie' or (
        family == 'genie::SpectralFunc1d' and child.spec.use_rfg_removal)
    if profile.lepton_mass > 0. and not (effective or momentum_dependent):
        offset, radical_mass, sign = ((0., mass, 1.) if keep_on_shell else
                                      (medium.nucleus_mass, medium.remnant_mass, -1.))
        def massive(kf):
            return elastic_polynomial_binding_contacts.massive_radical_total_pauli_joins(
                energy, profile.lepton_mass, mass, kf, cutoff, support_upper,
                offset, radical_mass, sign)
        roots, ties = jax.lax.map(massive, jnp.asarray(levels))
        return roots.ravel(), jnp.any(ties)
    if momentum_dependent and not (effective or fixed_removal):
        return jnp.empty(0), jnp.asarray(False)
    if effective or momentum_dependent:
        removal = nuclear_effective.binding_energy(child.parameters) if effective else child.parameters.removal
        cap = support_upper
        both_channels = effective and not momentum_dependent
        first_weight, second_weight = (nuclear_effective.channel_weights(child.parameters, child.spec)
                                       if both_channels else (1., 0.))
        if profile.lepton_mass > 0.:
            half = cap/2
            curvature = -half**2/(2*(medium.nucleus_mass-mass))
            coefficients = jnp.stack((mass-removal+curvature,2*curvature,curvature))
            def massive_kinetic(kf):
                first, first_tie = elastic_polynomial_binding_contacts.massive_polynomial_total_pauli_joins(
                    coefficients,0.,cap,energy,profile.lepton_mass,mass,kf,cutoff)
                first = jnp.where(first_weight>0.,first,0.)
                tie = (first_weight>0.) & first_tie
                if both_channels:
                    pair, pair_tie = elastic_polynomial_binding_contacts.massive_radical_total_pauli_joins(
                        energy,profile.lepton_mass,mass,kf,cutoff,cap,
                        medium.deuteron_mass-2*removal,medium.other_mass,-1.)
                    first = jnp.concatenate((first,jnp.where(second_weight>0.,pair,0.)))
                    tie |= (second_weight>0.) & pair_tie
                return first,tie
            roots,ties = jax.lax.map(massive_kinetic,jnp.asarray(levels))
            return roots.ravel(),jnp.any(ties)
        def contacts(kf):
            first, tie = elastic_quadratic_binding_contacts.total_pauli_momentum_joins(
                energy, mass, mass-removal, medium.nucleus_mass-mass, cap, kf, cutoff)
            first = jnp.where(first_weight>0., first, 0.)
            if both_channels:
                pair = elastic_outgoing.ground_remnant_pauli_total_momentum_joins(
                    energy, medium.deuteron_mass-2*removal, medium.other_mass, mass, kf, cutoff)
                first = jnp.concatenate((first, jnp.where(second_weight>0., pair, 0.)))
            return first, (first_weight>0.) & tie
    else:
        def contacts(kf):
            if keep_on_shell:
                roots = elastic_outgoing.on_shell_pauli_total_momentum_joins(energy, mass, mass, kf, cutoff)
            else:
                roots = elastic_outgoing.ground_remnant_pauli_total_momentum_joins(
                    energy, medium.nucleus_mass, medium.remnant_mass, mass, kf, cutoff)
            return roots, jnp.asarray(False)
    roots, ties = jax.lax.map(contacts, jnp.asarray(levels))
    return roots.ravel(), jnp.any(ties)


def _constant_orbit_contact(recoil, measure, *,
                            varying_radius, varying_recoil):
    """Smoothness of a constant-recoil orbit for the selected derivatives."""
    end = measure.r0 * measure.target.a**(1/3) * (3 if measure.method=='density' else 1)
    kind, (size, shape) = nuclear_general.density_parameters(measure.target)
    peak = size * max(0., 1-1/shape)**.5 if kind=='mho' and shape>0. else 0.
    _, at_peak, at_end, *_ = measure.recoil_boundaries()
    # A crossing at the outer endpoint has finite nonzero radial weight.
    # The interior MHO maximum has a square-root cusp in recoil momentum.
    # At fixed recoil equal to that maximum every radius passes the veto.
    endpoint_contact = (end!=peak) & (recoil==at_end) & (varying_radius or varying_recoil)
    peak_contact = (peak>0.) & (end>=peak) & (recoil==at_peak) & varying_recoil
    return endpoint_contact | peak_contact


def integral(parameters,state,profile,geometry,measure,transfer_rule,*,total_energy,azimuth_order=12,
             varying_radius=True,varying_recoil=True,on_shell_rest_momentum=None,**options):
    """Full Q² measure times a separately normalized live vertex survival law."""
    if not profile.assume_free or profile.suppression!='none' or profile.cc_recoil_mass is not None:
        raise ValueError('CDF total needs an unsuppressed radius-independent NC/EM elastic rate')
    if type(azimuth_order) is not int or azimuth_order<2:
        raise ValueError('A bounded azimuth quadrature order is required')
    recoil=jnp.asarray(measure.recoil_boundaries())
    total=jnp.asarray(total_energy)
    ceilings=total-jnp.hypot(profile.pdg_mass,recoil)
    joins=jax.vmap(lambda endpoint:geometry.energy_bin_joins(endpoint,endpoint))(ceilings).ravel()
    edges,above,valid,support=elastic._transfer_partition(parameters,state,profile,
        *geometry.q2_bounds,joins,options)
    widths=jnp.log(edges[1:]/edges[:-1]);rule=transfer_rule
    coordinate=jnp.sin(jnp.pi*rule.nodes/2)**2
    derivative=jnp.pi*jnp.sin(jnp.pi*rule.nodes)/2
    nodes=edges[:-1,None]*jnp.exp(widths[:,None]*coordinate)
    weights=widths[:,None]*derivative*rule.weights*nodes
    # A control-only probe above every Fermi-density extremum checks the full
    # source vertex measure, even when every physical contribution is blocked.
    control=nuclear_vertex_cdf.pauli_probability(2*jnp.max(recoil)+1.,measure.r0,
        measure.target,method=measure.method,hbarc=measure.hbarc,order=measure.order)
    def average():
        axis=(geometry.transfer_center-nodes.ravel())/jnp.where(geometry.transfer_slope>0.,geometry.transfer_slope,1.)
        axis=jnp.clip(axis,-1.,1.)
        minimum=jnp.hypot(profile.pdg_mass,jnp.min(recoil))
        maximum=jnp.hypot(profile.pdg_mass,jnp.max(recoil))
        def moment(c,law):
            result,_=angular._weighted_azimuth_moments(jnp.atleast_1d(c),(),geometry.energy_center,
                geometry.energy_parallel,geometry.energy_transverse,total,profile.pdg_mass,
                law,azimuth_order)
            return result[0]/(2*jnp.pi)
        def at(c):
            center=total-geometry.energy_center-geometry.energy_parallel*c
            plane=jnp.abs(geometry.energy_transverse*elastic_outgoing_root(1-c*c))
            # Strict complete-orbit bounds prove a locally constant CDF.
            # Equalities and all partial orbits retain the original kernel.
            return jax.lax.cond(center-plane>maximum,
                lambda:moment(c,_ConstantMeasure(recoil,1.)),
                lambda:jax.lax.cond((center+plane>=profile.pdg_mass)&(center+plane<minimum),
                    lambda:jnp.asarray(0.),lambda:moment(c,measure)))
        return jax.lax.map(at,axis).reshape(nodes.shape)
    constant_orbit = (geometry.energy_parallel==0.) & (geometry.energy_transverse==0.)
    if on_shell_rest_momentum is None:
        lepton = geometry.energy_center
        rest_momentum = elastic_outgoing_root((lepton-profile.lepton_mass)*(lepton+profile.lepton_mass))
    else:
        # Elastic scattering in the unboosted COM preserves the incoming
        # momentum magnitude for identical initial and final particle masses.
        rest_momentum = on_shell_rest_momentum
    def occupied():
        return jax.lax.cond(constant_orbit,lambda:jnp.full_like(nodes,measure(rest_momentum)),average)
    probability=jax.lax.cond(above & geometry.open_phase_space,occupied,lambda:jnp.zeros_like(nodes))
    valid &= jnp.isfinite(total) & (total>0.) & geometry.valid & control.valid & jnp.all(jnp.isfinite(probability)&(probability>=0.))
    valid &= jnp.all(jnp.isfinite(recoil))
    constant_contact = above & geometry.open_phase_space & constant_orbit & _constant_orbit_contact(rest_momentum,measure,
        varying_radius=varying_radius,varying_recoil=varying_recoil)
    result=elastic._integrated_response(parameters,state,profile,nodes,weights*probability,
        above,valid,support|(control.derivative_boundary & varying_radius)|constant_contact,options,open_kinematic_quadrature=True)
    return result


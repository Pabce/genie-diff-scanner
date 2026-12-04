"""Removal-coordinate support breakpoints for the native MB LS CC fold."""
import jax.numpy as jnp

from . import free_weak as weak
from . import nuclear_qel_com as com


def removal_breakpoints(momentum, medium, spec, energy, pauli_kf, *,
                        initial_mass=None, final_mass=None, lepton_mass=None):
    """Map two-body threshold and recoil ceiling crossings into Er."""
    if spec.binding_mode != 'UseNuclearModel':
        return jnp.zeros(8)
    mi = initial_mass
    if mi is None:
        mi = weak.NEUTRON_MASS if spec.target.neutron else weak.PROTON_MASS
    mf = final_mass
    if mf is None:
        mf = weak.PROTON_MASS if spec.target.neutron else weak.NEUTRON_MASS
    ml = weak.LEPTON_MASSES[abs(spec.probe_pdg)] if lepton_mass is None else lepton_mass
    onshell = jnp.sqrt(mi * mi + momentum * momentum)
    recoil_energy = (jnp.maximum(onshell, jnp.sqrt(mf * mf + pauli_kf**2))
                     if spec.do_pauli else onshell)
    recoil_p = com._positive_sqrt((recoil_energy - mf) * (recoil_energy + mf))
    total_momentum = jnp.abs(jnp.array([energy - momentum, energy + momentum]))
    # At s=(mf+ml)^2, solve E+Eb=sqrt(s+|k+p|^2) at the two
    # limiting incoming momentum orientations.
    threshold = jnp.sqrt((mf + ml)**2 + total_momentum**2) - energy
    # At a collinear outgoing-lepton endpoint the final momenta add
    # or subtract longitudinally, at fixed recoil energy R.
    lepton_momentum = total_momentum[:, None] + jnp.array([-recoil_p, recoil_p])
    ceiling = recoil_energy + jnp.sqrt(ml * ml + lepton_momentum**2) - energy
    # Lepton at rest, and the coincidence of the recoil ceiling with
    # the two-body threshold at some intermediate incoming direction.
    inside = jnp.array([recoil_energy + ml - energy,
                        recoil_energy * (mf + ml) / mf - energy])
    limits = jnp.concatenate((threshold, ceiling.reshape(-1), inside))
    remnant_energy = medium.nucleus_mass - limits
    remnant_mass = com._positive_sqrt((remnant_energy - momentum) *
                                     (remnant_energy + momentum))
    relevant = jnp.concatenate((jnp.ones(2, dtype=bool),
                                jnp.full((6,), recoil_energy >= mf)))
    valid = relevant & (remnant_energy > momentum) & jnp.isfinite(limits)
    return jnp.where(valid, remnant_mass - (medium.nucleus_mass - mi), 0.)


def stationary_removal_breakpoints(spec, energy, pauli_kf, *, initial_mass=None,
                                   final_mass=None, lepton_mass=None, q2_min=weak.NATIVE_Q2_MIN):
    """Live removal edges of the retained zero-physical-momentum response."""
    mi = initial_mass
    if mi is None:
        mi = weak.NEUTRON_MASS if spec.target.neutron else weak.PROTON_MASS
    mf = final_mass
    if mf is None:
        mf = weak.PROTON_MASS if spec.target.neutron else weak.NEUTRON_MASS
    ml = weak.LEPTON_MASSES[abs(spec.probe_pdg)] if lepton_mass is None else lepton_mass
    # At physical p=0 all nuclear cuts are bounds on the recoil energy.
    shifted_floor = (mi * mi + mf * mf) / (2 * mi)
    recoil = jnp.maximum(mi, shifted_floor)
    if spec.do_pauli:
        recoil = jnp.maximum(recoil, jnp.sqrt(mf * mf + pauli_kf**2))
    recoil_p = com._positive_sqrt((recoil-mf)*(recoil+mf))
    threshold = jnp.sqrt(energy**2 + (mf+ml)**2) - energy
    ceiling = recoil + jnp.sqrt(ml * ml + (energy + jnp.array([-recoil_p, recoil_p]))**2) - energy

    # Q² = 2 Eb R - Eb² - mf² at fixed recoil energy R.
    floor_distance = (recoil-mf)*(recoil+mf) - q2_min
    distance = com._positive_sqrt(floor_distance)
    floor_recoil = jnp.where(floor_distance >= 0, recoil + jnp.array([-distance, distance]), mi)
    delta = (ml*ml+q2_min)/(2*jnp.where(energy > 0., energy, 1.))
    delta_safe = jnp.where(delta > 0., delta, 1.)
    lepton_energy = (ml*ml+delta_safe**2)/(2*delta_safe)
    lepton_z = lepton_energy - delta_safe
    floor_endpoint = lepton_energy + jnp.sqrt(mf*mf+(energy-lepton_z)**2) - energy
    floor_endpoint = jnp.where(delta > 0., floor_endpoint, mi)
    bound_energies = jnp.concatenate((jnp.atleast_1d(threshold), ceiling, floor_recoil,
                                     jnp.atleast_1d(floor_endpoint)))
    return mi - bound_energies

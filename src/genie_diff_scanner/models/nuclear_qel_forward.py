"""Source-aligned forward recoil boundary for regular LS CCQE states."""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import free_weak as weak
from . import nuclear_general as nuclear
from . import nuclear_qel_com as com


class ForwardBoundary(NamedTuple):
    root: object
    join: object
    cap: object
    has_root: object
    certified: object
    degenerate: object


def forward_recoil(initial, spec, radial_spec, energy, removal_offset, pmax,
                   *, initial_mass=None, final_mass=None, lepton_mass=None):
    """Find a root of the same continuous recoil-ceiling equation on both sides.

    The monotonicity certificate covers the regular positive mass-gap branch
    for nuclear-model, ground-state remnant, or regular Valencia binding.
    No split is needed if both certified endpoint residuals have the same
    strict sign. Valencia's native remnant clamp must stay inactive here.
    """
    mi = initial_mass
    if mi is None:
        mi = weak.NEUTRON_MASS if spec.target.neutron else weak.PROTON_MASS
    mf = final_mass
    if mf is None:
        mf = weak.PROTON_MASS if spec.target.neutron else weak.NEUTRON_MASS
    ml = weak.LEPTON_MASSES[abs(spec.probe_pdg)] if lepton_mass is None else lepton_mass
    if spec.binding_mode == 'OnShell':
        return ForwardBoundary(jnp.asarray(0.), jnp.asarray(0.), jnp.asarray(pmax),
                               jnp.asarray(False), jnp.asarray(True), jnp.asarray(False))
    if spec.binding_mode not in ('UseNuclearModel', 'UseGroundStateRemnant', 'ValenciaStyleQValue'):
        return ForwardBoundary(jnp.asarray(0.), jnp.asarray(0.), jnp.asarray(pmax),
                               jnp.asarray(False), jnp.asarray(False), jnp.asarray(False))

    mass_gap = (mi - mf) * (mi + mf)
    pauli = initial.pauli_kf if spec.do_pauli else jnp.asarray(0.)
    recoil_floor = jnp.sqrt(mf * mf + pauli * pauli)
    join = com._positive_sqrt(mf * mf + pauli * pauli - mi * mi)
    cap = jnp.asarray(pmax)
    if radial_spec.momentum_dependent and radial_spec.force_positive:
        positive_endpoint = nuclear.positive_removal_cap(initial.kf_initial, mi, removal_offset)
        cap = jnp.minimum(cap, positive_endpoint)
    end_of_pauli = jnp.minimum(join, cap)

    def bound(momentum):
        er = nuclear.local_removal_energy(momentum, initial.kf_initial, mi, removal_offset,
            momentum_dependent=radial_spec.momentum_dependent)
        state = initial._replace(momentum=jnp.array([momentum, 0., 0.]), removal=er)
        return com.bind(state, spec, mi)

    def residual(momentum):
        recoil_energy = jnp.maximum(jnp.sqrt(mi * mi + momentum * momentum), recoil_floor)
        recoil_p = com._positive_sqrt((recoil_energy - mf) * (recoil_energy + mf))
        lepton_energy = jnp.sqrt(ml * ml + (energy + momentum - recoil_p)**2)
        return energy + bound(momentum).energy - recoil_energy - lepton_energy

    # For UseNuclearModel, dEb/dp is at most p/sqrt(mi²+p²) for any
    # positive remnant mass. The ground-state remnant makes it nonpositive.
    # On regular Valencia support Eb=Eon-Q+Q_LFG, attaining this upper
    # bound exactly. Require Ef=C-Eon>p throughout [0,cap], so the native
    # max(0,Ef²-p²) remnant clamp cannot introduce another binding branch.
    regular_binding=jnp.asarray(True)
    if spec.binding_mode=='ValenciaStyleQValue':
        average=(weak.PROTON_MASS+weak.NEUTRON_MASS)/2
        q_lfg=jnp.hypot(average,initial.kf_final)-jnp.hypot(average,initial.kf_initial)
        c=initial.isobar_mass-q_lfg
        regular_binding=c-jnp.hypot(mi,cap)>cap
    # Subtracting the q0 recoil and lepton slopes is then strictly decreasing
    # when mi>mf and E>sqrt(mi²-mf²). The Pauli part has constant recoil and
    # the lepton slope is minimized at p=0.
    pauli_lepton_min = energy - pauli
    pauli_slope = pauli_lepton_min / jnp.sqrt(ml * ml + pauli_lepton_min**2)
    pauli_ok = (end_of_pauli <= 0) | ((pauli_lepton_min > 0) &
        (end_of_pauli / jnp.sqrt(mi * mi + end_of_pauli**2) < pauli_slope))
    zero = jnp.zeros_like(cap)
    endpoint_residuals = jnp.array([residual(zero), residual(cap)])
    # On regular Valencia support the difference between bound and on-shell
    # hit energies is constant in p. For a negative mass gap, the forward
    # lepton momentum decreases throughout the non-Pauli interval, so its
    # residual increases. A negative cap residual proves that this interval
    # contains no zero. The existing decreasing Pauli interval then owns
    # the only possible contact.
    negative_valencia = (spec.binding_mode == 'ValenciaStyleQValue' and radial_spec.force_positive)
    absent_q0_root = negative_valencia & (mass_gap < 0) & (energy > 0) & (endpoint_residuals[1] < 0)
    q0_ok = ((join >= cap) | ((mass_gap > 0) & (energy > com._positive_sqrt(mass_gap)))
             | absent_q0_root)
    certified = ((cap > 0) & (ml > 0) & pauli_ok & q0_ok & regular_binding &
        bound(zero).valid & bound(cap).valid & jnp.all(jnp.isfinite(endpoint_residuals)))
    has_root = certified & (endpoint_residuals[0] > 0) & (endpoint_residuals[1] < 0)

    def solve_root():
        def solve(function, initial_guess):
            def step(_, limits):
                lo, hi = limits
                mid = (lo + hi) / 2
                positive = function(mid) > 0
                return jnp.where(positive, mid, lo), jnp.where(positive, hi, mid)
            lo, hi = jax.lax.fori_loop(0, 56, step, (zero, cap))
            return (lo + hi) / 2

        return jax.lax.custom_root(residual, cap / 2, solve, lambda f, y: y / f(jnp.ones_like(y)))

    root = jax.lax.cond(has_root, solve_root, lambda: join)
    degenerate = ((endpoint_residuals[0] == 0) | (endpoint_residuals[1] == 0) |
                  (has_root & (join > 0) & (residual(join) == 0)))
    return ForwardBoundary(root, join, cap, has_root, certified, degenerate)

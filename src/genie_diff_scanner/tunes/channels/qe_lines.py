"""Elastic lines of a lepton scattered by a nucleon at rest, for spectrum bins.

Neutral-current elastic scattering on a nucleon at rest (the state GENIE's
total is integrated at) fixes the outgoing neutrino's energy by its angle:
E' = E - Q2 / (2 M) and cos = 1 - Q2 / (2 E E'). There is no point density in
(E', cos); a bin holds the part of d sigma/d Q2 whose Q2 lies in both the bin's
E' range and its cos range (docs/SPECTRA.md).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from ...core.contracts import Status
from ...models import free_weak, mec_empirical_nc, nuclear_general
from ...models.qel_susav2_integrals import _ordered_edges


def massless_window(energy, mass, e_edges, c_edges):
    """Q2 interval (lower, upper), shape (n_E', n_cos), of each bin on the elastic line of a
    massless lepton and a nucleon of mass ``mass`` at rest. Empty where upper <= lower."""
    by_energy = 2 * mass * (energy - e_edges)                               # falls as E' rises
    line = energy / (1 + energy * (1 - jnp.clip(c_edges, -1.0, 1.0)) / mass)
    by_cosine = 2 * mass * (energy - line)                                  # falls as cos rises
    lower = jnp.maximum(by_energy[1:, None], by_cosine[None, 1:])
    upper = jnp.minimum(by_energy[:-1, None], by_cosine[None, :-1])
    return lower, upper


def massive_window(energy, initial_mass, final_mass, lepton_mass, e_edges, c_edges):
    """(lower, upper, defined): the Q2 interval, shape (n_E', n_cos), of each bin on the quasi-elastic
    line of a lepton of mass ``lepton_mass`` from a nucleon of mass ``initial_mass`` at rest that
    becomes one of mass ``final_mass``. Empty where upper <= lower.

    Q2 is affine in the cosine of the lepton in the centre of mass, and the lab energy
    E' = E - (Q2 + M_f^2 - M_i^2) / (2 M_i) falls with Q2. The lab cosine rises with the
    centre-of-mass one as long as the lepton is faster there than the centre of mass itself;
    within about 1 MeV of threshold it is not, a bin is then not one Q2 interval, and
    ``defined`` is False.
    """
    by_energy = 2 * initial_mass * (energy - e_edges) + initial_mass**2 - final_mass**2       # falls as E' rises
    s = initial_mass**2 + 2 * initial_mass * energy
    root = jnp.sqrt(s)
    estar = (s - final_mass**2 + lepton_mass**2) / (2 * root)
    pstar = jnp.sqrt(jnp.maximum(estar**2 - lepton_mass**2, 0.0))
    beta, gamma = energy / (energy + initial_mass), (energy + initial_mass) / root
    defined = pstar > beta * estar

    def lab_cosine(t):
        along = gamma * (pstar * t + beta * estar)
        total = jnp.sqrt(jnp.maximum((gamma * (estar + beta * pstar * t)) ** 2 - lepton_mass**2, 1e-300))
        return along / total

    wanted = jnp.clip(c_edges, -1.0, 1.0)
    low, high = jnp.full(wanted.shape, -1.0), jnp.full(wanted.shape, 1.0)
    for _ in range(60):                                                  # lab_cosine rises with t
        middle = (low + high) / 2
        below = lab_cosine(middle) < wanted
        low, high = jnp.where(below, middle, low), jnp.where(below, high, middle)
    t = jnp.where(wanted >= 1.0, 1.0, jnp.where(wanted <= lab_cosine(-1.0), -1.0, (low + high) / 2))
    by_cosine = 2 * energy * initial_mass / root * (estar - pstar * t) - lepton_mass**2        # falls as cos rises
    lower = jnp.maximum(by_energy[1:, None], by_cosine[None, 1:])
    upper = jnp.minimum(by_energy[:-1, None], by_cosine[None, :-1])
    return lower, upper, defined


def ahrens_local_between(parameters, energy, rule, lower, upper, *, target, probe_pdg, hit_pdg, radius, mass, hbarc,
                         gf=free_weak.FERMI_CONSTANT):
    """models.mec_empirical_nc.ahrens_local_total restricted to lower <= Q2 <= upper: the same
    panels (Fermi-suppression joins, dipole scales) inside the window. GeV^-2."""
    species = mec_empirical_nc._target(target, hit_pdg)
    low, high, above = free_weak.weak_q2_limits(energy, mass, mass, 0.)
    low, high = jnp.maximum(low, lower), jnp.minimum(high, upper)
    is_open = above & (high > low)
    low, high = jnp.where(is_open, low, 0.1), jnp.where(is_open, high, 0.2)
    kf = nuclear_general.local_fermi_momentum(radius, species, hbarc=hbarc)
    pmax = .5
    momenta = jnp.array([kf, pmax - kf, pmax + kf, 2 * kf])
    joins = 2 * momenta * momenta / (jnp.sqrt(1 + (momenta / mass) ** 2) + 1)
    joins = jnp.where(momenta >= 0, joins, low)
    cuts = jnp.concatenate((joins, jnp.array([parameters['QEL-Ma'] ** 2, parameters['QEL-Mv'] ** 2])))
    cuts = jnp.where(cuts <= low, low, jnp.where(cuts >= high, high, cuts))
    edges = _ordered_edges(jnp.concatenate((jnp.array([low, high]), cuts)))
    logwidth = jnp.log(edges[1:] / edges[:-1])
    nodes = edges[:-1, None] * jnp.exp(logwidth[:, None] * rule.nodes)
    weights = logwidth[:, None] * rule.weights * nodes

    def point(q):
        return mec_empirical_nc.ahrens_local_density(parameters, energy, q, target=target, probe_pdg=probe_pdg,
                                                     hit_pdg=hit_pdg, radius=radius, mass=mass, hbarc=hbarc, gf=gf)

    results = jax.vmap(point)(nodes.ravel())
    active = (weights.ravel() > 0) & (results.value_status <= Status.PHYSICAL_ZERO)
    return jnp.where(is_open, jnp.sum(jnp.where(active, weights.ravel() * results.value, 0.)), 0.0)

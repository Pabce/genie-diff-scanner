"""GENIE's event convention for a channel whose kinematics are sampled with the nuclear state held fixed.

GENIE selects an interaction i (a resonance on a hit nucleon, a hit quark of a
hit nucleon) with the probability of its spline, sigma_i(E), moves the struck
nucleon, and then samples W and Q2 from that interaction's cross section for
this one nuclear state (RESKinematicsGenerator, DISKinematicsGenerator: an
accept-reject loop over the state's own W, Q2 limits). Every state therefore
gives one event whatever its cross section, and the lepton spectrum of GENIE's
events is

    S_event(E', cos) = sum_i sigma_i(E) < f_i,state(E', cos) / sigma_i,state >_states

where f_i,state is the lab density of one state (models.inelastic_fold) and
sigma_i,state its integral over the lepton plane, which is the integral of the
free-nucleon d2sigma_i/dW dQ2 over the state's W, Q2 limits. The raw state
average of models.inelastic_fold is < f_i,state > instead: there a state
counts by its cross section.

sigma_i,state depends on the state only through the beam energy in the
nucleon's rest frame and the off-shell nucleon mass. It is tabulated on a grid
of the two, rebuilt from the parameters on every call (nothing is frozen), and
interpolated: in the largest W the state reaches, where it behaves like a power
at threshold, and in the mass. A state without phase space gives no event and
counts as zero (GENIE then starts the whole event again, interaction included).
GENIE's rejection bound (a cached maximum times a safety factor) and its cap of
1000 tries per state are not reproduced.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import inelastic_fold
from ..numerics.moving_boundary import gauss_legendre

X_NODES, M_NODES = 64, 4          # table nodes in the largest W above the floor (quadratic spacing) and in the mass
# The table of a weak RES or DIS fold with the grouped rule (accuracy 1e-2): against 64 nodes, numu on C12, G18_10a,
# the realistic case's 192 lepton points at 0.8, 1.5, 3 and 5 GeV: RES within 6.2e-5 and DIS within 6.7e-6 of the
# peak, a call 0.5 s shorter (docs/OBSERVABLES.md).
X_NODES_GROUPED = 32
W_ORDER, Q2_ORDER, Q2_PANELS = 8, 10, 3    # Gauss-Legendre nodes per W panel, per log-Q2 panel, and log-Q2 panels


class Limits(NamedTuple):
    """GENIE's W, Q2 limits for a nucleon of off-shell mass m probed at the rest-frame energy E*."""
    w_top: object           # (E*, m) -> the largest W
    energy_at: object       # (largest W, m) -> E*, the inverse
    q2_range: object        # (E*, m, W) -> (smallest, largest) Q2
    w_end: object           # (E*, m) -> the largest W that still has a Q2 range above the floor, below w_top


class Table(NamedTuple):
    """log sigma_i,state on the grid: mass nodes (uniform) by nodes x_k = span (k / N)^2 of W_top - W_floor, k = 1 .. N."""
    values: object          # (masses, N, components), log of the integral (of 1e-300 where it is zero)
    positive: object        # (masses, N, components), False where the integral is zero
    mass_low: object
    mass_step: object
    span: object


def weak_limits(lepton_mass, q2_floor):
    """kinematics::InelWLim and InelQ2Lim_W for a massless probe and an outgoing lepton of mass ``lepton_mass``."""
    def w_top(er, m):
        return jnp.sqrt(jnp.maximum(m * m + 2 * m * er, 1e-30)) - lepton_mass - 1e-6

    def energy_at(top, m):
        return ((top + lepton_mass + 1e-6) ** 2 - m * m) / (2 * m)

    def q2_range(er, m, w):
        s = m * m + 2 * m * er
        a, b = m * er / s, s + lepton_mass**2 - w * w
        root = jnp.sqrt(jnp.maximum(b * b - 4 * s * lepton_mass**2, 0.0))
        return jnp.maximum(q2_floor, a * (b - root) - lepton_mass**2), a * (b + root) - lepton_mass**2

    def w_end(er, m):
        # the largest Q2 at W is a (b + sqrt(b^2 - 4 s m_l^2)) - m_l^2 with b = s + m_l^2 - W^2: above the floor for b >= b_min
        s = m * m + 2 * m * er
        reach = (q2_floor + lepton_mass**2) * s / (m * er)
        least = 2 * jnp.sqrt(s) * lepton_mass                       # b at the kinematic end of W, where the root vanishes
        b_min = jnp.where(reach > least, (reach * reach + least * least) / (2 * reach), least)
        return jnp.sqrt(jnp.maximum(s + lepton_mass**2 - b_min, 1e-30))

    return Limits(w_top, energy_at, q2_range, w_end)


def em_limits(lepton_mass, q2_floor):
    """The same for a charged lepton as GENIE has it: the lepton mass enters s, and the incoming
    centre-of-mass momentum is taken as (s - m^2 - m_l^2) / (2 sqrt(s))."""
    def w_top(er, m):
        return jnp.sqrt(jnp.maximum(m * m + 2 * m * er + lepton_mass**2, 1e-30)) - lepton_mass - 1e-6

    def energy_at(top, m):
        return ((top + lepton_mass + 1e-6) ** 2 - m * m - lepton_mass**2) / (2 * m)

    def q2_range(er, m, w):
        s = m * m + 2 * m * er + lepton_mass**2
        root = jnp.sqrt(s)
        incoming = (s - m * m - lepton_mass**2) / (2 * root)
        outgoing = (s + lepton_mass**2 - w * w) / (2 * root)
        momentum = jnp.sqrt(jnp.maximum(outgoing * outgoing - lepton_mass**2, 0.0))
        return (jnp.maximum(q2_floor, 2 * incoming * (outgoing - momentum) - lepton_mass**2),
                2 * incoming * (outgoing + momentum) - lepton_mass**2)

    def w_end(er, m):
        # the largest Q2 at W is 2 k (E' + p') - m_l^2 in the centre of mass: above the floor for E' + p' >= reach
        s = m * m + 2 * m * er + lepton_mass**2
        root = jnp.sqrt(s)
        incoming = (s - m * m - lepton_mass**2) / (2 * root)
        reach = (q2_floor + lepton_mass**2) / (2 * incoming)
        # E' + p' = reach has a solution only above the lepton mass; below it every W has the range
        outgoing = jnp.where(reach > lepton_mass, (reach * reach + lepton_mass**2) / (2 * reach), lepton_mass)
        return jnp.sqrt(jnp.maximum(s + lepton_mass**2 - 2 * root * outgoing, 1e-30))

    return Limits(w_top, energy_at, q2_range, w_end)


def w_edges(kernel, m, q2=1.0):
    """The W values of the kernel's boundaries for a nucleon of mass m (at a typical Q2, for one that depends on it)."""
    coefficients = kernel.boundaries(jnp.asarray(q2))
    if callable(coefficients):
        squares = coefficients(m)
    else:
        a, b, d = coefficients
        squares = a * m * m + b * m + d
    return jnp.sqrt(jnp.maximum(squares, 1e-30))


def state_totals(components, kernel, limits, er, m, edges=None, q2_edges=()):
    """Integral of each component d2sigma_i/dW dQ2 over the event's W, Q2 region for one nuclear state,
    the region the fold itself allows (kernel.minimum_energy). Gauss-Legendre in W between the edges, in
    log Q2 between GENIE's limits (Q2_PANELS equal panels, cut again at ``q2_edges``)."""
    w_rule, q_rule = gauss_legendre(W_ORDER), gauss_legendre(Q2_ORDER)
    panels = Q2_PANELS
    q2_marks = jnp.log(jnp.asarray(q2_edges, jnp.float64).reshape(-1))
    floor = kernel.w_floor
    # The W integral ends where the Q2 range closes on its floor, a little below the kinematic end (8 MeV for an
    # electron with Q2 above 0.02 GeV^2). Beyond it the integrand is zero: a panel reaching into that zone would
    # put a kink inside itself, and an upper cut (Wcut, a cap) lying there would get a slope it does not have.
    top = jnp.minimum(limits.w_top(er, m), limits.w_end(er, m))
    is_open = top > floor
    top = jnp.where(is_open, top, floor + 0.5)
    roots = w_edges(kernel, m) if edges is None else edges
    marks = jnp.sort(jnp.clip(jnp.concatenate([jnp.stack([jnp.asarray(floor, jnp.float64), top]), roots]), floor, top))
    widths = jnp.diff(marks)
    w = (marks[:-1, None] + widths[:, None] * w_rule.nodes).ravel()
    w_weights = (widths[:, None] * w_rule.weights).ravel()

    def at_w(w_value):
        low, high = limits.q2_range(er, m, w_value)
        open_q = high > low
        a = jnp.log(jnp.where(open_q, low, 1.0))
        b = jnp.log(jnp.where(open_q, high, 2.0))
        marks_q = jnp.sort(jnp.clip(jnp.concatenate([a + (b - a) * jnp.linspace(0.0, 1.0, panels + 1), q2_marks]), a, b))
        q2 = jnp.exp(marks_q[:-1, None] + jnp.diff(marks_q)[:, None] * q_rule.nodes).ravel()
        q_weights = (jnp.diff(marks_q)[:, None] * q_rule.weights).ravel() * q2

        def at_q2(q):
            inside = er > kernel.minimum_energy(m, w_value, q)[0]
            return jnp.where(inside, components(er, m, w_value, q), 0.0)

        return jnp.where(open_q, q_weights @ jax.vmap(at_q2)(q2), 0.0)

    values = jax.vmap(at_w)(w)
    return jnp.where(is_open, w_weights @ values, 0.0)


def mass_range(species, samples=65):
    """(smallest, largest) off-shell mass of the struck nucleon over the momenta of a species."""
    def one(local):
        momentum = jnp.linspace(0.0, local.top, samples)
        energy = inelastic_fold.bound_energy(local, momentum)
        return jnp.sqrt(jnp.maximum(energy * energy - momentum * momentum, 1e-30)), energy

    if isinstance(species, inelastic_fold.Shells):
        mass, energy = jax.vmap(one)(species.local)
        top = jnp.max(species.local.top)
    else:
        mass, energy = one(species)
        top = species.top
    return float(jnp.min(mass)), float(jnp.max(mass)), float(jnp.max(energy)), float(top)


def table(components, kernel, limits, lab_energy, incident_mass, bounds, edges=None, q2_edges=(), count=None):
    """sigma_i,state on the grid that covers every state of a species at this beam energy.

    ``bounds`` is mass_range(species). The grid ends at the largest W any state reaches; ``count`` W nodes
    (X_NODES by default)."""
    count, masses = count or X_NODES, M_NODES
    mass_low, mass_high, energy_high, momentum_high = bounds
    if mass_high - mass_low < 1e-9:
        masses = 1
    step = (mass_high - mass_low) / max(masses - 1, 1)
    m = mass_low + step * jnp.arange(masses)
    beam = jnp.sqrt(jnp.maximum(lab_energy**2 - incident_mass**2, 0.0))
    highest = (energy_high * lab_energy + momentum_high * beam) / mass_low
    span = jnp.maximum(jnp.max(limits.w_top(highest, m)) - kernel.w_floor, 1e-3) * 1.001
    x = span * (jnp.arange(1, count + 1) / count) ** 2
    grid_m, grid_x = jnp.meshgrid(m, x, indexing="ij")

    def entry(item):
        mass, top = item
        return state_totals(components, kernel, limits, limits.energy_at(kernel.w_floor + top, mass), mass,
                            None if edges is None else edges(mass), q2_edges)

    values = jax.lax.map(entry, (grid_m.ravel(), grid_x.ravel()), batch_size=4)
    values = values.reshape(masses, count, -1)
    positive = values > 0
    return Table(jnp.log(jnp.where(positive, values, 1e-300)), positive, jnp.asarray(mass_low), jnp.asarray(step), span)


def _cubic(s):
    """Weights of the four nodes -1, 0, 1, 2 of the cubic through them, at s."""
    return jnp.stack([-s * (s - 1) * (s - 2) / 6, (s + 1) * (s - 1) * (s - 2) / 2,
                      -(s + 1) * s * (s - 2) / 2, (s + 1) * s * (s - 1) / 6])


def at_mass(tab, m):
    """The table's row for a nucleon of mass ``m``: the cubic through four mass nodes of the logarithms, and
    where all four are positive. It depends on the nucleon's momentum only, not on the lepton or the direction."""
    masses = tab.values.shape[0]
    if masses < 4:
        return tab.values[0], tab.positive[0]
    u = (m - tab.mass_low) / tab.mass_step
    j = jnp.clip(jnp.floor(u).astype(int), 1, masses - 3)
    rows = j - 1 + jnp.arange(4)
    return jnp.einsum("r,rkn->kn", _cubic(u - j), tab.values[rows]), jnp.all(tab.positive[rows], axis=0)


def lookup(tab, top, m):
    """sigma_i,state of each component for a state that reaches W_floor + ``top`` with the mass ``m``:
    zero without phase space; otherwise the cubic through the table's logarithms (nearest node next to a zero)."""
    values, positive = at_mass(tab, m)
    count = values.shape[0]
    t = count * jnp.sqrt(jnp.clip(top / tab.span, 0.0, 1.0))             # node k sits at t = k
    t = jnp.maximum(t, 1.0)
    i = jnp.clip(jnp.floor(t).astype(int), 2, count - 2)                 # nodes i-1 .. i+2 of k = 1 .. N
    columns = i - 2 + jnp.arange(4)                                      # array positions of the four nodes
    smooth = jnp.exp(_cubic(t - i) @ values[columns])
    column = jnp.clip(jnp.round(t).astype(int), 1, count) - 1
    nearest = jnp.where(positive[column], jnp.exp(values[column]), 0.0)
    return jnp.where(top > 0, jnp.where(jnp.all(positive[columns], axis=0), smooth, nearest), 0.0)


def kernel(raw, components, limits, tab, rates):
    """The fold kernel of the event convention: every interaction's density divided by its own integral
    over the state's W, Q2 limits and multiplied by its spline, ``rates``."""
    def density(er, m, w, q2):
        sigma = lookup(tab, limits.w_top(er, m) - raw.w_floor, m)
        # The fold also evaluates a density outside the state's limits, where it carries no weight; the
        # quotient must stay finite there (sigma of a state near threshold is as small as one likes).
        live = (sigma > 0) & (er > raw.minimum_energy(m, w, q2)[0])
        weights = jnp.where(live, rates / jnp.where(live, sigma, 1.0), 0.0)
        return jnp.dot(weights, components(er, m, w, q2))

    return raw._replace(densities=(density,))

"""Lepton point spectrum of an inelastic channel on a nucleus: a free-nucleon
d2sigma/dW dQ2 folded over GENIE's nuclear state.

GENIE's event chain for resonance production and deep inelastic scattering
first moves the struck nucleon (FermiMover: a momentum from the local Fermi
gas at the vertex radius, energy E_N = M_A - sqrt(p^2 + M_rem^2) with M_rem
the mass of the nucleus that is left) and then samples W and Q2 in the
nucleon's rest frame, inside the event's W, Q2 limits. At a lab point
(E', cos) of the outgoing lepton each nuclear state fixes W, so the spectrum is

    d2sigma/dE' dcos = count * < 2 m p*_in p'_lab / W * d2sigma/dW dQ2 (E*, m, W, Q2) >_states

with m the off-shell nucleon mass, E* and p*_in the beam energy and momentum
in the nucleon's rest frame, p'_lab the outgoing momentum in the lab, and the
average taken over the nuclear states, a state outside the event limits
counting as zero. It is the raw state average: nothing is renormalised.

This module knows nothing of the current. The caller supplies

  densities       one function f(E*, m, W, Q2) per component, the free-nucleon
                  d2sigma/dW dQ2 as the model evaluates it for a nucleon of
                  off-shell mass m probed at rest-frame energy E*,
  minimum_energy  g(m, W, Q2) -> one E* per component, the smallest rest-frame
                  energy at which the event's W, Q2 limits admit the point
                  (the limits, inverted),
  boundaries      h(Q2) -> (a, b, d): the W values a m^2 + b m + d = W^2 where a
                  density has a kink or a jump (thresholds, cuts, table knots);
                  or h(Q2) -> a function s(m) -> W^2 of every such surface,
                  for one that is not a polynomial in m,
  the W floor and Q2 floor of the event limits, and the lepton masses.

The nuclear state is integrated as observables.inelastic_c12 does for carbon
(the 2026-10-29 prototype, which this reproduces): the native momentum
histogram bin by bin, split where a W boundary enters or leaves the reachable
range; the direction of the nucleon by W as polar variable and an azimuth
whose allowed interval follows from minimum_energy.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import erf

from . import nuclear_general, nuclear_radial
from ..numerics.moving_boundary import gauss_legendre

HBARC = 0.1973269804
NBINS = 1000          # GENIE's histogram: int(1000 * LFG-MomentumMax) bins up to LFG-MomentumMax = 1 GeV
PMAX = 1.0


class Species(NamedTuple):
    """The struck nucleons of one kind in a nucleus."""
    count: object           # how many
    target_mass: object     # M_A, GeV
    remnant_mass: object    # mass of the nucleus left when one of them is removed
    weights: object         # probability of each native momentum bin i = 1 .. NBINS-2 (edges i/NBINS)
    atom: object            # probability of an empty local histogram: the state p = 0
    top: object             # upper end of the momentum range searched, GeV


class LocalSpecies(NamedTuple):
    """The struck nucleons of one kind at one vertex radius, for a nuclear model whose momentum
    distribution or binding depends on the radius: GENIE's local Fermi gas with a correlated
    tail, a momentum-dependent removal energy and the rejection of negative removal energies."""
    count: object           # how many in the nucleus
    target_mass: object     # M_A, GeV
    remnant_mass: object    # mass of the nucleus left when one of them is removed
    nucleon_mass: object    # PDG mass of the struck nucleon
    weights: object         # probability density / NBINS of each native momentum bin i = 0 .. NBINS-1 below `cap`
    cap: object             # accepted momenta end here, anywhere inside a bin
    atom: object            # 1 where the local histogram is empty (the state p = 0), else 0
    top: object             # upper end of the momentum range searched, GeV
    offset: object          # removal energy, or its value at the Fermi surface if it depends on the momentum
    fermi_energy: object    # sqrt(M^2 + kF^2) at this radius
    dependent: object       # 1: removal energy offset + T_F - T(p) (LFG-MomentumDependentErmv); 0: the offset
    by_removal: object      # 1: E_N = M - E_removal - p^2 / (2 (M_A - M)); 0: the remnant on its mass shell


class OnShell(NamedTuple):
    """A struck system that GENIE keeps on its mass shell: the two-nucleon cluster of the
    empirical MEC model, whose momentum is the sum of two nucleon momenta."""
    count: object           # how many (1 for a cluster: the rate is not per cluster)
    mass: object            # its mass, GeV
    weights: object         # probability of each momentum bin i = 1 .. NBINS-2 (edges i/NBINS)
    atom: object            # probability of the state p = 0 (the bin below 1/NBINS)
    top: object             # upper end of the momentum range searched, GeV


class Shells(NamedTuple):
    """One kind of struck nucleon as a sum over vertex radii: the probability of each radius
    and the LocalSpecies there (every field with a leading radius axis)."""
    probability: object
    local: object


def recount(species, count):
    """The species with another multiplicity (a model that counts the nucleons itself takes 1)."""
    if isinstance(species, Shells):
        return species._replace(local=species.local._replace(count=jnp.zeros_like(species.local.count) + count))
    return species._replace(count=jnp.asarray(count, jnp.float64))


class Lab(NamedTuple):
    """Lepton kinematics in the lab."""
    energy: object
    eprime: object          # total energy of the outgoing lepton
    cosine: object
    incident_mass: object
    final_mass: object


class Kernel(NamedTuple):
    """The free-nucleon model, as described in the module docstring."""
    densities: tuple
    minimum_energy: object
    boundaries: object
    w_floor: object
    q2_floor: object


class Rules(NamedTuple):
    momentum: object
    w: object
    phi: object


class Grouped(NamedTuple):
    """A fold on fixed momentum nodes, for many lepton points at a modest accuracy. One node stands for
    ``bins`` native 1 MeV bins of the momentum histogram: it sits at their centroid and carries their weight.
    For each node only the W panels its nucleons can reach are integrated, at most ``panels`` of them; a
    node that reaches more makes the result NaN (ask for more panels). No momentum panel is cut where a W
    boundary enters the reach, as the full rule does."""
    bins: int
    panels: int
    w: object
    phi: object


def rules(momentum=2, w=6, phi=6, panels=None):
    """Gauss-Legendre nodes per momentum panel, per W panel and in azimuth (one node: the midpoint).
    With ``panels`` the rule is Grouped, and ``momentum`` its number of native bins per node."""
    midpoint = type(gauss_legendre(2))(jnp.asarray([0.5]), jnp.asarray([1.0]))
    make = lambda n: midpoint if n == 1 else gauss_legendre(n)
    if panels is not None:
        return Grouped(int(momentum), int(panels), make(w), make(phi))
    return Rules(make(momentum), make(w), make(phi))


def orders_for(accuracy, coarse=None):
    """Nodes per momentum panel, per W panel and in azimuth of a fold asked for the relative ``accuracy``.

    ``coarse`` is a channel's own rule for accuracy >= 1e-2, where it has checked one against the finest
    (the electron folds, on the Sealock C12 points: docs/OBSERVABLES.md); without it 1e-2 is served as 1e-3."""
    if coarse is not None and accuracy >= 1e-2:
        return coarse
    return (2, 6, 6) if accuracy >= 1e-3 else (4, 10, 8)


# The grouped rule of weak RES and DIS at 1e-2: 16 native 1 MeV bins per momentum node, 4 W nodes per panel, 4 in
# azimuth. Against the full rule (numu on C12, G18_10a, event convention, 30 lepton points at 0.8, 1.5, 3 and 5 GeV)
# RES within 2.1e-4 and DIS within 5.9e-4 of the peak; (4, 4, 4), the electron folds' rule, gave 3.1e-5 and 3.9e-4
# at twice the cost of a lepton point (docs/OBSERVABLES.md).
WEAK_GROUPED = (16, 4, 4)


def weak_rule(accuracy, shells, panels=32):
    """The fold rule of a weak RES or DIS spectrum. At accuracy 1e-2 a radius-averaged state takes the grouped
    fold (WEAK_GROUPED with a window of ``panels`` W panels: 64 for RES, whose poles and caps are W edges, 32 for
    DIS; the event convention's state table then has event_fold.X_NODES_GROUPED W nodes; checked against the full
    rules on neutrino kinematics, docs/OBSERVABLES.md); a state summed over vertex radii, or a finer accuracy, the
    full rule as before."""
    if accuracy >= 1e-2 and not shells:
        return rules(*WEAK_GROUPED, panels)
    return rules(*((1 if shells else 2, 6, 6) if accuracy >= 1e-3 else (2 if shells else 4, 10, 8)))


POINT_BATCH = 1          # lepton points a folded spectrum evaluates together (read when a spectrum is compiled)


def map_points(function, eprime, cosine):
    """function(E', cos) at each lepton point of two arrays of one length: one after another, or POINT_BATCH
    at a time. A batch runs the fold's branches for all its points (both sides of every condition) and needs
    the memory of that many folds; it pays where many points are evaluated per call."""
    return jax.lax.map(lambda x: function(x[0], x[1]), (eprime, cosine), batch_size=POINT_BATCH if POINT_BATCH > 1 else None)


def tie_to_moving(helpers, moving, tolerance=1e-12):
    """W edges that only help the quadrature, with each one that lies on a
    parameter-dependent edge of ``moving`` replaced by that edge.

    A fixed edge exactly on a moving one leaves a panel of zero width whose
    nodes sit on the discontinuity, and the derivative with respect to the
    moving edge then takes the density from one side on both of its faces: all
    of a boundary term can cancel (d/dWcut with Wcut on a resonance pole,
    d/dMaxNWidth with a Breit-Wigner cap on another resonance's pole). Two
    edges that move together leave no such panel.
    """
    gap = jnp.abs(helpers[:, None] - moving[None, :])
    return jnp.where(jnp.min(gap, axis=1) <= tolerance, moving[jnp.argmin(gap, axis=1)], helpers)


# ---------------------------------------------------------------- nuclear state

def _mho_mass(radius, size, shape):
    """Integral of r^2 (1 + shape (r/size)^2) exp(-(r/size)^2) dr from 0, up to a constant factor."""
    t = radius / size
    i2 = jnp.sqrt(jnp.pi) / 4 * erf(t) - t * jnp.exp(-t * t) / 2
    i4 = 1.5 * i2 - t**3 * jnp.exp(-t * t) / 2
    return i2 + shape * i4


def _woods_saxon_mass(radius, size, skin, order=64):
    """Integral of r^2 / (1 + exp((r - size)/skin)) dr from 0, by Gauss-Legendre on each side of r = size."""
    rule = gauss_legendre(order)
    radius = jnp.asarray(radius)
    middle = jnp.minimum(radius, size)

    def piece(lower, upper):
        r = lower[..., None] + (upper - lower)[..., None] * rule.nodes
        return (upper - lower) * jnp.sum(rule.weights * r * r * jax.nn.sigmoid((size - r) / skin), axis=-1)

    return piece(jnp.zeros_like(radius), middle) + piece(middle, radius)


def local_fgm_species(a, z, neutron, target_mass, remnant_mass, *, r0=1.4, hbarc=HBARC):
    """Species of a nucleus as GENIE's LocalFGM and VertexGenerator see it.

    The vertex radius follows r^2 rho(r) up to 3 r0 A^(1/3). At a radius the
    local Fermi momentum of the species is kF = (3 pi^2 count rho)^(1/3), and
    GENIE fills a histogram of NBINS bins at the momenta i PMAX/(NBINS-1) below
    kF with weight p^2: a momentum is uniform inside a bin, not a p^2 law. The
    density is GENIE's own (modified harmonic oscillator up to A = 20,
    Woods-Saxon above, with its hard-coded sizes).
    """
    target = nuclear_general.Target(a, z, neutron)
    kind, (size, shape) = nuclear_general.density_parameters(target)
    rmax = 3 * r0 * a ** (1 / 3)
    i = jnp.arange(1, NBINS - 1, dtype=jnp.float64)
    inner, outer = nuclear_radial.fermi_crossings(i * PMAX / (NBINS - 1), target, rmax, hbarc=hbarc)
    mass = (lambda r: _woods_saxon_mass(r, size, shape)) if kind == "woods_saxon" else (lambda r: _mho_mass(r, size, shape))
    # Probability that the local Fermi momentum exceeds each fill momentum.
    survival = (mass(outer) - mass(inner)) / mass(jnp.asarray(rmax))
    shells = survival - jnp.concatenate([survival[1:], jnp.zeros(1)])
    sums = i * (i + 1) * (2 * i + 1) / 6
    suffix = jnp.cumsum((shells / sums)[::-1])[::-1]
    peak = size * (max(0.0, 1 - 1 / shape) ** 0.5 if kind != "woods_saxon" and shape > 0 else 0.0)
    top = nuclear_general.local_fermi_momentum(peak, target, hbarc=hbarc) + 0.002
    return Species(jnp.asarray(float(target.count)), jnp.asarray(target_mass, jnp.float64),
                   jnp.asarray(remnant_mass, jnp.float64), i * i * suffix, 1 - survival[0], top)


def bound_energy(species, momentum):
    """FermiMover's energy of the struck nucleon: the remnant is on its mass shell, or, with a
    momentum-dependent removal energy, E_N = M - E_removal - p^2 / (2 (M_A - M)). A system
    kept on its mass shell has sqrt(M^2 + p^2)."""
    if isinstance(species, OnShell):
        return jnp.sqrt(species.mass * species.mass + momentum * momentum)
    shell = species.target_mass - jnp.sqrt(species.remnant_mass * species.remnant_mass + momentum * momentum)
    if not isinstance(species, LocalSpecies):
        return shell
    mass = species.nucleon_mass
    removal = species.offset + species.dependent * (species.fermi_energy - jnp.sqrt(mass * mass + momentum * momentum))
    moved = mass - removal - momentum * momentum / (2 * (species.target_mass - mass))
    return jnp.where(species.by_removal > 0, moved, shell)


def lab_kinematics(lab):
    """(incident momentum, outgoing momentum, q0, |q|, Q2, q vector) in the lab."""
    ki = jnp.sqrt(lab.energy * lab.energy - lab.incident_mass**2)
    kf = jnp.sqrt(lab.eprime * lab.eprime - lab.final_mass**2)
    qvec = jnp.array([-kf * jnp.sqrt(1 - lab.cosine * lab.cosine), 0., ki - kf * lab.cosine])
    q0 = lab.energy - lab.eprime
    q3 = jnp.sqrt(jnp.dot(qvec, qvec))
    return ki, kf, q0, q3, q3 * q3 - q0 * q0, qvec


# ---------------------------------------------------------------- the fold

def _acos_clipped(x):
    interior = (x > -1) & (x < 1)
    return jnp.where(interior, jnp.arccos(jnp.where(interior, x, 0.)), jnp.where(x <= -1, jnp.pi, 0.))


def _positive_sqrt(x):
    return jnp.where(x > 0, jnp.sqrt(jnp.where(x > 0, x, 1.)), 0.)


def state(species, lab, kernel, momentum):
    """Spectrum contribution of one nuclear state (a momentum vector), one value per component."""
    ki, kf, q0, q3, q2, qvec = lab_kinematics(lab)
    pn = jnp.sqrt(jnp.dot(momentum, momentum))
    en = bound_energy(species, pn)
    m2 = en * en - pn * pn
    m = jnp.sqrt(jnp.maximum(m2, 1e-30))
    w2 = m2 + 2 * en * q0 - q2 - 2 * jnp.dot(momentum, qvec)
    w = jnp.sqrt(jnp.maximum(w2, 1e-30))
    er = (en * lab.energy - momentum[2] * ki) / m
    allowed = (m2 > 0) & (q2 >= kernel.q2_floor) & (w > kernel.w_floor)

    def calculate():
        jac = 2 * m * jnp.sqrt(jnp.maximum(er * er - lab.incident_mass**2, 0.)) * kf / w
        emin = kernel.minimum_energy(m, w, q2)
        values = [jax.lax.cond(er > emin[i], lambda f=f: f(er, m, w, q2), lambda: jnp.asarray(0.))
                  for i, f in enumerate(kernel.densities)]
        return species.count * jac * jnp.stack(values)

    return jax.lax.cond(allowed, calculate, lambda: jnp.zeros(len(kernel.densities)))


def momentum_boundaries(species, lab, coefficients):
    """Momenta at which a W boundary enters or leaves the range of W a nucleon
    of that momentum can reach, merged with the histogram's bin edges.

    Each polar branch is split at its stationary point before its crossing is
    found by bisection; the root carries its implicit derivative.
    """
    _, _, q0, q3, q2, _ = lab_kinematics(lab)
    if callable(coefficients):
        count = coefficients(jnp.asarray(1.0)).shape[0]
        own = jnp.arange(count)

        def surface(m):          # m of shape (2, count, n): surface k at the masses of its own row
            return jax.vmap(jax.vmap(jax.vmap(lambda one, k: coefficients(one)[k], in_axes=(0, None)),
                                     in_axes=(0, 0)), in_axes=(0, None))(m, own)
    else:
        a, b, d = (x[None, :, None] for x in coefficients)
        count = a.shape[1]

        def surface(m):
            return a * m * m + b * m + d
    shape = (2, count, 1)
    sign = jnp.array([-1., 1.])[:, None, None]

    def equation(pn):
        en = bound_energy(species, pn)
        m2 = en * en - pn * pn
        m = jnp.sqrt(m2)
        return m2 + 2 * en * q0 - q2 + sign * 2 * pn * q3 - surface(m)

    def derivative(pn):
        return jax.jvp(equation, (pn,), (jnp.ones_like(pn),))[1]

    zero = jnp.zeros(shape)
    end = jnp.full(shape, species.top)
    sl, sh = derivative(zero), derivative(end)

    def stationary_step(_, ab):
        l, h = ab
        mid = (l + h) / 2
        left = derivative(mid) * sl > 0
        return jnp.where(left, mid, l), jnp.where(left, h, mid)

    l, h = jax.lax.fori_loop(0, 48, stationary_step, (zero, end))
    turn = jnp.where(sl * sh < 0, (l + h) / 2, end)
    low = jnp.concatenate([zero, turn], axis=-1)
    high = jnp.concatenate([turn, end], axis=-1)
    fl, fh = equation(low), equation(high)
    exists = fl * fh < 0

    def solve(f, guess):
        def step(_, ab):
            l, h = ab
            mid = (l + h) / 2
            left = f(mid) * fl > 0
            return jnp.where(left, mid, l), jnp.where(left, h, mid)
        l, h = jax.lax.fori_loop(0, 48, step, (low, high))
        return (l + h) / 2

    def tangent(g, y):
        slope = g(jnp.ones_like(y))
        return y / jnp.where(jnp.abs(slope) > 1e-20, slope, 1.)

    roots = jax.lax.custom_root(equation, (low + high) / 2, solve, tangent)
    roots = jnp.where(exists, roots, 0.).ravel()
    edges = jnp.arange(NBINS, dtype=jnp.float64) / NBINS
    return jnp.sort(jnp.concatenate([edges, roots]))


def angular_integral(species, lab, kernel, momentum, rule, coefficients, window=None):
    """Average over the directions of a nucleon of one momentum, times the Jacobian and the density.

    ``window``: integrate only that many W panels, starting with the first one the nucleon reaches. The
    panels beyond its reach have no width and add nothing; NaN if it reaches more than ``window``."""
    ki, kf, q0, q3, q2, qvec = lab_kinematics(lab)
    pn = momentum
    en = bound_energy(species, pn)
    m = jnp.sqrt(en * en - pn * pn)
    center = m * m + 2 * en * q0 - q2
    spread = 2 * pn * q3
    lower = jnp.maximum(kernel.w_floor, jnp.sqrt(jnp.maximum(center - spread, 1e-30)))
    upper = jnp.maximum(lower, jnp.sqrt(jnp.maximum(center + spread, 1e-30)))
    if callable(coefficients):
        squares = coefficients(m)
    else:
        a, b, d = coefficients
        squares = a * m * m + b * m + d
    roots = jnp.sqrt(jnp.maximum(squares, 1e-30))
    edges = jnp.sort(jnp.clip(jnp.concatenate([jnp.array([lower, upper]), roots]), lower, upper))
    if window is not None and window < roots.shape[0] + 1:
        # sorted: `lower` and the boundaries under it (as copies of it), those inside the reach, then copies of `upper`
        below = jnp.sum(roots <= lower)
        reached = jnp.sum((roots > lower) & (roots < upper)) + 1
        edges = edges[jnp.minimum(below + jnp.arange(window + 1), edges.shape[0] - 1)]
    else:
        reached, window = 0, 1
    widths = jnp.diff(edges)
    wn = edges[:-1, None] + widths[:, None] * rule.w.nodes
    cosq = qvec[2] / q3
    sinq = _positive_sqrt(1 - cosq * cosq)

    def at(w):
        t = jnp.clip((center - w * w) / spread, -1., 1.)
        a = (en * lab.energy - pn * t * cosq * ki) / m
        b = pn * _positive_sqrt(1 - t * t) * sinq * ki / m
        # The event limits depend on the rest-frame energy: integrate the
        # allowed azimuth interval itself rather than differentiate a mask.
        emin = kernel.minimum_energy(m, w, q2)
        arg = (a - emin) / jnp.where(b > 0, b, 1.)
        low = jnp.where(b > 0, _acos_clipped(arg), jnp.where(a > emin, 0., jnp.pi))
        phi = low[:, None] + (jnp.pi - low[:, None]) * rule.phi.nodes
        er = a - b * jnp.cos(phi)
        # Without an allowed azimuth every node sits at the far end, below the limit, and carries no
        # weight. A density need not be finite outside its limits (the weak resonance kernels are
        # not): it is evaluated at an allowed energy there and set to zero.
        ok = er > emin[:, None]
        safe = jnp.where(ok, er, emin[:, None] + 1.0)
        value = jnp.stack([jax.vmap(lambda energy, f=f: f(energy, m, w, q2))(safe[i])
                           for i, f in enumerate(kernel.densities)])
        value = jnp.where(ok, value, 0.0)
        jac = 2 * m * jnp.sqrt(jnp.maximum(er * er - lab.incident_mass**2, 0.)) * kf / w
        # Uniform orientation: dcos(gamma)/2 = W dW/(2 p |q|), dphi/pi.
        return species.count * jnp.sum(value * jac * rule.phi.weights, axis=-1) * (1 - low / jnp.pi) * w / spread

    values = jax.vmap(jax.vmap(at))(wn)
    result = jnp.sum(values * widths[:, None, None] * rule.w.weights[None, :, None], axis=(0, 1))
    return jnp.where(reached > window, jnp.nan, result)


def _grouped_fold(species, lab, kernel, rule):
    """spectrum() with a Grouped rule, for a radius-averaged species whose histogram is fixed numbers."""
    components = len(kernel.densities)
    _, _, _, _, q2, _ = lab_kinematics(lab)
    weights = np.asarray(species.weights)                          # weights[i]: native bin i + 1, from (i + 1) / NBINS
    used = int(np.flatnonzero(weights > 0)[-1]) + 1
    nodes = -(-used // rule.bins)
    padded = np.zeros(nodes * rule.bins)
    padded[:used] = weights[:used]
    middle = (np.arange(nodes * rule.bins) + 1.5) / NBINS
    total = padded.reshape(nodes, rule.bins).sum(axis=1)
    centre = (padded * middle).reshape(nodes, rule.bins).sum(axis=1) / np.where(total > 0, total, 1.0)
    total, centre = jnp.asarray(total[total > 0]), jnp.asarray(centre[total > 0])

    def fold():
        coefficients = kernel.boundaries(q2)
        values = jax.vmap(lambda pn: angular_integral(species, lab, kernel, pn, rule, coefficients, window=rule.panels))(centre)
        return total @ values + species.atom * state(species, lab, kernel, jnp.zeros(3))

    return jax.lax.cond(q2 >= kernel.q2_floor, fold, lambda: jnp.zeros(components))


def spectrum(species, lab, kernel, rule):
    """d2sigma/dE' dcos of one species, one value per component of the kernel (in the kernel's units)."""
    if isinstance(species, Shells):
        def shell(item):
            probability, local = item
            return probability * spectrum(local, lab, kernel, rule)
        return jnp.sum(jax.lax.map(shell, (species.probability, species.local)), axis=0)
    if isinstance(rule, Grouped):
        if isinstance(species, Species) and not isinstance(species.weights, jax.core.Tracer):
            return _grouped_fold(species, lab, kernel, rule)
        # a histogram that ends inside a bin, or one that is not fixed numbers: the full rule, one node per panel
        rule = Rules(type(rule.w)(jnp.asarray([0.5]), jnp.asarray([1.0])), rule.w, rule.phi)
    components = len(kernel.densities)
    _, _, _, _, q2, _ = lab_kinematics(lab)
    local = isinstance(species, LocalSpecies)
    first = 0 if local else 1                    # native bin of weights[0]

    def fold():
        coefficients = kernel.boundaries(q2)
        edges = momentum_boundaries(species, lab, coefficients)
        weights = species.weights
        if local:                                # the accepted momenta end inside a bin
            edges = jnp.sort(jnp.concatenate([edges, jnp.reshape(species.cap, (1,))]))

        def density(pn):
            index = jnp.clip(jnp.floor(pn * NBINS).astype(int) - first, 0, len(weights) - 1)
            inside = (pn < species.cap) if local else (pn >= 1 / NBINS)
            return jnp.where(inside, weights[index] * NBINS, 0.), inside

        def bin_value(lo, hi):
            pn = lo + (hi - lo) * rule.momentum.nodes
            ww, _ = density(pn)
            vals = jax.vmap(lambda pp: angular_integral(species, lab, kernel, pp, rule, coefficients))(pn)
            return jnp.sum(vals * (ww * rule.momentum.weights)[:, None], axis=0) * (hi - lo)

        def step(total, ends):
            lo, hi = ends
            mid = (lo + hi) / 2
            i = jnp.clip(jnp.floor(mid * NBINS).astype(int) - first, 0, len(weights) - 1)
            _, inside = density(mid)
            # A panel of zero width between two boundaries that coincide is kept: its value is
            # zero, but if the two move at different rates its derivative is not, and without
            # it the derivative with respect to either boundary is off by the whole integrand
            # there (two Breit-Wigner caps meet at 1.93 GeV for MaxNWidthForN2Res = 2).
            value = jax.lax.cond((weights[i] > 0) & inside,
                                 lambda: bin_value(lo, hi), lambda: jnp.zeros(components))
            return total + value, None

        total, _ = jax.lax.scan(jax.checkpoint(step), jnp.zeros(components), (edges[:-1], edges[1:]))
        return total + species.atom * state(species, lab, kernel, jnp.zeros(3))

    return jax.lax.cond(q2 >= kernel.q2_floor, fold, lambda: jnp.zeros(components))


def at_rest(count, mass, lab, kernel):
    """The same for free nucleons at rest: the density times its Jacobian 2 M p_in p'_lab / W."""
    species = Species(jnp.asarray(count, jnp.float64), jnp.asarray(mass, jnp.float64), jnp.zeros(()), None, None, None)
    return state(species, lab, kernel, jnp.zeros(3))

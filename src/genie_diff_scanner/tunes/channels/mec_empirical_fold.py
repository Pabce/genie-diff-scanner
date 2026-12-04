"""Lepton spectrum of genie::EmpiricalMECPXSec2015 (MEC-CC, MEC-NC, MEC-EM): the conditional cluster fold.

The model's rate is a fraction of the tune's quasi-elastic total; its
d2sigma/dW dQ2 is only a shape. GENIE's MECGenerator makes an event in three
steps, and the spectrum follows them:

1. The struck two-nucleon cluster gets the sum of two nucleon momenta, each
   drawn from the nuclear model (for the local Fermi gas at radius zero: the
   histogram of the nuclear centre), with independent directions. The cluster
   stays on its mass shell, with GENIE's cluster mass.
2. W and Q2 are drawn in the cluster's rest frame from the shape at the
   rest-frame beam energy, by rejection in the box 1.88 < W < 3 GeV,
   0.01 < Q2 < 8 GeV2 (for electrons, inside the physical limits and above
   EM-Q2-min). Each cluster state therefore gives one event whatever the
   integral of its shape: the shape is normalised state by state.
3. The lepton follows from W, Q2 and an azimuth, and is boosted to the lab.

So d2sigma/dE' dcos = sum over clusters of rate x < shape(W, Q2; E*) J / N(E*) >,
the average over cluster states of the shape with its Jacobian to the lab
lepton, divided by the state's own integral N over the box. It is folded with
``models.inelastic_fold`` (the cluster as an on-shell species). A state with no
phase space counts as zero, as in the scanner; GENIE would draw another one, so
near threshold its events have the rate of the spline on the remaining states.

Two things of GENIE's weak sampler are not reproduced: its rejection bound is
the largest shape value on a 30 x 20 grid of the box, which lies below the
true maximum, so its events are clipped at the peak; and it gives up on a
state after 1000 tries and draws another, which favours the states with a
large acceptance. ``sampler_cap`` switches both on, to compare with an event
sample: the density is then that of GENIE's events up to one overall factor
(the mean acceptance of the states).
"""
from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np

from ...core.contracts import Current, Target
from ...models import inelastic_fold, mec_empirical, nuclear_general, nuclear_map
from ...models.free_weak import LEPTON_MASSES
from ..api import Unsupported
from . import qe
from .res_fold import minimum_energy as weak_minimum_energy

CLUSTER_MASS = {"nn": 1.8791, "pn": 1.8778, "pp": 1.8766}       # GENIE's PDG table, codes 2000000200 to 2000000202
NEUTRONS = {"nn": (True, True), "pn": (True, False), "pp": (False, False)}
W_BOX, Q2_BOX = (1.88, 3.0), (0.01, 8.0)                        # MECGenerator::SelectEmpiricalKinematics
TRIES = 1000                                                    # kRjMaxIterations
SIGMAS = (-8.0, -4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0, 8.0)      # W panel edges around the Gaussian, in widths
TABLE = 96                                                      # nodes of the state normalisation N(E*)


def nucleon_histogram(tune, target, neutron):
    """Probability of each 1 MeV momentum bin (from 0) of the nucleon MECGenerator draws."""
    model = tune.nuclear_model(target)
    a, z = qe._ion(target)
    if model[0] == "genie::FGMBodekRitchie":
        from . import fold_bodek_ritchie
        return fold_bodek_ritchie.histogram(tune, target, neutron)[0][:inelastic_fold.NBINS]
    if model[0] != "genie::LocalFGM":
        raise Unsupported(f"The empirical MEC fold is built for the Fermi gases, not {'/'.join(model)}")
    registry = tune.algorithm(*model)
    species = nuclear_general.Target(a, z, neutron)
    child = nuclear_map.resolve_child(nuclear_map.Selection(nuclear_map.Algorithm(*model), "NuclearModel"), registry,
                                      species, global_fermi_table=registry.get("FermiMomentumTable", "Default"))
    if float(child.parameters.momentum.pmax) != inelastic_fold.PMAX:
        raise Unsupported(f"{'/'.join(model)} has LFG-MomentumMax = {float(child.parameters.momentum.pmax)}")
    # GenerateNucleon(target) without a radius is the nuclear centre.
    fermi = nuclear_general.local_fermi_momentum(0.0, species, hbarc=inelastic_fold.HBARC)
    built = nuclear_general.local_histogram(child.parameters.momentum, fermi, child.spec)
    masses = np.asarray(built.masses)
    if registry.get("LFG-MomentumDependentErmv", False) and registry.get("LFG-ForcePositiveErmv", False):
        # a momentum with a negative removal energy is thrown again
        cap = float(nuclear_general.positive_removal_cap(fermi, qe.NUCLEON_MASS[2112 if neutron else 2212],
                                                         child.parameters.removal))
        edges = np.arange(masses.shape[0]) / masses.shape[0]
        masses = masses * np.clip((cap - edges) * masses.shape[0], 0.0, 1.0)
        masses = masses / masses.sum()
    elif registry.get("LFG-UseMBDistForNegativeErmv", False):
        raise Unsupported(f"{'/'.join(model)} with a Maxwell-Boltzmann removal energy is not built")
    return masses


def cluster_weights(first, second):
    """Probability of each 1 MeV bin of |p1 + p2| for two momenta with the bin probabilities
    ``first`` and ``second`` and independent directions.

    For magnitudes a and b the sum has the density P / (2 a b) between |a - b| and a + b;
    the magnitudes are taken at the bin centres.
    """
    bins = inelastic_fold.NBINS
    edges = np.arange(bins + 1) / bins
    centre = (np.arange(bins) + 0.5) / bins
    out = np.zeros(bins)
    live = np.flatnonzero(second > 0)
    b = centre[live]
    for i in np.flatnonzero(first > 0):
        a = centre[i]
        cumulative = np.clip((edges[None, :] ** 2 - (a - b[:, None]) ** 2) / (4 * a * b[:, None]), 0.0, 1.0)
        out += first[i] * (second[live] @ np.diff(cumulative, axis=1))
    return out


_WEIGHTS = {}


def _species(tune, target, cluster):
    a, b = (nucleon_histogram(tune, target, neutron) for neutron in NEUTRONS[cluster])
    if a[inelastic_fold.NBINS // 2:].any() or b[inelastic_fold.NBINS // 2:].any():
        raise Unsupported("A nucleon momentum above 0.5 GeV puts the cluster beyond the fold's 1 GeV histogram")
    key = (a.tobytes(), b.tobytes())
    if key not in _WEIGHTS:
        _WEIGHTS[key] = cluster_weights(a, b)
    weights = _WEIGHTS[key]
    top = (np.flatnonzero(weights > 0).max() + 1) / inelastic_fold.NBINS + 0.001
    return inelastic_fold.OnShell(jnp.asarray(1.0), jnp.asarray(CLUSTER_MASS[cluster]), jnp.asarray(weights[1:-1]),
                                  jnp.asarray(weights[0]), jnp.asarray(min(top, inelastic_fold.PMAX)))


def _limits(current, lepton_mass):
    """(minimum_energy(m, w, q2), threshold(m)): the model's own W, Q2 limits inverted for the
    rest-frame energy, and the energy at which the box opens."""
    if current == Current.EM:
        def lowest(m, w, q2):
            k = q2 + lepton_mass**2
            a, b, c = 2 * m * q2 / k, m * m + lepton_mass**2 - q2 - w * w, (m * m + lepton_mass**2) * k / (2 * m)
            by_q2 = (-b + jnp.sqrt(b * b + 4 * a * c)) / (2 * a)
            by_w = ((w + lepton_mass + 1e-6) ** 2 - m * m - lepton_mass**2) / (2 * m)
            return jnp.maximum(jnp.maximum(by_q2, by_w), lepton_mass)
        return lowest, lambda m: ((W_BOX[0] + lepton_mass + 1e-6) ** 2 - m * m - lepton_mass**2) / (2 * m)
    return (lambda m, w, q2: weak_minimum_energy(m, w, q2, lepton_mass, 0.0),
            lambda m: ((W_BOX[0] + lepton_mass + 1e-6) ** 2 - m * m) / (2 * m))


def conditional(tune, target, cluster, current, lepton_mass, *, accuracy=1e-3, sampler_cap=False):
    """Compiled (shape parameters, Q2 floor, energy, E' array, cos array) -> the lepton density of
    one event of the cluster, per GeV per unit cosine: it integrates to one over the lepton
    plane when every cluster state has phase space.

    ``shape parameters`` are the three EmpiricalMEC shape keys; ``Q2 floor`` is 0.01 GeV2
    for neutrinos and max(0.01, EM-Q2-min) for electrons.
    """
    current = Current(current)
    species = _species(tune, target, cluster)
    mass = CLUSTER_MASS[cluster]
    incident_mass = lepton_mass if current == Current.EM else 0.0
    lowest, threshold = _limits(current, lepton_mass)
    rule = inelastic_fold.rules(*((2, 6, 6) if accuracy >= 1e-3 else (4, 10, 8)))
    x, w = np.polynomial.legendre.leggauss(8 if accuracy >= 1e-3 else 16)
    nodes, node_weights = jnp.asarray((x + 1) / 2), jnp.asarray(w / 2)
    options = dict(cluster_mass=mass, final_mass=lepton_mass, current=current)

    def shape(p, floor, er, w_, q2):
        value = mec_empirical.shape_wq2(p, er, w_, q2, em_q2_min=floor, **options).value
        return jnp.where((w_ >= W_BOX[0]) & (w_ <= W_BOX[1]) & (q2 >= floor) & (q2 <= Q2_BOX[1]), value, 0.0)

    def w_edges(p, upper):
        peak, width = p["EmpiricalMEC-Mass"], p["EmpiricalMEC-Width"]
        return jnp.sort(jnp.clip(jnp.concatenate([jnp.asarray(W_BOX), peak + width * jnp.asarray(SIGMAS)]), W_BOX[0], upper))

    def bound(p, floor, er):
        """GENIE's weak rejection bound: the largest shape value on its 30 x 20 grid of the box."""
        grid_w = W_BOX[0] + jnp.arange(20) * (W_BOX[1] - W_BOX[0]) / 19
        grid_q = Q2_BOX[0] + jnp.arange(30) * (Q2_BOX[1] - Q2_BOX[0]) / 29
        values = jax.vmap(lambda w_: jax.vmap(lambda q: mec_empirical.shape_wq2(p, er, w_, q, em_q2_min=floor, **options).value)(grid_q))(grid_w)
        return jnp.max(values)

    def normalisation(p, floor, er):
        """Integral of the shape over the box at one rest-frame energy, and the sampler's bound."""
        top = bound(p, floor, er) if sampler_cap else jnp.inf
        _, high, _, _ = mec_empirical.shape_limits(er, jnp.asarray(2.0), em_q2_min=floor, **options)
        edges = w_edges(p, jnp.clip(high, W_BOX[0], W_BOX[1]))

        def at_w(w_):
            _, _, low_q, high_q = mec_empirical.shape_limits(er, w_, em_q2_min=floor, **options)
            a, b = jnp.maximum(low_q, floor), jnp.minimum(high_q, Q2_BOX[1])
            is_open = (low_q >= 0) & (b > a)
            span = jnp.log(jnp.where(is_open, b / jnp.where(is_open, a, 1.0), 1.0))
            total = jnp.zeros(())
            for k in range(3):                       # three panels in log Q2
                q = jnp.where(is_open, a, 1.0) * jnp.exp(span * (k + nodes) / 3)
                values = jnp.minimum(jax.vmap(lambda one: shape(p, floor, er, w_, one))(q), top)
                total = total + span / 3 * jnp.dot(node_weights, values * q)
            return jnp.where(is_open, total, 0.0)

        widths = jnp.diff(edges)
        values = jax.vmap(jax.vmap(at_w))(edges[:-1, None] + widths[:, None] * nodes)
        return jnp.sum(widths[:, None] * node_weights * values), top

    def one(p, floor, energy, table, eprime, cosine):
        inside = (eprime > lepton_mass) & (eprime < energy) & (jnp.abs(cosine) < 1)
        lab = inelastic_fold.Lab(energy, jnp.where(inside, eprime, 0.5 * (energy + lepton_mass)), jnp.where(inside, cosine, 0.0),
                                 incident_mass, lepton_mass)
        start, step, log_norm, caps = table

        def lookup(values, er):
            """Cubic interpolation in log(E* - threshold) on the uniform table."""
            t = (jnp.log(jnp.maximum(er - threshold(mass), 1e-300)) - start) / step
            i = jnp.clip(jnp.floor(t).astype(int), 1, TABLE - 3)
            s = jnp.clip(t - i, -1.0, 2.0)
            a, b, c, d = values[i - 1], values[i], values[i + 1], values[i + 2]
            return (-s * (s - 1) * (s - 2) / 6 * a + (s + 1) * (s - 1) * (s - 2) / 2 * b
                    - (s + 1) * s * (s - 2) / 2 * c + (s + 1) * s * (s - 1) / 6 * d)

        def density(er, m, w_, q2):
            above = er > threshold(mass) + jnp.exp(start)
            safe = jnp.where(above, er, threshold(mass) + jnp.exp(start + step))
            value = shape(p, floor, safe, w_, q2)
            norm = jnp.exp(lookup(log_norm, safe))
            if sampler_cap:
                cap = jnp.exp(lookup(caps, safe))
                # one try is accepted with probability N / (cap x box area); the state survives TRIES of them
                accepted = jnp.clip(norm / (cap * (W_BOX[1] - W_BOX[0]) * (Q2_BOX[1] - Q2_BOX[0])), 0.0, 1.0)
                value = jnp.minimum(value, cap) * -jnp.expm1(TRIES * jnp.log1p(-jnp.minimum(accepted, 1 - 1e-12)))
            return jnp.where(above, value / norm, 0.0)

        squares = w_edges(p, W_BOX[1]) ** 2
        zero = jnp.zeros_like(squares)
        kernel = inelastic_fold.Kernel(
            densities=(density,), minimum_energy=lambda m, w_, q2: lowest(m, w_, q2)[None],
            boundaries=lambda q2: (zero, zero, squares), w_floor=W_BOX[0], q2_floor=floor)
        return jnp.where(inside, inelastic_fold.spectrum(species, lab, kernel, rule)[0], 0.0)

    top_momentum = float(species.top)

    @jax.jit
    def points(p, floor, energy, eprime, cosine):
        # The rest-frame energies the cluster states reach, and N on a table over them.
        beam = jnp.sqrt(jnp.maximum(energy**2 - incident_mass**2, 0.0))
        reach = (jnp.sqrt(mass**2 + top_momentum**2) * energy + top_momentum * beam) / mass
        least = (jnp.sqrt(mass**2 + top_momentum**2) * energy - top_momentum * beam) / mass
        start = jnp.log(jnp.maximum(least - threshold(mass), 1e-5))
        stop = jnp.log(jnp.maximum(reach - threshold(mass), 2e-5))
        step = (stop - start) / (TABLE - 1)
        energies = threshold(mass) + jnp.exp(start + step * jnp.arange(TABLE))
        norms, caps = jax.lax.map(lambda er: normalisation(p, floor, er), energies, batch_size=8)
        table = (start, step, jnp.log(jnp.maximum(norms, 1e-300)), jnp.log(jnp.maximum(caps, 1e-300)) if sampler_cap else norms)
        has_space = reach > threshold(mass) + 2e-5
        values = jax.lax.map(lambda item: one(p, floor, energy, table, item[0], item[1]), (eprime, cosine))
        return jnp.where(has_space, values, 0.0)

    return points


def attach(channel, tune, generator, probe, target, *, names, rate_keys, accuracy=1e-3):
    """The channel with its lepton spectrum: its own total, shared between the clusters as the
    rate does, times the conditional density of each cluster."""
    current = {"MEC-CC": "CC", "MEC-NC": "NC"}[generator]
    lepton_mass = LEPTON_MASSES[abs(probe)] if current == "CC" else 0.0
    a, z = qe._ion(target)
    nucleus = Target(target, a, z)
    shape_keys = tuple(sorted(mec_empirical.SHAPE_KEYS))
    nominal = {key: jnp.asarray(channel.parameters[names[key]], jnp.float64) for key in rate_keys}
    clusters = [cluster for cluster in ("nn", "pn", "pp")
                if float(mec_empirical.rate_factor(nominal, target=nucleus, probe=probe, current=current, cluster=cluster).value) > 0
                or current == "NC"]
    try:
        densities = {cluster: conditional(tune, target, cluster, current, lepton_mass, accuracy=accuracy) for cluster in clusters}
    except Unsupported as error:
        message = f"{channel.name} ({channel.algorithm}) has no lepton spectrum: {error}"

        def refuse(parameters, energy, eprime, cosine):
            raise Unsupported(message)

        return dataclasses.replace(channel, spectrum=refuse, notes=tuple(channel.notes) + (f"No spectrum: {error}.",))

    def spectrum(parameters, energy, eprime, cosine):
        rates = {key: jnp.asarray(parameters[names[key]], dtype=jnp.float64) for key in rate_keys}
        shape = {key: jnp.asarray(parameters[names[key]], dtype=jnp.float64) for key in shape_keys}
        energy = jnp.asarray(energy, jnp.float64)
        eprime, cosine = jnp.broadcast_arrays(jnp.asarray(eprime, jnp.float64), jnp.asarray(cosine, jnp.float64))
        factors = {cluster: mec_empirical.rate_factor(rates, target=nucleus, probe=probe, current=current, cluster=cluster).value
                   for cluster in clusters}
        total = channel.sigma(parameters, jnp.reshape(energy, (1,)))[0] / sum(factors.values())
        out = jnp.zeros(eprime.size)
        for cluster in clusters:
            out = out + total * factors[cluster] * densities[cluster](shape, jnp.asarray(Q2_BOX[0]), energy, eprime.ravel(), cosine.ravel())
        return out.reshape(eprime.shape)

    notes = tuple(channel.notes) + (
        "Spectrum: the rate times the W, Q2 shape of each two-nucleon cluster, normalised state by state over GENIE's "
        "sampling box (1.88 < W < 3 GeV, 0.01 < Q2 < 8 GeV2) and averaged over cluster states: the sum of two nucleon "
        "momenta of the nuclear model with independent directions, the cluster on its mass shell. EmpiricalMEC-Mq2d, "
        "-Mass, -Width and the pair fraction shape the spectrum though the total does not depend on them.",
        "Spectrum: GENIE's weak sampler clips the shape at the largest value on a 30 x 20 grid of the box, below its "
        "true maximum, and drops a state after 1000 tries; neither is reproduced. A state without phase space counts "
        "as zero here; GENIE draws another one.",
    )
    return dataclasses.replace(channel, spectrum=spectrum, notes=notes)

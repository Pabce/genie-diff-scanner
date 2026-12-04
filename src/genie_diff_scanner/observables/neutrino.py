"""Flux-averaged lepton observables of a neutrino tune (docs/OBSERVABLES.md).

What a neutrino cross-section measurement quotes, built on the tune interface beside the electron points of
``observables.lepton``:

- ``composite(...)``: the nuclei of one unit of a target (CH, CH2, H2O, C, O, Ar, Fe, or any composition) with
  their numbers and an explicit normalisation (per nucleon, per molecule, per nucleus, per neutron, per proton).
  Hydrogen is a free proton: GENIE's free-nucleon channels. ``genie_weights`` gives the mass fractions of
  gevgen's ``-t`` for the same composition: GENIE counts nuclei in proportion to weight / A with A the mass
  number (``GMCJDriver::InteractionProbability``), so a weight n A / sum(n A) reproduces n nuclei per unit.
- ``Bins``: irregular bins of the outgoing charged lepton in (p, cos), (T, cos) or (E', cos), as a list of cosine
  slices, each with its own edges. Every edge maps monotonically to the total energy E'.
- ``Flux``: a histogram, a piecewise-linear function or an analytic function of the beam energy; normalised (a
  flux-averaged cross section) or not (a rate per target unit, in the flux's units times GeV).
- ``FluxAveragedBins``: for each bin, sum over nuclei and channels of int dE phi(E) int_bin d2sigma/dE' dcos
  dE' dcos, over int phi when normalised; in 1e-38 cm^2 per target unit, or per unit of the bin variable and of
  cos with ``per_width``. Never a point density relabelled as a bin.

The beam energy is integrated by Gauss-Legendre on panels that end at the flux's edges or knots and at any
breaks asked for. With ``panels`` the panels are chosen independently of a histogram's or a piecewise-linear
flux's edges: the cross section is the Lagrange interpolant through each panel's Gauss-Legendre nodes, integrated
exactly against every flux basis function (``panel_weights``), so a finely binned published flux costs no more
nodes than its smooth envelope needs. A bin by Gauss-Legendre in E' and cos over each channel's point density, or by the channel's
own ``spectrum_bins`` where it has no density (nucleon-averaged QE, lines). The observable is linear in the flux
heights, so they are fit coordinates at no cost: the prediction is h.A / h.b with A the energy integral of each
flux basis function times the bins and b its integral. ``quadrature_check`` doubles each order in turn.
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..models.tensor_em import GEV2_TO_NB
from ..tunes import Unsupported, build_tune
from .lepton import Target

# GeV^-2 to 1e-38 cm^2: GEV2_TO_NB nb, and 1 nb = 1e-33 cm^2 = 1e5 x 1e-38 cm^2
E38_CM2_PER_GEV2 = GEV2_TO_NB * 1e5
LEPTON_MASSES = {11: 0.51099895e-3, 13: 0.1056583755, 15: 1.77686}
NUCLEI = {"H": 1000010010, "C": 1000060120, "O": 1000080160, "Ar": 1000180400, "Fe": 1000260560}
COMPOSITIONS = {"CH": (("C", 1), ("H", 1)), "CH2": (("C", 1), ("H", 2)), "H2O": (("O", 1), ("H", 2)),
                "C": (("C", 1),), "O": (("O", 1),), "Ar": (("Ar", 1),), "Fe": (("Fe", 1),), "H": (("H", 1),)}


def mass_number(pdg):
    return (int(pdg) // 10) % 1000


def atomic_number(pdg):
    return (int(pdg) // 10000) % 1000


def composite(composition, per="nucleon"):
    """The target unit of ``composition``: a name of COMPOSITIONS or ((ion PDG code, count), ...).

    ``per`` is what the summed cross section is divided by: "nucleon" (sum of n A), "molecule" (one unit),
    "nucleus" (a single nucleus only), "neutron" (sum of n (A - Z)), "proton" (sum of n Z), or a number."""
    if isinstance(composition, str):
        nuclei = tuple((NUCLEI[symbol], float(count)) for symbol, count in COMPOSITIONS[composition])
    else:
        nuclei = tuple((int(pdg), float(count)) for pdg, count in composition)
    if not nuclei or any(count <= 0 for _, count in nuclei):
        raise ValueError("A target needs at least one nucleus, each with a positive count")
    if isinstance(per, (int, float)):
        return Target(nuclei, float(per), "unit")
    if per == "nucleus" and (len(nuclei) != 1 or nuclei[0][1] != 1):
        raise ValueError("per nucleus is defined for a single nucleus; use per='molecule' for a composition")
    divisor = {"nucleon": sum(n * mass_number(p) for p, n in nuclei),
               "neutron": sum(n * (mass_number(p) - atomic_number(p)) for p, n in nuclei),
               "proton": sum(n * atomic_number(p) for p, n in nuclei),
               "molecule": 1.0, "nucleus": 1.0}.get(per)
    if divisor is None:
        raise ValueError(f"per must be nucleon, molecule, nucleus, neutron, proton or a number, not {per!r}")
    if divisor <= 0:
        raise ValueError(f"The target has no {per}")
    return Target(nuclei, float(divisor), per)


def genie_weights(target):
    """{ion code: weight} for gevgen's -t list: n A / sum(n A), A the mass number. GENIE's point geometry turns a
    weight w into w N_A / A nuclei (GMCJDriver::InteractionProbability), so these give n nuclei per unit."""
    total = sum(n * mass_number(p) for p, n in target.nuclei)
    return {p: n * mass_number(p) / total for p, n in target.nuclei}


# ---------------------------------------------------------------- bins


class Bins:
    """Irregular bins of the outgoing charged lepton: ``slices`` = [(cos_lo, cos_hi, edges), ...], each slice with
    its own edges in ``variable``: "p" (momentum), "T" (kinetic energy) or "E" (total energy), GeV."""

    def __init__(self, slices, variable="p", lepton_mass=LEPTON_MASSES[13]):
        if variable not in ("p", "T", "E"):
            raise ValueError(f"variable must be p, T or E, not {variable!r}")
        self.variable, self.lepton_mass = variable, float(lepton_mass)
        self.slices = []
        for lo, hi, edges in slices:
            edges = np.asarray(edges, float)
            if not (-1 <= lo < hi <= 1):
                raise ValueError(f"A cosine slice must have -1 <= lo < hi <= 1, not ({lo}, {hi})")
            if edges.ndim != 1 or len(edges) < 2 or np.any(np.diff(edges) <= 0) or not np.all(np.isfinite(edges)):
                raise ValueError("The edges of a slice must be finite and increasing")
            floor = self.lepton_mass if variable == "E" else 0.
            if edges[0] < floor:
                raise ValueError(f"The edges in {variable} start below {floor} GeV")
            self.slices.append((float(lo), float(hi), edges))
        self.eprime = [self.to_eprime(edges) for _, _, edges in self.slices]
        self.count = sum(len(edges) - 1 for _, _, edges in self.slices)

    def to_eprime(self, x):
        x, m = np.asarray(x, float), self.lepton_mass
        return {"p": lambda: np.sqrt(x ** 2 + m ** 2), "T": lambda: x + m, "E": lambda: x}[self.variable]()

    def widths(self):
        """Width of each bin in the bin variable times its width in cos, in the order of the bins."""
        return np.concatenate([np.diff(edges) * (hi - lo) for lo, hi, edges in self.slices])

    def upper_eprime(self):
        """The largest E' of each bin."""
        return np.concatenate([e[1:] for e in self.eprime])

    def lower_eprime(self):
        """The smallest E' of each bin."""
        return np.concatenate([e[:-1] for e in self.eprime])

    def rule(self, order):
        """Gauss-Legendre points of every bin in (E', cos), shape (bins, order^2), and their weights (E' and cos
        widths included)."""
        x, w = np.polynomial.legendre.leggauss(order)
        x, w = (x + 1) / 2, w / 2
        eprime, cosine, weights = [], [], []
        for (lo, hi, _), edges in zip(self.slices, self.eprime):
            for a, b in zip(edges[:-1], edges[1:]):
                e, c = np.meshgrid(a + (b - a) * x, lo + (hi - lo) * x, indexing="ij")
                eprime.append(e.ravel())
                cosine.append(c.ravel())
                weights.append(np.outer(w * (b - a), w * (hi - lo)).ravel())
        return np.asarray(eprime), np.asarray(cosine), np.asarray(weights)


# ---------------------------------------------------------------- flux


class Flux:
    """A beam spectrum phi(E). A histogram or a piecewise-linear function has heights, which are linear
    coordinates of the observable (``FluxAveragedBins`` takes them as parameters ("flux", i)); a function has
    none. ``normalised``: divide by int phi dE (a flux-averaged cross section); otherwise ``units`` must say what
    phi is per GeV (e.g. "1/cm^2/GeV/POT"), and the observable is in 1e-38 cm^2 x those units x GeV."""

    def __init__(self, kind, breaks, heights, function, normalised, units):
        self.kind, self.breaks, self.function = kind, np.asarray(breaks, float), function
        self.heights = None if heights is None else np.asarray(heights, float)
        self.normalised, self.units = bool(normalised), units
        if not self.normalised and not (isinstance(units, str) and units.strip()):
            raise ValueError("A flux that is not normalised needs its units")
        if len(self.breaks) < 2 or np.any(np.diff(self.breaks) <= 0) or self.breaks[0] < 0:
            raise ValueError("The flux's energies must be increasing and non-negative")
        if self.heights is not None and (np.any(self.heights < 0) or not np.any(self.heights > 0)):
            raise ValueError("Flux heights must be non-negative and not all zero")

    @classmethod
    def histogram(cls, edges, contents, *, normalised=True, units=None):
        """Constant ``contents[i]`` (per GeV) on [edges[i], edges[i+1])."""
        edges, contents = np.asarray(edges, float), np.asarray(contents, float)
        if len(contents) != len(edges) - 1:
            raise ValueError("A histogram has one content per bin")
        return cls("histogram", edges, contents, None, normalised, units)

    @classmethod
    def linear(cls, knots, heights, *, normalised=True, units=None):
        """Linear between ``(knots[i], heights[i])``, zero outside the knots."""
        knots, heights = np.asarray(knots, float), np.asarray(heights, float)
        if len(heights) != len(knots):
            raise ValueError("A piecewise-linear flux has one height per knot")
        return cls("linear", knots, heights, None, normalised, units)

    @classmethod
    def from_function(cls, function: Callable, low, high, *, breaks=(), normalised=True, units=None):
        """``function(E)`` (numpy, vectorised) on [low, high]; ``breaks`` are energies where it has a kink or jump."""
        inner = [b for b in np.asarray(breaks, float) if low < b < high]
        return cls("function", np.unique(np.concatenate([[low, high], inner])), None, function, normalised, units)

    @property
    def low(self):
        return float(self.breaks[0])

    @property
    def high(self):
        return float(self.breaks[-1])

    def basis(self, energies):
        """(basis functions, energies): phi(E) = heights . basis(E); a function flux has the single row phi(E)."""
        e = np.asarray(energies, float)
        if self.kind == "function":
            return np.asarray(self.function(e), float)[None, :]
        if self.kind == "histogram":
            index = np.searchsorted(self.breaks, e, side="right") - 1
            inside = (e >= self.breaks[0]) & (e < self.breaks[-1])
            out = np.zeros((len(self.heights), len(e)))
            out[index[inside], np.flatnonzero(inside)] = 1.
            return out
        out = np.zeros((len(self.heights), len(e)))
        for i in range(len(self.heights)):
            out[i] = np.interp(e, self.breaks, np.eye(len(self.heights))[i], left=0., right=0.)
        return out

    def default_heights(self):
        return np.ones(1) if self.heights is None else self.heights


# Coherent and diffractive pions put the lepton within a few degrees of the beam: their densities are cheap (no nuclear
# fold) and peaked in cos, so their bins take more points than the folded channels' working rule.
# (numu CH case: 8 x 8 within 0.8% of the largest bin of 16 x 16, which costs 6 s a value; 2 x 2 was 11% low in sum)
FORWARD_BIN_ORDERS = {"COH-CC-PION": 16, "COH-NC-PION": 16, "DFR-CC": 16, "DFR-NC": 16}
QE_MOMENTUM_MAX, QE_MARGIN = 0.4, 0.05     # GeV: above the largest local Fermi momentum (0.27 on C12); in energy transfer
DEFAULT_THREADS, DEFAULT_BIN_THREADS = 4, 8      # beam energies at once (FluxAveragedBins)


def qe_reachable(energy, bins, momentum_max, margin, *, initial_mass=0.939565413, final_mass=0.938272081, binding_max=0.1,
                 grid=17):
    """(bins,) bool: whether quasi-elastic scattering on a bound nucleon of momentum below ``momentum_max`` can put
    the lepton in each bin at beam energy ``energy``. The struck nucleon's energy is between sqrt(M^2 + p^2) -
    ``binding_max`` and sqrt(M^2 + p^2), the final one is on shell, so the energy transfer lies between
    min_p sqrt(M'^2 + (q - p)^2) - sqrt(M^2 + p^2) and max_p sqrt(M'^2 + (q + p)^2) - sqrt(M^2 + p^2) + binding_max,
    widened by ``margin`` on each side (Coulomb shifts, the final state). A bin is reachable when a point of a
    ``grid`` x ``grid`` lattice over it (edges included) lies in that band."""
    m = bins.lepton_mass
    p = np.linspace(0.0, momentum_max, 41)[:, None, None]
    x = np.linspace(0.0, 1.0, grid)
    out = []
    for (lo, hi, _), edges in zip(bins.slices, bins.eprime):
        for a, b in zip(edges[:-1], edges[1:]):
            e, c = np.meshgrid(a + (b - a) * x, lo + (hi - lo) * x, indexing="ij")
            k = np.sqrt(np.maximum(e * e - m * m, 0.0))
            q = np.sqrt(np.maximum(energy ** 2 + k * k - 2 * energy * k * c, 0.0))[None]
            free = np.sqrt(initial_mass ** 2 + p * p)
            low = np.min(np.sqrt(final_mass ** 2 + (q - p) ** 2) - free, axis=0) - margin
            high = np.max(np.sqrt(final_mass ** 2 + (q + p) ** 2) - free, axis=0) + binding_max + margin
            omega = energy - e
            out.append(bool(np.any((omega >= low) & (omega <= high))))
    return np.asarray(out)


def energy_rule(breaks, order):
    """Gauss-Legendre nodes and weights of ``order`` per panel between consecutive breaks."""
    x, w = np.polynomial.legendre.leggauss(order)
    a, b = np.asarray(breaks[:-1], float), np.asarray(breaks[1:], float)
    half = (b - a) / 2
    return ((a + b)[:, None] / 2 + half[:, None] * x).ravel(), (half[:, None] * w).ravel()


def panel_weights(flux, breaks, order):
    """(nodes, M): Gauss-Legendre nodes of ``order`` on each panel between ``breaks`` and M (flux basis functions,
    nodes), M[h, n] = int basis_h(E) l_n(E) dE with l_n the Lagrange polynomial of node n on its panel (zero on the
    other panels). Then int phi(E) s(E) dE = heights . M . s(nodes) for any s that is a polynomial of degree below
    ``order`` on each panel, whatever the flux's own edges; sum_n M[h, n] = int basis_h dE exactly. Each panel is
    cut at the flux's breaks and integrated with order + 1 points a piece: exact for a histogram (degree order - 1)
    and for a piecewise-linear flux (degree order)."""
    if flux.kind == "function":
        raise ValueError("panels need a histogram or piecewise-linear flux; a function flux has its own breaks")
    nodes, _ = energy_rule(breaks, order)
    x, w = np.polynomial.legendre.leggauss(order + 1)
    M = np.zeros((len(flux.heights), len(nodes)))
    for k, (a, b) in enumerate(zip(breaks[:-1], breaks[1:])):
        own = nodes[k * order:(k + 1) * order]
        cuts = np.unique(np.concatenate([[a, b], flux.breaks[(flux.breaks > a) & (flux.breaks < b)]]))
        for lo, hi in zip(cuts[:-1], cuts[1:]):
            e = (lo + hi) / 2 + (hi - lo) / 2 * x
            lagrange = np.ones((order, len(e)))
            for n in range(order):
                for m in range(order):
                    if m != n:
                        lagrange[n] *= (e - own[m]) / (own[n] - own[m])
            M[:, k * order:(k + 1) * order] += flux.basis(e) @ ((hi - lo) / 2 * w * lagrange).T
    return nodes, M


# ---------------------------------------------------------------- observable


class Prediction(NamedTuple):
    total: np.ndarray        # (bins,)
    channels: dict           # generator -> (bins,), summed over the nuclei
    nuclei: dict             # ion code -> (bins,), summed over the channels


class Jacobian(NamedTuple):
    names: tuple             # the parameters of the last axis; ("flux", i) are flux heights
    total: np.ndarray        # (bins, parameters)
    channels: dict           # generator -> (bins, parameters)


def _selected(generators, names):
    if generators == "all":
        return tuple(names)
    if generators == "charged":     # the primary lepton is the charged lepton: CC, and inverse muon decay
        return tuple(n for n in names if "-CC" in n or n.startswith("IMD"))
    if generators == "neutral":
        return tuple(n for n in names if "-NC" in n)
    return tuple(n for n in names if n in tuple(generators))


class FluxAveragedBins:
    """Flux-averaged bin integrals of the outgoing lepton of a neutrino tune on a composite target.

    ``generators``: "charged" (default: every generator whose primary lepton is the charged lepton, CC and IMD),
    "neutral", "all", or a list of names. ``convention``: "event" (GENIE's events) or "raw". ``energy_order``
    nodes per energy panel; ``bin_order`` x ``bin_order`` points per bin for a channel with a point density.
    """

    def __init__(self, tune, probe, target, bins, flux, *, generators="charged", convention="event", accuracy=1e-2,
                 energy_order=4, bin_order=4, bin_orders=None, breaks=(), panels=None, per_width=False, strict=True, prune=True, models=None,
                 verbose=False, threads=DEFAULT_THREADS, bin_threads=DEFAULT_BIN_THREADS):
        """``models``: {ion code: TuneModel} built elsewhere (tests, or a model shared between observables); by
        default each nucleus of the target is built from ``tune``. ``threads``: beam energies evaluated at once for
        a channel with a point density (a fold, which XLA already spreads over several cores); ``bin_threads`` the
        same for a channel with bin integrals only (nucleon-averaged QE, one core a call). The numbers are the same
        for any count; each thread holds the working memory of one channel at one energy. ``panels``: energies
        that end the beam-energy panels in place of the flux's own edges (``panel_weights``), with ``breaks``
        and the flux's range; a channel's threshold belongs among them."""
        if convention not in ("event", "raw"):
            raise ValueError(f"convention must be 'event' or 'raw', not {convention!r}")
        self.target, self.bins, self.flux, self.convention = target, bins, flux, convention
        self.energy_order, self.bin_order, self.per_width, self.prune = int(energy_order), int(bin_order), per_width, prune
        # points per bin side by generator, where it differs from bin_order (FORWARD_BIN_ORDERS by default)
        self.bin_orders = dict(FORWARD_BIN_ORDERS if bin_orders is None else bin_orders)
        inner = [b for b in np.concatenate([np.asarray(breaks, float), np.asarray(panels if panels is not None else (), float)])
                 if flux.low < b < flux.high]
        self.panels = panels is not None
        if self.panels and flux.kind == "function":
            raise ValueError("panels need a histogram or piecewise-linear flux; a function flux has its own breaks")
        self.breaks = np.unique(np.concatenate([[flux.low, flux.high] if self.panels else flux.breaks, inner]))
        self.models = []
        for pdg, count in target.nuclei:
            model = models[pdg] if models is not None else build_tune(tune, probe, pdg, accuracy=accuracy, strict=strict)
            chosen = _selected(generators, model.channels)
            channels = {}
            for name in chosen:
                channel = model.channels[name]
                if channel.spectrum is None and channel.spectrum_bins is None:
                    raise Unsupported(f"{name} ({channel.algorithm}) on {pdg} has neither a point density nor bins")
                channels[name] = channel
            self.models.append((int(pdg), count, model, channels))
        self.parameters = {}
        for _, _, model, channels in self.models:
            for channel in channels.values():
                for key in channel.parameters:
                    value = model.parameters[key]
                    if self.parameters.setdefault(key, value) != value:
                        raise ValueError(f"{key} has the values {self.parameters[key]} and {value} on two nuclei")
        self.channels = tuple(dict.fromkeys(n for *_, channels in self.models for n in channels))
        self.differentiable = tuple(sorted({k for *_, channels in self.models for c in channels.values() for k in c.differentiable}))
        # QE through NewQELXSec on a nucleus: the local Fermi gas without a tail (tunes.channels.qe), momenta below
        # QE_MOMENTUM_MAX; its bins outside the kinematic window of qe_reachable are skipped
        self._windowed = {(pdg, name) for pdg, _, _, channels in self.models for name, channel in channels.items()
                          if name == "QEL-CC" and channel.spectrum is None and mass_number(pdg) > 1
                          and channel.algorithm.startswith("genie::NievesQELCCPXSec")}
        self.flux_names = tuple(("flux", i) for i in range(len(flux.heights))) if flux.heights is not None else ()
        self._rules = {}
        self.seconds = {}          # (ion code, generator) -> seconds of its last integrals() pass
        self.verbose = verbose
        self.threads, self.bin_threads = max(1, int(threads)), max(1, int(bin_threads))
        self._compiled, self._compile_lock = set(), threading.Lock()

    # ------------------------------------------------------------ helpers

    def _rule(self, order):
        if order not in self._rules:
            self._rules[order] = self.bins.rule(order)
        return self._rules[order]

    def _bins(self, channel):
        if self.convention == "raw" and channel.spectrum_bins_raw is not None:
            return channel.spectrum_bins_raw
        return channel.spectrum_bins

    def _regions(self, channel):
        if self.convention == "raw" and channel.spectrum_regions_raw is not None:
            return channel.spectrum_regions_raw
        if self.convention == "raw" and channel.spectrum_bins_raw is not None:
            return None             # a raw grid without its region form: the grid path
        return channel.spectrum_regions

    def _cosines(self):
        """(bins, 2): the cosine range of each bin."""
        return np.concatenate([np.tile([lo, hi], (len(edges) - 1, 1)) for lo, hi, edges in self.bins.slices])

    def _density(self, channel):
        if self.convention == "raw" and channel.spectrum_raw is not None:
            return channel.spectrum_raw
        return channel.spectrum

    def _full(self, parameters):
        parameters = dict(parameters or {})
        heights = np.array(self.flux.default_heights(), float)
        for key in self.flux_names:
            if key in parameters:
                heights[key[1]] = parameters.pop(key)
        if np.any(heights < 0) or not np.any(heights > 0):
            raise ValueError("Flux heights must be non-negative and not all zero")
        unknown = set(parameters) - set(self.parameters)
        if unknown:
            raise KeyError(f"Unknown parameters: {sorted(unknown)}")
        return {**self.parameters, **parameters}, heights

    def _active(self, energy):
        """Bins a density channel can reach at this beam energy (E'_lo < E), padded to a multiple of 8 bins with
        the last of them so that a channel compiles for a few shapes only; None when there is none."""
        lower = self.bins.lower_eprime()
        index = np.flatnonzero(lower < energy) if self.prune else np.arange(self.bins.count)
        if not len(index):
            return None, 0
        size = min(self.bins.count, -(-len(index) // 8) * 8)
        return np.concatenate([index, np.full(size - len(index), index[-1])]), len(index)

    def _bins_at(self, channel, values, energy, order, window=False):
        """The channel's integral over every bin at one beam energy, GeV^-2 per nucleus, shape (bins,)."""
        if channel.spectrum is not None:
            active, used = self._active(energy)
            if active is None:
                return jnp.zeros(self.bins.count)
            eprime, cosine, weights = (a[active] for a in self._rule(order))
            if self.prune:
                # A point density is zero from E' = E on (the energy transfer is positive): the part of a bin above E
                # is left out and the bin's points placed in the rest, so that the edge is not inside the rule.
                low, high = self.bins.lower_eprime()[active], self.bins.upper_eprime()[active]
                shrink = (np.minimum(high, energy) - low) / (high - low)
                eprime = low[:, None] + (eprime - low[:, None]) * shrink[:, None]
                weights = weights * shrink[:, None]
            density = self._density(channel)(values, energy, jnp.asarray(eprime.ravel()), jnp.asarray(cosine.ravel()))
            sums = jnp.sum(density.reshape(len(active), -1) * jnp.asarray(weights), axis=1)
            return jnp.zeros(self.bins.count).at[active[:used]].set(sums[:used])
        # bins that start above the end of the line (E' <= E + M_n - M_p on a free neutron, E' < E otherwise) are
        # kinematic zeros; for QE on a nucleus also those outside the window of qe_reachable
        reach = self.bins.lower_eprime() < energy + 0.01 if self.prune else np.ones(self.bins.count, bool)
        if self.prune and window:
            reach &= qe_reachable(energy, self.bins, QE_MOMENTUM_MAX, QE_MARGIN)
        regions = self._regions(channel)
        if regions is not None:         # every reachable bin in one call: the channel shares its per-energy work
            index = np.flatnonzero(reach)
            if not len(index):
                return jnp.zeros(self.bins.count)
            boxes = np.column_stack([self.bins.lower_eprime(), self.bins.upper_eprime(), self._cosines()])[index]
            return jnp.zeros(self.bins.count).at[index].set(jnp.ravel(regions(values, energy, jnp.asarray(boxes))))
        parts, start = [], 0
        for (lo, hi, _), edges in zip(self.bins.slices, self.bins.eprime):
            mask = reach[start:start + len(edges) - 1]
            start += len(edges) - 1
            if not window:
                # a whole slice per call: a channel compiled for its edges' shape is not compiled again for each prefix
                parts.append(jnp.ravel(self._bins(channel)(values, energy, jnp.asarray(edges), jnp.asarray([lo, hi])))
                             if mask.any() else jnp.zeros(len(edges) - 1))
                continue
            i = 0
            while i < len(mask):            # one call per run of reachable bins
                j = i
                while j < len(mask) and mask[j] == mask[i]:
                    j += 1
                if mask[i]:
                    parts.append(jnp.ravel(self._bins(channel)(values, energy, jnp.asarray(edges[i:j + 1]), jnp.asarray([lo, hi]))))
                else:
                    parts.append(jnp.zeros(j - i))
                i = j
        return jnp.concatenate(parts)

    @staticmethod
    def _map(function, energies, threads, costs=None):
        """[function(e) for e in energies], from ``threads`` threads when more than one. The energies are
        independent; XLA runs the calls of different threads on different cores (a nuclear QE bin integral uses
        one core, a RES or DIS fold several) and JAX compiles a program once when threads ask for it together.
        The energies are started in decreasing order of ``costs`` (the longest first), so that no long one is left
        for the end; the results are in the order of ``energies``."""
        if threads <= 1 or len(energies) < 2:
            return [function(e) for e in energies]
        order = np.argsort(-np.asarray(costs, float), kind="stable") if costs is not None else np.arange(len(energies))
        with ThreadPoolExecutor(min(threads, len(energies))) as pool:
            futures = {int(i): pool.submit(function, energies[i]) for i in order}
            return [futures[i].result() for i in range(len(energies))]

    def _first_alone(self, key, run):
        """run(), holding a lock the first time ``key`` (a channel's program shape) is met. Threads that meet the same
        new program wait for one compilation; different new programs would compile at once, each with the memory of
        a compilation (several GB for a forward-mode RES fold), so they compile one after another while the threads
        with compiled work go on."""
        if key in self._compiled:
            return run()
        with self._compile_lock:
            if key not in self._compiled:          # another thread may have compiled it while this one waited
                out = run()
                self._compiled.add(key)
                return out
        return run()

    def _shape(self, channel, energy):
        """What sets the shape of a channel's program at this energy: the padded number of bins of a density."""
        return len(self._active(energy)[0]) if channel.spectrum is not None and self._active(energy)[0] is not None else None

    def _cost(self, channel, energy, window):
        """The number of bins a channel evaluates at this energy, as the layer prunes them."""
        if not self.prune:
            return self.bins.count
        if channel.spectrum is not None:
            return int(np.sum(self.bins.lower_eprime() < energy))
        reach = self.bins.lower_eprime() < energy + 0.01
        if window:
            reach &= qe_reachable(energy, self.bins, QE_MOMENTUM_MAX, QE_MARGIN)
        return int(np.sum(reach))

    def _nodes(self, energy_order):
        """(energies, weights, basis) with int phi s dE = heights . basis . (weights s(energies)); with panels the
        basis is panel_weights' M and the weights are one."""
        if self.panels:
            energies, M = panel_weights(self.flux, self.breaks, energy_order)
            return energies, np.ones(len(energies)), M
        energies, weights = energy_rule(self.breaks, energy_order)
        basis = self.flux.basis(energies)                      # (heights, nodes)
        return energies, weights, basis

    def _finish(self, integrals, heights, basis, weights, factor):
        """integrals (heights, bins, ...) -> the observable for these heights, and the flux normalisation."""
        norm = float(heights @ (basis @ weights)) if self.flux.normalised else 1.
        out = np.tensordot(heights, integrals, axes=(0, 0)) / norm * factor
        if self.per_width:
            out = out / self.bins.widths().reshape((-1,) + (1,) * (out.ndim - 1))
        return out, norm

    # ------------------------------------------------------------ predictions

    def integrals(self, parameters=None, names=(), *, energy_order=None, bin_order=None, together=False, scales=True):
        """{(ion code, generator): (A, dA)}: A (flux basis functions, bins) = sum over energy nodes of weight x basis
        x bin integral (GeV^-2 per nucleus), dA its derivative over the parameters ``names`` (basis, bins, names)."""
        full, _ = self._full(parameters)
        names = tuple(names)
        energies, weights, basis = self._nodes(energy_order or self.energy_order)
        out = {}
        for pdg, _, model, channels in self.models:
            for name, channel in channels.items():
                moving = tuple(k for k in names if k in channel.parameters)
                undefined = [k for k in moving if k not in channel.differentiable]
                if undefined:
                    raise ValueError(f"{name} depends on {undefined} but defines no derivative for them")
                free = tuple(k for k in moving if scales and k in channel.scales and full[k] != 0)
                traced = tuple(k for k in moving if k not in free)
                fixed = {k: full[k] for k in channel.parameters if k not in traced}
                window = (pdg, name) in self._windowed
                order = max(bin_order or self.bin_order, self.bin_orders.get(name, 0))
                started = time.perf_counter()
                A = np.zeros((basis.shape[0], self.bins.count))
                dA = np.zeros((basis.shape[0], self.bins.count, len(names)))
                # In GENIE's events a channel whose spline is zero at an energy gives no lepton there; a channel
                # without a separate raw fold is the same in both conventions. Such energies are skipped (the zero
                # is a threshold of fixed masses, so its derivative is zero too).
                closed = np.zeros(len(energies), bool)
                if self.prune and channel.spectrum is not None and (self.convention == "event" or channel.spectrum_raw is None):
                    closed = np.asarray(channel.sigma({k: full[k] for k in channel.parameters}, jnp.asarray(energies))) == 0
                live = [i for i in range(len(energies)) if np.any(basis[:, i]) and not closed[i]]

                def compute(energy, channel=channel, fixed=fixed, traced=traced, order=order, window=window):
                    """(value, derivative columns or None) of the channel's bins at one energy, as numpy."""
                    if not traced:
                        return np.asarray(self._bins_at(channel, fixed, energy, order, window)), None
                    vector = jnp.asarray([full[k] for k in traced], jnp.float64)

                    def function(vector):
                        return self._bins_at(channel, {**fixed, **{k: vector[i] for i, k in enumerate(traced)}}, energy, order, window)

                    if together:
                        def with_value(v):
                            out = function(v)
                            return out, out

                        columns, value = jax.jacfwd(with_value, has_aux=True)(vector)
                        return np.asarray(value), np.asarray(columns)
                    passes = [jax.jvp(function, (vector,), (jnp.zeros(len(traced)).at[i].set(1.),)) for i in range(len(traced))]
                    return np.asarray(passes[0][0]), np.stack([np.asarray(t) for _, t in passes], axis=-1)

                def evaluate(energy, pdg=pdg, name=name, channel=channel, traced=traced, order=order, compute=compute):
                    """compute(energy), the first call of each program shape alone (see _first_alone)."""
                    key = (pdg, name, traced, together, order, self._shape(channel, energy))
                    return self._first_alone(key, lambda: compute(energy))

                # every energy is evaluated on its own; the sums below run in the order of the energies either way
                threads = self.threads if channel.spectrum is not None else self.bin_threads
                costs = [self._cost(channel, float(energies[i]), window) for i in live] if threads > 1 else None
                results = self._map(evaluate, [float(energies[i]) for i in live], threads, costs)
                for i, (value, columns) in zip(live, results):
                    weight, column = weights[i], basis[:, i]
                    for j, key in enumerate(traced):
                        dA[:, :, names.index(key)] += np.outer(weight * column, columns[:, j])
                    A += np.outer(weight * column, value)
                for key in free:
                    dA[:, :, names.index(key)] = A / full[key]
                if np.isnan(A).any() or np.isnan(dA).any():
                    raise FloatingPointError(f"{name} on {pdg}: not a number in {int(np.isnan(A).any(axis=0).sum())} bins or their "
                                             f"derivative. A grouped fold gives NaN where a nucleon reaches more W panels than its window.")
                out[(pdg, name)] = (A, dA)
                self.seconds[(pdg, name)] = time.perf_counter() - started
                if self.verbose:
                    print(f"  {pdg} {name}: {self.seconds[(pdg, name)]:.1f} s", flush=True)
        return out, (energies, weights, basis)

    def value(self, parameters=None, **orders):
        """The observable in every bin, with its channels and nuclei."""
        return self.value_and_jacobian((), parameters, **orders)[0]

    def jacobian(self, names, parameters=None, **options):
        return self.value_and_jacobian(names, parameters, **options)[1]

    def value_and_jacobian(self, names, parameters=None, *, energy_order=None, bin_order=None, together=False, scales=True):
        """The observable and its derivative over ``names``: tune parameters (forward mode, channel by channel, one
        energy node at a time) and flux heights ("flux", i) (exact, from the same integrals)."""
        names = tuple(names)
        if len(set(names)) != len(names):
            raise ValueError("The parameters of a Jacobian must be distinct")
        flux_columns = [n for n in names if n in self.flux_names]
        physics = tuple(n for n in names if n not in self.flux_names)
        unknown = set(physics) - set(self.parameters)
        if unknown:
            raise KeyError(f"Unknown parameters: {sorted(unknown)}")
        _, heights = self._full(parameters)
        integrals, (_, weights, basis) = self.integrals(parameters, physics, energy_order=energy_order, bin_order=bin_order,
                                                       together=together, scales=scales)
        b = basis @ weights
        channels = {name: np.zeros(self.bins.count) for name in self.channels}
        nuclei = {pdg: np.zeros(self.bins.count) for pdg, *_ in self.models}
        dchannels = {name: np.zeros((self.bins.count, len(names))) for name in self.channels}
        counts = {pdg: count for pdg, count, *_ in self.models}
        for (pdg, name), (A, dA) in integrals.items():
            factor = counts[pdg] / self.target.per * E38_CM2_PER_GEV2
            value, norm = self._finish(A, heights, basis, weights, factor)
            channels[name] += value
            nuclei[pdg] += value
            derivative = np.zeros((self.bins.count, len(names)))
            if physics:
                derivative[:, [names.index(k) for k in physics]] = self._finish(dA, heights, basis, weights, factor)[0]
            raw = factor * (heights @ A) / norm             # before the division by the widths
            for key in flux_columns:
                j = key[1]
                # d/dh_j of factor h.A / h.b: factor A_j / h.b - (factor h.A / h.b) b_j / h.b
                column = factor * A[j] / norm - (raw * b[j] / norm if self.flux.normalised else 0.)
                derivative[:, names.index(key)] = column / self.bins.widths() if self.per_width else column
            dchannels[name] += derivative
        total = sum(channels.values())
        return Prediction(total, channels, nuclei), Jacobian(names, sum(dchannels.values()), dchannels)

    def quadrature_check(self, parameters=None):
        """The observable at the working orders and with each order doubled in turn: the largest change of a bin
        relative to the largest bin, for the energy rule and for the bin rule."""
        base = self.value(parameters).total
        energy = self.value(parameters, energy_order=2 * self.energy_order).total
        bins = self.value(parameters, bin_order=2 * self.bin_order).total
        scale = np.max(np.abs(base))
        return dict(value=base, energy=energy, bins=bins,
                    energy_change=float(np.max(np.abs(energy - base)) / scale),
                    bin_change=float(np.max(np.abs(bins - base)) / scale))

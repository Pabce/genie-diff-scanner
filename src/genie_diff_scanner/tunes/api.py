"""Total cross sections of a whole GENIE tune as one differentiable function.

A tune is a list of generators (QEL-CC, RES-NC, ...). Each one is built by a
module in ``genie_diff_scanner.tunes.channels`` into a :class:`Channel`: a pure function
``sigma(parameters, energies)`` in GeV^-2 per target together with the nominal
values of the XML parameters it depends on. :class:`TuneModel` sums them and
differentiates the sum.

Parameter names are GENIE's XML keys (``QEL-Ma``, ``Wcut``, ``CKM-Vud``). A key
that several channels resolve to the same value is one coordinate of the tune.
A builder must rename a key (``<Algorithm>/<Config>:<key>``) if its channel
resolves it to a different value from the common one.
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import Callable, Mapping

import jax
import jax.numpy as jnp
import numpy as np

from .resolve import ResolvedTune, resolve_tune

# generator name -> module in genie_diff_scanner.tunes.channels that builds it
REGISTRY = {
    "QEL-CC": "qe", "QEL-NC": "qe",
    "MEC-CC": "mec", "MEC-NC": "mec",
    "RES-CC": "res", "RES-NC": "res",
    "DIS-CC": "dis", "DIS-NC": "dis", "DIS-CC-CHARM": "dis",
    "COH-CC-PION": "small", "COH-NC-PION": "small", "QEL-CC-CHARM": "small",
    "QEL-CC-LAMBDA": "small", "NUE-EL": "small", "IMD": "small", "IMD-ANH": "small",
    "DFR-CC": "small", "DFR-NC": "small",
    "QEL-EM": "qe_susav2", "MEC-EM": "mec_susav2", "RES-EM": "res", "DIS-EM": "dis",
}


@dataclass(frozen=True)
class Channel:
    """One generator of a tune for a fixed probe and target.

    ``sigma(parameters, energies)`` takes a mapping with exactly the keys of
    ``parameters`` and a one-dimensional array of energies in GeV, and returns
    the total cross section in GeV^-2 per target at each energy. It must be a
    pure JAX function of the parameter values. ``differentiable`` names the
    parameters whose derivative is defined; the rest are held at nominal.

    Lepton spectra (docs/SPECTRA.md), optional:
    ``spectrum(parameters, energy, eprime, cosine)``: the point density
    d2sigma/dE' dcos(theta_l) in GeV^-3 per target at a scalar beam energy and
    arrays of outgoing-lepton total energy and cosine of one shape.
    ``spectrum_bins(parameters, energy, eprime_edges, cosine_edges)``: integrals
    over the (n_E', n_cos) grid of bins, GeV^-2 per target, for channels with no
    point density (or to override the generic bin quadrature).
    Both are in GENIE's event convention (docs/OBSERVABLES.md): the lepton
    spectrum of its events, at the rate of its spline.
    ``spectrum_raw``: the plain average over nuclear states, with the signature
    of ``spectrum``, where that is another function (resonance production and
    deep inelastic scattering on a nucleus); None where the two coincide.
    ``spectrum_bins_raw``: the same for ``spectrum_bins`` (nucleon-averaged QE
    on a nucleus, whose events are normalised radius by radius).
    ``spectrum_regions(parameters, energy, regions)`` and ``spectrum_regions_raw``:
    the integrals over any list of lab regions, ``regions`` of shape (n, 4) with
    rows (E'_lo, E'_hi, cos_lo, cos_hi), shape (n,); the same numbers as
    ``spectrum_bins`` over each region, for a channel that shares work across
    the bins of one energy (the per-radius totals of the QE event convention).

    ``scales`` names the parameters that multiply the whole channel: ``sigma``
    and every spectrum are proportional to them, so the derivative with
    respect to one is the value over it and needs no differentiation.
    """
    name: str
    probe: int
    target: int
    algorithm: str
    parameters: Mapping[str, float]
    sigma: Callable
    differentiable: tuple = ()
    notes: tuple = ()
    spectrum: Callable | None = None
    spectrum_bins: Callable | None = None
    spectrum_raw: Callable | None = None
    scales: tuple = ()
    spectrum_bins_raw: Callable | None = None
    spectrum_regions: Callable | None = None
    spectrum_regions_raw: Callable | None = None


class Unsupported(NotImplementedError):
    """The tune selects a model or configuration this library does not implement."""


def build_channel(tune, generator, probe, target, *, accuracy=1e-3):
    """Build one generator. Returns None when GENIE itself produces nothing for
    this probe and target (for example hyperon production by neutrinos)."""
    if generator not in REGISTRY:
        raise Unsupported(f"No channel module for generator {generator}")
    module = importlib.import_module(f"genie_diff_scanner.tunes.channels.{REGISTRY[generator]}")
    return module.build(tune, generator, probe, target, accuracy=accuracy)


@dataclass
class TuneModel:
    tune: ResolvedTune
    probe: int
    target: int
    channels: dict
    absent: tuple = ()                      # generators GENIE does not produce here
    unsupported: dict = field(default_factory=dict)   # generator -> reason

    def __post_init__(self):
        merged = {}
        for channel in self.channels.values():
            for key, value in channel.parameters.items():
                if key in merged and merged[key] != value:
                    raise ValueError(f"{key} resolves to {merged[key]} and {value}; "
                                     f"channel {channel.name} must namespace it")
                merged[key] = value
        self.parameters = merged
        self.differentiable = tuple(sorted({k for c in self.channels.values() for k in c.differentiable}))

    def _split(self, parameters):
        unknown = set(parameters) - set(self.parameters)
        if unknown:
            raise KeyError(f"Unknown parameters: {sorted(unknown)}")
        full = dict(self.parameters)
        full.update(parameters)
        return full

    def components(self, parameters=None, energies=(1.0,)):
        """Cross section of each channel, GeV^-2 per target, shape (N,) each."""
        full = self._split(parameters or {})
        energies = jnp.asarray(energies, dtype=jnp.float64)
        return {name: channel.sigma({k: full[k] for k in channel.parameters}, energies)
                for name, channel in self.channels.items()}

    def total(self, parameters=None, energies=(1.0,)):
        parts = self.components(parameters, energies)
        return sum(parts.values())

    def _channel_tangent(self, channel, full, energies, tangent):
        """Directional derivative of one channel along {parameter: rate}.

        Every differentiable parameter of the channel is passed as a traced
        input, with a zero rate for those that are not moving. The compiled
        program is then the same whichever parameter moves, so a Jacobian
        compiles each channel once. Tracing only the moving parameters instead
        compiles and keeps a separate program per parameter (about 1 GB each
        for Nieves QE).
        """
        moving = tuple(k for k in tangent if k in channel.parameters)
        if not moving:
            return None
        undefined = [k for k in moving if k not in channel.differentiable]
        if undefined:
            raise ValueError(f"{channel.name} depends on {undefined} but defines no derivative for them")
        keys = tuple(channel.differentiable)
        fixed = {k: full[k] for k in channel.parameters if k not in keys}
        point = tuple(jnp.asarray(full[k], jnp.float64) for k in keys)
        rates = tuple(jnp.asarray(tangent.get(k, 0.0), jnp.float64) for k in keys)

        def function(*values):
            return channel.sigma({**fixed, **dict(zip(keys, values))}, energies)
        return jax.jvp(function, point, rates)[1]

    def jvp(self, tangent, parameters=None, energies=(1.0,)):
        """Derivative of the total along ``tangent`` = {parameter: rate}, shape (N,).

        One forward pass per channel that depends on a moving parameter, so the
        memory needed is that of the largest single channel. A channel that
        depends on a parameter without a defined derivative raises: it is never
        silently treated as constant.
        """
        full = self._split(parameters or {})
        unknown = set(tangent) - set(self.parameters)
        if unknown:
            raise KeyError(f"Unknown parameters: {sorted(unknown)}")
        energies = jnp.asarray(energies, dtype=jnp.float64)
        total = jnp.zeros(energies.shape)
        for channel in self.channels.values():
            part = self._channel_tangent(channel, full, energies, tangent)
            if part is not None:
                total = total + part
        return total

    # ------------------------------------------------------------ spectra

    def _spectrum_of(self, channel, values, energy, eprime, cosine, convention="event"):
        if convention not in ("event", "raw"):
            raise ValueError(f"convention must be 'event' or 'raw', not {convention!r}")
        if channel.spectrum is None:
            raise Unsupported(f"{channel.name} ({channel.algorithm}) has no point density"
                              + ("; use spectrum_bins" if channel.spectrum_bins is not None else ""))
        if convention == "raw" and channel.spectrum_raw is not None:
            return channel.spectrum_raw(values, energy, eprime, cosine)
        return channel.spectrum(values, energy, eprime, cosine)

    def spectrum(self, parameters=None, energy=1.0, eprime=(0.5,), cosine=(0.5,), convention="event"):
        """Point density d2sigma/dE' dcos of each channel, GeV^-3 per target.

        ``eprime`` (total lepton energy, GeV) and ``cosine`` are arrays of one
        shape; ``energy`` is the beam energy. A channel without a point density
        raises Unsupported; it is never left out silently.

        ``convention`` is "event", the spectrum of GENIE's events (docs/OBSERVABLES.md),
        or "raw", the plain average over nuclear states where the two differ
        (resonance production and deep inelastic scattering on a nucleus).
        """
        full = self._split(parameters or {})
        energy = jnp.asarray(energy, dtype=jnp.float64)
        eprime, cosine = jnp.broadcast_arrays(jnp.asarray(eprime, jnp.float64), jnp.asarray(cosine, jnp.float64))
        return {name: self._spectrum_of(channel, {k: full[k] for k in channel.parameters}, energy, eprime, cosine, convention)
                for name, channel in self.channels.items()}

    def spectrum_bins(self, parameters=None, energy=1.0, eprime_edges=(0.2, 0.6), cosine_edges=(0.0, 1.0), order=8,
                      convention="event"):
        """Integral of each channel over the grid of (E', cos) bins, shape (n_E', n_cos), GeV^-2 per target.

        A channel's own ``spectrum_bins`` is used when it has one; otherwise its
        point density is integrated over each bin with an ``order`` x ``order``
        Gauss-Legendre rule (enough for smooth densities; a density with an
        edge inside a bin needs a finer grid of bins). ``convention`` as in ``spectrum``.
        """
        full = self._split(parameters or {})
        energy = jnp.asarray(energy, dtype=jnp.float64)
        e_edges, c_edges = jnp.asarray(eprime_edges, jnp.float64), jnp.asarray(cosine_edges, jnp.float64)
        out = {}
        for name, channel in self.channels.items():
            values = {k: full[k] for k in channel.parameters}
            if channel.spectrum_bins is not None:
                bins = channel.spectrum_bins_raw if convention == "raw" and channel.spectrum_bins_raw is not None else channel.spectrum_bins
                out[name] = bins(values, energy, e_edges, c_edges)
            else:
                out[name] = _bin_quadrature(lambda e, c: self._spectrum_of(channel, values, energy, e, c, convention),
                                            e_edges, c_edges, order)
        return out

    def spectrum_jvp(self, tangent, parameters=None, energy=1.0, eprime=(0.5,), cosine=(0.5,), convention="event"):
        """Directional derivative of the summed point density along {parameter: rate}.

        One forward pass per channel that depends on a moving parameter, as for
        ``jvp``; a dependence without a defined derivative raises. ``convention`` as in ``spectrum``.
        """
        full = self._split(parameters or {})
        unknown = set(tangent) - set(self.parameters)
        if unknown:
            raise KeyError(f"Unknown parameters: {sorted(unknown)}")
        energy = jnp.asarray(energy, dtype=jnp.float64)
        eprime, cosine = jnp.broadcast_arrays(jnp.asarray(eprime, jnp.float64), jnp.asarray(cosine, jnp.float64))
        total = jnp.zeros(eprime.shape)
        for channel in self.channels.values():
            moving = tuple(k for k in tangent if k in channel.parameters)
            if not moving:
                continue
            undefined = [k for k in moving if k not in channel.differentiable]
            if undefined:
                raise ValueError(f"{channel.name} depends on {undefined} but defines no derivative for them")
            keys = tuple(channel.differentiable)
            fixed = {k: full[k] for k in channel.parameters if k not in keys}
            point = tuple(jnp.asarray(full[k], jnp.float64) for k in keys)
            rates = tuple(jnp.asarray(tangent.get(k, 0.0), jnp.float64) for k in keys)

            def function(*values, channel=channel, fixed=fixed, keys=keys):
                return self._spectrum_of(channel, {**fixed, **dict(zip(keys, values))}, energy, eprime, cosine, convention)
            total = total + jax.jvp(function, point, rates)[1]
        return total

    def jacobian(self, wrt, parameters=None, energies=(1.0,)):
        """d total / d parameter, shape (N, len(wrt)).

        Computed one parameter and one channel at a time by forward-mode
        autodiff. Differentiating every channel with respect to every parameter
        in a single pass needs several times more memory for no gain, because
        most parameters reach only one or two channels.
        """
        return jnp.stack([self.jvp({key: 1.0}, parameters, energies) for key in wrt], axis=-1)


def _bin_quadrature(density, e_edges, c_edges, order):
    """Gauss-Legendre integral of density(e, c) over every bin of the grid, shape (n_e, n_c)."""
    x, w = np.polynomial.legendre.leggauss(order)
    x, w = jnp.asarray((x + 1) / 2), jnp.asarray(w / 2)
    e_lo, e_w = e_edges[:-1], jnp.diff(e_edges)
    c_lo, c_w = c_edges[:-1], jnp.diff(c_edges)
    e = e_lo[:, None] + e_w[:, None] * x[None, :]                  # (n_e, order)
    c = c_lo[:, None] + c_w[:, None] * x[None, :]                  # (n_c, order)
    grid_e = jnp.broadcast_to(e[:, None, :, None], (e.shape[0], c.shape[0], order, order))
    grid_c = jnp.broadcast_to(c[None, :, None, :], grid_e.shape)
    values = density(grid_e.reshape(-1), grid_c.reshape(-1)).reshape(grid_e.shape)
    weights = (e_w[:, None, None, None] * w[None, None, :, None]) * (c_w[None, :, None, None] * w[None, None, None, :])
    return jnp.sum(values * weights, axis=(2, 3))


def build_tune(name, probe, target, *, generators=None, config_root=None, accuracy=1e-3, strict=True):
    """Build every generator of a tune's Default list for one probe and target.

    With ``strict`` a generator the library cannot build raises; otherwise it is
    recorded in ``TuneModel.unsupported`` and left out of the total.
    """
    if not jax.config.x64_enabled:
        raise RuntimeError("genie_diff_scanner.tunes needs JAX x64: jax.config.update('jax_enable_x64', True)")
    tune = name if isinstance(name, ResolvedTune) else resolve_tune(name, config_root)
    wanted = tuple(generators) if generators else tune.generators("Default")
    channels, absent, unsupported = {}, [], {}
    for generator in wanted:
        try:
            channel = build_channel(tune, generator, probe, target, accuracy=accuracy)
        except Unsupported as error:
            if strict:
                raise
            unsupported[generator] = str(error)
            continue
        if channel is None:
            absent.append(generator)
        else:
            channels[generator] = channel
    return TuneModel(tune, probe, target, channels, tuple(absent), unsupported)

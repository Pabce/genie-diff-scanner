"""Total cross sections of a whole GENIE tune as one differentiable function.

A tune is a list of generators (QEL-CC, RES-NC, ...). Each one is built by a
module in ``diff_xsec.tunes.channels`` into a :class:`Channel`: a pure function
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

from .resolve import ResolvedTune, resolve_tune

# generator name -> module in diff_xsec.tunes.channels that builds it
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
    """
    name: str
    probe: int
    target: int
    algorithm: str
    parameters: Mapping[str, float]
    sigma: Callable
    differentiable: tuple = ()
    notes: tuple = ()


class Unsupported(NotImplementedError):
    """The tune selects a model or configuration this library does not implement."""


def build_channel(tune, generator, probe, target, *, accuracy=1e-3):
    """Build one generator. Returns None when GENIE itself produces nothing for
    this probe and target (for example hyperon production by neutrinos)."""
    if generator not in REGISTRY:
        raise Unsupported(f"No channel module for generator {generator}")
    module = importlib.import_module(f"diff_xsec.tunes.channels.{REGISTRY[generator]}")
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

    def jacobian(self, wrt, parameters=None, energies=(1.0,)):
        """d total / d parameter, shape (N, len(wrt)).

        Computed one parameter and one channel at a time by forward-mode
        autodiff. Differentiating every channel with respect to every parameter
        in a single pass needs several times more memory for no gain, because
        most parameters reach only one or two channels.
        """
        return jnp.stack([self.jvp({key: 1.0}, parameters, energies) for key in wrt], axis=-1)


def build_tune(name, probe, target, *, generators=None, config_root=None, accuracy=1e-3, strict=True):
    """Build every generator of a tune's Default list for one probe and target.

    With ``strict`` a generator the library cannot build raises; otherwise it is
    recorded in ``TuneModel.unsupported`` and left out of the total.
    """
    if not jax.config.x64_enabled:
        raise RuntimeError("diff_xsec.tunes needs JAX x64: jax.config.update('jax_enable_x64', True)")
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

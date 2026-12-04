"""Lepton observables on a tune: predictions to set against a measurement (docs/OBSERVABLES.md).

This first part holds what an inclusive electron spectrum needs:

- ``Target``: nuclei with their numbers and an explicit normalisation (per nucleus, per nucleon, ...);
- ``Points``: beam energy, scattering angle and outgoing-lepton energy of each point;
- ``PointSpectrum``: d2sigma/dOmega dE' at the points in nb/(sr GeV) per unit of the target, every
  generator of the tune summed, with the channel breakdown, a directional derivative and the Jacobian
  over a chosen set of parameters.

The spectra are in GENIE's event convention unless ``convention="raw"`` is asked for. A point is a point:
nothing is averaged over a bin or an acceptance here. Bins in the lepton variables and a flux average are to
sit beside ``PointSpectrum`` on the same ``Target`` and the same per-energy evaluation.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..models.tensor_em import GEV2_TO_NB
from ..tunes import Unsupported, build_tune

# d2sigma/dOmega dE' in nb/(sr GeV) from d2sigma/dE' dcos in GeV^-3: an unpolarised cross section does not
# depend on the azimuth, so dOmega = 2 pi dcos.
NB_PER_SR_GEV = GEV2_TO_NB / (2 * np.pi)


class Target(NamedTuple):
    """What a cross section is quoted for: the nuclei in one unit of the target, and the number of units
    (nuclei, nucleons, molecules) their sum is divided by. Nothing is converted implicitly."""
    nuclei: tuple            # ((ion PDG code, how many), ...)
    per: float               # the sum over the nuclei is divided by this
    unit: str                # what one unit is, for labels

    @classmethod
    def nucleus(cls, pdg):
        """One nucleus, cross section per nucleus."""
        return cls(((int(pdg), 1.0),), 1.0, "nucleus")

    @classmethod
    def per_nucleon(cls, pdg):
        """One nucleus, cross section per nucleon (A from the ion code 10LZZZAAAI)."""
        return cls(((int(pdg), 1.0),), float((int(pdg) // 10) % 1000), "nucleon")


class Points(NamedTuple):
    """Lepton points: beam energy (GeV), cosine of the scattering angle, total energy of the outgoing lepton (GeV)."""
    energy: np.ndarray
    cosine: np.ndarray
    eprime: np.ndarray

    @classmethod
    def from_energy_transfer(cls, energy, theta_degrees, omega):
        """Points given as (E, theta, omega): E' = E - omega."""
        energy, theta, omega = np.broadcast_arrays(np.asarray(energy, float), np.asarray(theta_degrees, float), np.asarray(omega, float))
        return cls(energy.copy(), np.cos(np.radians(theta)), energy - omega)


class Prediction(NamedTuple):
    total: np.ndarray        # (points,)
    channels: dict           # generator -> (points,)


class Jacobian(NamedTuple):
    names: tuple             # the parameters, in the order of the last axis
    total: np.ndarray        # (points, parameters)
    channels: dict           # generator -> (points, parameters)


class PointSpectrum:
    """d2sigma/dOmega dE' at lepton points, in nb/(sr GeV) per unit of the target.

    The points are evaluated one beam energy at a time, each energy in one call per channel; the groups are
    padded to one length so that a channel compiles once. ``parameters`` are the tune's nominal values (those
    of every channel of every nucleus); ``differentiable`` names the ones with a declared derivative.
    """

    def __init__(self, tune, probe, target, points, *, convention="event", generators=None, accuracy=1e-3, strict=True):
        if convention not in ("event", "raw"):
            raise ValueError(f"convention must be 'event' or 'raw', not {convention!r}")
        self.target, self.points, self.convention = target, points, convention
        self.models = [(count, build_tune(tune, probe, pdg, generators=generators, accuracy=accuracy, strict=strict))
                       for pdg, count in target.nuclei]
        self.parameters = {}
        for _, model in self.models:
            for key, value in model.parameters.items():
                if self.parameters.setdefault(key, value) != value:
                    raise ValueError(f"{key} has the values {self.parameters[key]} and {value} on two nuclei of the target")
        self.differentiable = tuple(sorted({key for _, model in self.models for key in model.differentiable}))
        self.channels = tuple(dict.fromkeys(name for _, model in self.models for name in model.channels))
        for _, model in self.models:
            for name, channel in model.channels.items():
                if channel.spectrum is None:
                    raise Unsupported(f"{name} ({channel.algorithm}) on {model.target} has no point density")
        # one group per beam energy, padded with its last point to the length of the longest
        energy = np.asarray(points.energy, float)
        self._groups = []
        longest = max(int(np.sum(energy == value)) for value in np.unique(energy))
        for value in np.unique(energy):
            index = np.flatnonzero(energy == value)
            padded = np.concatenate([index, np.full(longest - len(index), index[-1])])
            self._groups.append((float(value), index, np.asarray(points.eprime, float)[padded], np.asarray(points.cosine, float)[padded]))

    # ------------------------------------------------------------ helpers

    def _full(self, parameters):
        unknown = set(parameters or {}) - set(self.parameters)
        if unknown:
            raise KeyError(f"Unknown parameters: {sorted(unknown)}")
        return {**self.parameters, **(parameters or {})}

    def _density(self, channel):
        if self.convention == "raw" and channel.spectrum_raw is not None:
            return channel.spectrum_raw
        return channel.spectrum

    def _assemble(self, per_channel, shape, names=None):
        """Sum the nuclei and scatter the groups back to the order of the points. ``names`` are the parameters
        of a Jacobian's last axis, to say which derivative failed."""
        channels = {name: np.zeros((len(self.points.energy),) + shape) for name in self.channels}
        for (count, model), groups in zip(self.models, per_channel):
            factor = count / self.target.per * NB_PER_SR_GEV
            for name, parts in groups.items():
                for (_, index, _, _), values in zip(self._groups, parts):
                    channels[name][index] += factor * np.asarray(values)[:len(index)]
        for name, values in channels.items():
            failed = int(np.isnan(values.reshape(len(values), -1)).any(axis=1).sum())
            columns = [key for key, column in zip(names or (), np.moveaxis(values, -1, 0)) if np.isnan(column).any()]
            if failed and columns:
                # a derivative that does not exist is not a zero either
                raise FloatingPointError(f"{name}: the derivative with respect to {', '.join(columns)} is not a number at {failed} of "
                                         f"{len(values)} points. A channel may define a derivative on "
                                         f"one branch of a parameter only: see its notes.")
            if failed:
                # a failed quadrature is not a zero: say so instead of handing NaN to a fit
                raise FloatingPointError(f"{name}: not a number at {failed} of {len(values)} points. A fold at accuracy 1e-2 gives "
                                         f"NaN where a nucleon reaches more W panels than its rule holds; ask for accuracy 1e-3.")
        return sum(channels.values()), channels

    # ------------------------------------------------------------ predictions

    def value(self, parameters=None):
        """The prediction at every point and its channels."""
        full = self._full(parameters)
        per_channel = []
        for _, model in self.models:
            groups = {}
            for name, channel in model.channels.items():
                values = {key: full[key] for key in channel.parameters}
                groups[name] = [self._density(channel)(values, energy, eprime, cosine) for energy, _, eprime, cosine in self._groups]
            per_channel.append(groups)
        return Prediction(*self._assemble(per_channel, ()))

    def _moving(self, channel, names):
        """The requested parameters this channel depends on; all must have a declared derivative."""
        moving = tuple(key for key in names if key in channel.parameters)
        undefined = [key for key in moving if key not in channel.differentiable]
        if undefined:
            raise ValueError(f"{channel.name} depends on {undefined} but defines no derivative for them")
        return moving

    def jvp(self, tangent, parameters=None):
        """Derivative of the prediction along ``tangent`` = {parameter: rate}, with its channels."""
        jacobian = self.jacobian(tuple(tangent), parameters)
        rates = np.asarray([tangent[name] for name in jacobian.names], float)
        return Prediction(jacobian.total @ rates, {name: values @ rates for name, values in jacobian.channels.items()})

    def jacobian(self, names, parameters=None, *, together=False, scales=True):
        """d prediction / d parameter for the parameters ``names``, shape (points, len(names)), with its channels.
        See ``value_and_jacobian``."""
        return self.value_and_jacobian(names, parameters, together=together, scales=scales)[1]

    def value_and_jacobian(self, names, parameters=None, *, together=False, scales=True):
        """The prediction and its Jacobian over the parameters ``names`` from the same passes: what a step of a
        least-squares fit needs.

        Forward mode, channel by channel; a channel that depends on a requested parameter without a declared
        derivative raises. By default one pass per parameter (the memory of one derivative). ``together``
        carries all the requested parameters of a channel through one pass: several times faster for a fold,
        with memory that grows with their number. A parameter a channel declares as its overall scale
        (``Channel.scales``) costs no pass: its column is the channel's value over the scale. ``scales=False``
        differentiates such a parameter like any other, which checks the declaration.
        """
        names = tuple(names)
        if len(set(names)) != len(names):
            raise ValueError("The parameters of a Jacobian must be distinct")
        full = self._full(parameters)
        unknown = set(names) - set(self.parameters)
        if unknown:
            raise KeyError(f"Unknown parameters: {sorted(unknown)}")
        values, blocks = [], []
        for _, model in self.models:
            value_groups, block_groups = {}, {}
            for name, channel in model.channels.items():
                moving = self._moving(channel, names)
                columns = [names.index(key) for key in moving]
                value_parts, block_parts = [], []
                for energy, _, eprime, cosine in self._groups:
                    value, derivative = self._channel_pass(channel, moving, full, energy, eprime, cosine, together, scales)
                    block = np.zeros((len(eprime), len(names)))
                    block[:, columns] = derivative
                    value_parts.append(value)
                    block_parts.append(block)
                value_groups[name], block_groups[name] = value_parts, block_parts
            values.append(value_groups)
            blocks.append(block_groups)
        return Prediction(*self._assemble(values, ())), Jacobian(names, *self._assemble(blocks, (len(names),), names))

    def _channel_pass(self, channel, moving, full, energy, eprime, cosine, together, scales):
        """(values (points,), derivatives (points, len(moving))) of one channel at one beam energy. The parameters
        that are differentiated enter as one vector, so the compiled program is the same whichever of them a
        pass moves."""
        density = self._density(channel)
        free = tuple(key for key in moving if scales and key in channel.scales and full[key] != 0)
        traced = tuple(key for key in moving if key not in free)
        fixed = {key: full[key] for key in channel.parameters if key not in traced}
        derivative = {}
        if traced:
            vector = jnp.asarray([full[key] for key in traced], jnp.float64)

            def function(vector):
                return density({**fixed, **{key: vector[i] for i, key in enumerate(traced)}}, energy, eprime, cosine)

            if together:
                def with_value(vector):
                    out = function(vector)
                    return out, out

                columns, value = jax.jacfwd(with_value, has_aux=True)(vector)
                columns = np.asarray(columns)
            else:
                passes = [jax.jvp(function, (vector,), (jnp.zeros(len(traced)).at[i].set(1.0),)) for i in range(len(traced))]
                value = passes[0][0]
                columns = np.stack([np.asarray(tangent) for _, tangent in passes], axis=-1)
            derivative.update({key: columns[:, i] for i, key in enumerate(traced)})
        else:
            value = density(fixed, energy, eprime, cosine)
        value = np.asarray(value)
        derivative.update({key: value / full[key] for key in free})
        return value, np.stack([derivative[key] for key in moving], axis=-1) if moving else np.zeros((len(value), 0))

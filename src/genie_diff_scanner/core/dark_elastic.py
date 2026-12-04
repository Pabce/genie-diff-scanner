"""Checked free-hit Ahrens dark-matter elastic point density."""
from dataclasses import dataclass
import hashlib
import json
import math

import jax
import jax.numpy as jnp

from .compiled import CompiledModel, Numerics
from .contracts import Current, Interaction, Measure, Parameter, Prediction, Status, Target
from ..models import dark_elastic as model

ALGORITHM = 'genie::AhrensDMELPXSec'
OBSERVABLE = 'dSigma_dQ2'
MODES = {'Velocity0': 0, 'Velocity2': 2}
HIT_MASSES = {2212: .938272081, 2112: .939565413}
PROBES = (2000010000, -2000010000)
INACTIVE = {
    0: ('DarkScalarCharge', 'DMEL-Mp', 'DMEL-Mpi'),
    2: ('DarkLeftCharge', 'DarkRightCharge', 'DMEL-Mp', 'DMEL-Mpi', 'DMEL-Meta'),
}
FIELDS = {'schema_version', 'algorithm', 'configuration', 'reference_profile', 'parameters', 'assets',
          'observable', 'interaction', 'constants', 'selectors', 'anchors', 'derivative_anchors'}
QUALIFIED = frozenset({
    '6f36839a298b3354cb2c93623b3a6f755e2c9bec677bb2afdfe0831ddd212a27',
    'ac14b403af25a79cec7f3d104df46f60cee5a852e5249b5f57063e8702444d87',
    'af264a5886af0f765d18ffe8d8d4da359991c89c24ecf2cc32c78ff5c3535df5',
    'def55adef36b9ee13f06f315c813f5e05d1daec3d4b205acab639acc62aeba6f',
    '853197d09d183b230425a1e6bbaa2f458d89446d556b257cd01e7fb627baac47',
    'ea400b13d5f0d5de2d40a08c7801cb168e268566c89d4e009f26098832d72ae8',
    'f7570be74f16cb308d8fe62d5382907cf197f89b57aafd594f81eab989f26b9a',
    '12fdea850d33ad97e6665be7b65845abb4a11dcbaf1a9f3ee809cabc8baee22a',
    '30a466a2f39b3de112a17d088793b131b76292fb273d3ce78b174353767c0ee1',
    '9e41f118c62119712b471e0eeea0f667c76021f1f211d79227ee8f7afb56ea8c',
    'e19934f140544b744d68e0fee8bb2de75cb1154ca0fcd5bf52f3bc3d97aefef7',
    'c0b492c24153df00fd3a28b028aed38b46654fd4beab6bc1cce82c80703e96dc',
    '4f9ff58a25d5d3c0fdac88e810beacb352c94ca4f30af73b40ef0406cdb505bf',
    '8e8be772697d9aa19b31812785b901a8344ac42b90e530507257fa65f2b81118',
    '96bf53cebe6a992d78e421e25324e137f84f0c6930e59bb7f0446bafddc8be73',
    '2587d5adc79a201209374fed5c8ed6960e032073805c963bee40f8653a97c84f',
})


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=dict).encode()).hexdigest()


@dataclass(frozen=True)
class CompiledDarkElastic(CompiledModel):
    requires_checked_composition = True
    prediction_kernel: object = None
    raw_kernel: object = None
    inactive_parameters: tuple = ()
    parameter_registry: tuple = ()

    def raw_prediction(self, parameters, points):
        return self.raw_kernel(*self._validate(parameters, points))

    def _prediction(self, parameters, points):
        return self.prediction_kernel(parameters, points)

    def _selected(self, parameters, points):
        if (len(set(self.free_parameters)) != len(self.free_parameters)
                or not set(self.free_parameters) <= set(self.parameter_names)-set(self.inactive_parameters)):
            raise ValueError('Select unique structurally active dark-elastic XML coordinates')
        return super()._selected(parameters, points)

    def vjp(self, parameters, points, cotangent):
        fn, vector, _ = self._selected(parameters, points)
        value = fn(vector)
        cotangent = jnp.asarray(cotangent, dtype=jnp.float64)
        if cotangent.shape != value.shape or not bool(jnp.all(jnp.isfinite(cotangent))):
            raise ValueError('VJP cotangent must match prediction points')
        return value, self._checked_derivative(cotangent @ jax.jacfwd(fn)(vector), None)


def compile_dark_elastic(spec, *, interaction, observable, numerics=None, free_parameters=None):
    """Bind a stationary density to a retained Ahrens velocity profile."""
    if 'fermi_table' in spec:
        from .dark_elastic_nuclear import compile_nuclear_dark_elastic
        return compile_nuclear_dark_elastic(spec, interaction=interaction, observable=observable,
                                            numerics=numerics, free_parameters=free_parameters)
    if not jax.config.x64_enabled:
        raise ValueError('Dark-elastic density requires JAX x64')
    if set(spec) != FIELDS or type(spec['schema_version']) is not int or spec['schema_version'] != 1:
        raise ValueError('Exact version-one dark-elastic manifest required')
    configuration = spec['configuration']
    if spec['algorithm'] != ALGORITHM or configuration not in MODES:
        raise NotImplementedError('Only AhrensDMELPXSec Velocity0 and Velocity2 are supported')
    if observable != OBSERVABLE or spec['observable'] != observable:
        raise NotImplementedError('Only the stationary dark-elastic dSigma_dQ2 is supported')
    if not isinstance(interaction, Interaction):
        raise TypeError('Typed Interaction required')
    hit, probe = interaction.hit_pdg, interaction.probe_pdg
    if (type(hit) is not int or hit not in HIT_MASSES or type(probe) is not int or probe not in PROBES
            or interaction.target != Target(hit, 1, int(hit == 2212), 'nucleon')
            or interaction.current != Current.EXOTIC or interaction.process != 'DarkMatterElastic'
            or interaction.native_channel is not None
            or dict(spec['interaction']) != {'hit': hit, 'probe': probe}):
        raise ValueError('Explicit matching free-hit dark-elastic interaction required')
    mode = MODES[configuration]
    selectors = spec['selectors']
    if (dict(selectors) != {'velocity-mode': mode, 'assume_free_nucleon': True,
                            'XSec-Integrator': 'genie::DMELXSec/Default'}
            or type(selectors['velocity-mode']) is not int or selectors['assume_free_nucleon'] is not True):
        raise ValueError('Explicit matching velocity, assume-free and integrator identities required')
    constants = dict(dark_mass=.1, mediator_mass=.3, hit_mass=HIT_MASSES[hit], q2_min=1e-4)
    if dict(spec['constants']) != constants or dict(spec['assets']):
        raise ValueError('Exact sealed PDG masses and Q² floor required, without external assets')
    reference_profile = spec['reference_profile']
    if not isinstance(reference_profile, str) or not reference_profile.strip():
        raise ValueError('Explicit reference profile required')
    parameters = dict(spec['parameters'])
    if set(parameters) != set(model.KEYS) or any(type(v) not in (int, float) or not math.isfinite(v)
                                                 for v in parameters.values()):
        raise ValueError('Complete finite 20-coordinate dark-elastic XML closure required')
    anchors = tuple(tuple(row) for row in spec['anchors'])
    derivative_anchors = tuple(tuple(row) for row in spec['derivative_anchors'])
    if (not anchors or len(set(anchors)) != len(anchors)
            or any(len(row) != 2 or any(type(v) not in (int, float) or not math.isfinite(v)
                                       for v in row) for row in anchors)
            or len(set(derivative_anchors)) != len(derivative_anchors)
            or not set(derivative_anchors) <= set(anchors)):
        raise ValueError('Explicit finite value and derivative anchor rows required')
    if numerics is not None and (type(numerics) is not Numerics or numerics != Numerics()):
        raise ValueError('Stationary dark-elastic point density has no configurable quadrature')
    inactive = INACTIVE[mode]
    active = tuple(k for k in model.KEYS if k not in inactive)
    selected = active if free_parameters is None else tuple(free_parameters)
    if len(set(selected)) != len(selected) or not set(selected) <= set(active):
        raise ValueError('Select unique structurally active dark-elastic XML coordinates')

    options = dict(hit_pdg=hit, probe_pdg=probe, velocity_mode=mode, **constants)
    certified = _digest(spec) in QUALIFIED
    nominal = tuple(parameters[k] for k in model.KEYS)
    cutoff, dark_mass, hit_mass = (constants[k] for k in ('q2_min', 'dark_mass', 'hit_mass'))

    @jax.jit
    def raw(p, x):
        return jax.vmap(lambda row: model.free_prediction(p, *row, **options), out_axes=1)(x)

    @jax.jit
    def checked(p, x):
        result = raw(p, x)
        energy, q2 = x.T
        valid = result.value_status != Status.INVALID_INPUT
        _, upper = model.q2_limits(jnp.where(valid[0], energy, dark_mass),
                                   hit_mass=hit_mass, dark_mass=dark_mass, q2_min=0.)
        bounded = jnp.isfinite(hit_mass**2+2*hit_mass*energy+dark_mass**2) & jnp.isfinite(upper)
        supported = (energy > dark_mass) & (upper >= cutoff)
        inside = supported & (q2 >= cutoff) & (q2 <= upper)

        def near(a, b):
            return jnp.abs(a-b) <= 16*jnp.finfo(jnp.float64).eps*jnp.maximum(1., jnp.abs(b))

        endpoint = bounded & (energy > dark_mass) & (supported | near(upper, cutoff))
        boundary = endpoint & ((near(q2, cutoff) & ((q2 <= upper) | near(q2, upper)))
                               | (near(q2, upper) & ((q2 >= cutoff) | near(q2, cutoff))))
        value = result.values
        open_zero = ~inside & (value == 0)
        on_nominal = certified & jnp.all(jnp.asarray([p[k] for k in model.KEYS]) == jnp.asarray(nominal))
        value_anchor = on_nominal & jnp.any(jnp.all(x[:, None, :] == jnp.asarray(anchors), axis=-1), axis=1)
        derivative_anchor = on_nominal & jnp.any(jnp.all(
            x[:, None, :] == jnp.asarray(derivative_anchors).reshape(-1, 2), axis=-1), axis=1)
        status = jnp.where(~valid, Status.INVALID_INPUT,
                 jnp.where(~bounded | ~jnp.isfinite(value), Status.NONCONVERGED,
                 jnp.where(open_zero, Status.PHYSICAL_ZERO,
                 jnp.where((value > 0) & value_anchor, Status.OK, Status.UNQUALIFIED))))
        usable = (status <= Status.PHYSICAL_ZERO) | (status == Status.UNQUALIFIED)
        gradient = jnp.where(usable,
            jnp.where(boundary, Status.UNDEFINED_DERIVATIVE,
            jnp.where(open_zero, Status.PHYSICAL_ZERO,
            jnp.where((status == Status.OK) & derivative_anchor, Status.OK, Status.UNQUALIFIED))),
            status)
        return Prediction(value, status, gradient, result.errors)

    measure = Measure(('Q2',), 'GeV^-4', 'per_nucleon',
                      support_description='Native stationary free-hit Q² support and explicit Q² floor')
    registry = tuple(Parameter(ALGORITHM+'/'+configuration, 'resolved XML', key,
                               activity='inactive' if key in inactive else 'active') for key in model.KEYS)
    return CompiledDarkElastic(ALGORITHM, configuration, reference_profile, interaction, observable,
        ('energy_GeV', 'Q2_GeV2'), measure, model.KEYS, selected, lambda p, x: raw(p, x).values[0],
        numerics=Numerics(), prediction_kernel=checked, raw_kernel=raw, inactive_parameters=inactive,
        parameter_registry=registry)

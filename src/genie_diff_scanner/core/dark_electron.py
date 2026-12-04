"""Checked dark-electron densities, finite projections and fresh native totals.

The native y is outgoing dark-particle energy divided by incoming energy.
Fresh totals drop the incoming free-electron bit; ordinary projections keep it.
"""
from dataclasses import dataclass
import math

import jax
import jax.numpy as jnp

from .compiled import CompiledModel, Numerics
from .contracts import Current, Interaction, Measure, Parameter, Prediction, Status
from ..models import dark_electron as density, dark_electron_totals as totals

ALGORITHM = 'genie::DMElectronPXSec'
POINT = 'dSigma_dy'
BIN = 'y_bin'
YLIM = 'native_ylim_integral'
TOTAL = 'fresh_total'
CONSTANTS = dict(dark_mass=.1, mediator_mass=.3, electron_mass=.0005109989461, epsilon=1e-6)
TARGETS = (1000010010, 1000060120, 1000180400)


@dataclass(frozen=True)
class DarkElectronNumerics(Numerics):
    order: int = 16
    relative_tolerance: float = 2e-7
    absolute_tolerance: float = 1e-30
    fine_order: int = 32
    derivative_tolerance: float = 2e-6

    def __post_init__(self):
        super().__post_init__()
        if type(self.fine_order) is not int or self.fine_order <= self.order:
            raise ValueError('Fine integral order must exceed coarse order')
        if type(self.derivative_tolerance) not in (int, float) or not math.isfinite(self.derivative_tolerance) or self.derivative_tolerance <= 0:
            raise ValueError('Positive finite derivative tolerance required')


@dataclass(frozen=True)
class CompiledDarkElectron(CompiledModel):
    requires_checked_composition = True
    prediction_kernel: object = None
    coarse_prediction_kernel: object = None
    inactive_parameters: tuple = ()
    parameter_registry: tuple = ()
    pole_kernel: object = None
    interval_kernel: object = None

    def raw_prediction(self, parameters, points):
        p, x = self._validate(parameters, points)
        return self.prediction_kernel(p, x)

    def _prediction(self, parameters, points):
        fine = self.prediction_kernel(parameters, points)
        status, error = fine.value_status, fine.errors
        gradient = jnp.where((status <= Status.PHYSICAL_ZERO) & (fine.gradient_status == Status.UNQUALIFIED),
                             status, fine.gradient_status)
        if self.coarse_prediction_kernel is not None:
            coarse = self.coarse_prediction_kernel(parameters, points)
            valid = (status <= Status.PHYSICAL_ZERO) & (coarse.value_status <= Status.PHYSICAL_ZERO)
            error = jnp.where(valid, jnp.abs(fine.values-coarse.values), jnp.nan)
            allowed = self.numerics.relative_tolerance*jnp.maximum(jnp.abs(fine.values), self.numerics.absolute_tolerance)
            status = jnp.where((status <= Status.PHYSICAL_ZERO) & ~valid, coarse.value_status, status)
            status = jnp.where(valid & (~jnp.isfinite(error) | (error > allowed)), Status.NONCONVERGED, status)
            gradient = jnp.where((gradient <= Status.PHYSICAL_ZERO) & (coarse.gradient_status == Status.UNDEFINED_DERIVATIVE),
                                 Status.UNDEFINED_DERIVATIVE, gradient)
        if self.pole_kernel is not None:
            pole = self.pole_kernel(points) & (fine.value_status != Status.INVALID_INPUT)
            status = jnp.where(pole, Status.UNQUALIFIED, status)
            gradient = jnp.where(pole, Status.UNDEFINED_DERIVATIVE, gradient)
        if self.interval_kernel is not None:
            unsafe = self.interval_kernel(parameters, points) & (fine.value_status != Status.INVALID_INPUT)
            status = jnp.where(unsafe, Status.UNQUALIFIED, status)
        gradient = jnp.where((status > Status.PHYSICAL_ZERO) & (gradient != Status.UNDEFINED_DERIVATIVE), status, gradient)
        return Prediction(fine.values, status, gradient, error)

    def _selected(self, parameters, points):
        if len(set(self.free_parameters)) != len(self.free_parameters) or not set(self.free_parameters) <= set(self.parameter_names)-set(self.inactive_parameters):
            raise ValueError('Select unique structurally active XML coordinates')
        return super()._selected(parameters, points)

    def _operators(self, parameters, points):
        fine, vector, coarse = self._selected(parameters, points)
        scale = jnp.maximum(jnp.abs(vector), .1)
        budget = None if coarse is None else self.numerics.derivative_tolerance*jnp.maximum(
            jnp.abs(fine(vector)), self.numerics.absolute_tolerance)
        return fine, vector, coarse, scale, budget

    def _refined(self, value, coarse, budget):
        if coarse is not None and not bool(jnp.all(jnp.isfinite(coarse) & (jnp.abs(value-coarse) <= budget))):
            raise ValueError('Parameter/value-scaled derivative refinement did not converge')
        return self._checked_derivative(value, None)

    def jacobian(self, parameters, points):
        fine, vector, coarse, scale, budget = self._operators(parameters, points)
        result = jax.jacfwd(fine)(vector)
        return self._refined(result, jax.jacfwd(coarse)(vector) if coarse else None,
                             budget[:, None]/scale if coarse else None)

    def jvp(self, parameters, points, direction):
        fine, vector, coarse, scale, budget = self._operators(parameters, points)
        direction = jnp.asarray(direction, dtype=jnp.float64)
        if direction.shape != vector.shape or not bool(jnp.all(jnp.isfinite(direction))):
            raise ValueError('JVP direction must match selected coordinates')
        value, tangent = jax.jvp(fine, (vector,), (direction,))
        previous = jax.jvp(coarse, (vector,), (direction,))[1] if coarse else None
        return value, self._refined(tangent, previous, budget*jnp.sum(jnp.abs(direction)/scale) if coarse else None)

    def vjp(self, parameters, points, cotangent):
        fine, vector, coarse, scale, budget = self._operators(parameters, points)
        value = fine(vector)
        cotangent = jnp.asarray(cotangent, dtype=jnp.float64)
        if cotangent.shape != value.shape or not bool(jnp.all(jnp.isfinite(cotangent))):
            raise ValueError('VJP cotangent must match prediction points')
        result = cotangent @ jax.jacfwd(fine)(vector)
        previous = cotangent @ jax.jacfwd(coarse)(vector) if coarse else None
        return value, self._refined(result, previous, jnp.dot(jnp.abs(cotangent), budget)/scale if coarse else None)


def compile_dark_electron(spec, *, interaction, observable, numerics=None, free_parameters=None):
    if not jax.config.x64_enabled:
        raise ValueError('Dark-electron model requires JAX x64')
    if not isinstance(interaction, Interaction):
        raise TypeError('Typed Interaction required')
    expected = {'schema_version', 'algorithm', 'configuration', 'reference_profile', 'parameters', 'constants', 'selectors'}
    if set(spec) != expected or type(spec['schema_version']) is not int or spec['schema_version'] != 1:
        raise ValueError('Exact version-one dark-electron manifest required')
    if spec['algorithm'] != ALGORITHM or spec['configuration'] not in ('Velocity0', 'Velocity2'):
        raise NotImplementedError('Only the two explicit native velocity profiles are supported')
    if not isinstance(spec['reference_profile'], str) or not spec['reference_profile'].strip():
        raise ValueError('Explicit reference profile required')
    mode = 0 if spec['configuration'] == 'Velocity0' else 2
    selectors = spec['selectors']
    if (set(selectors) != {'velocity-mode', 'assume_free_electron', 'XSec-Integrator'} or
            type(selectors['velocity-mode']) is not int or selectors['velocity-mode'] != mode or
            type(selectors['assume_free_electron']) is not bool or selectors['XSec-Integrator'] != 'genie::DMElectronXSec/Default'):
        raise ValueError('Matching velocity mode, free-electron bit and total-provider identity required')
    if interaction.process != 'DMElectron' or interaction.current != Current.EXOTIC or interaction.hit_pdg is not None or interaction.native_channel is not None:
        raise ValueError('Dark-matter electron process has no hit-nucleon/channel selector')
    if type(interaction.probe_pdg) is not int or interaction.probe_pdg not in (2000010000, -2000010000):
        raise NotImplementedError('Explicit dark particle or antiparticle required')
    if interaction.target.kind != 'nucleus' or interaction.target.pdg not in TARGETS:
        raise NotImplementedError('Density supports positive H1-ion/C12/Ar40 targets')
    if observable not in (POINT, BIN, YLIM, TOTAL):
        raise NotImplementedError('Unsupported dark-electron observable')
    if observable != POINT and interaction.target.pdg != 1000060120:
        raise NotImplementedError('Integrated reference profiles require C12')
    if spec['constants'] != CONSTANTS:
        raise ValueError('Exact explicit PDG masses and native epsilon required')
    if set(spec['parameters']) != set(density.KEYS) or any(type(v) not in (int, float) or not math.isfinite(v) for v in spec['parameters'].values()):
        raise ValueError('All six finite scalar XML controls required')
    inactive = ('DarkScalarCharge',) if mode == 0 else ('DarkLeftCharge', 'DarkRightCharge')
    active = tuple(k for k in density.KEYS if k not in inactive)
    selected = active if free_parameters is None else tuple(free_parameters)
    if len(set(selected)) != len(selected) or not set(selected) <= set(active):
        raise ValueError('Select unique structurally active XML coordinates')
    n = DarkElectronNumerics() if numerics is None else numerics
    if not isinstance(n, DarkElectronNumerics):
        raise TypeError('Typed DarkElectronNumerics required')
    free = selectors['assume_free_electron']
    options = dict(target=interaction.target, probe_pdg=interaction.probe_pdg, velocity_mode=mode,
                   assume_free_electron=free, **{k:v for k,v in CONSTANTS.items() if k != 'epsilon'})

    def batch(order):
        def one(p, row):
            if observable == POINT:
                return density.prediction(p, row[0], row[1], **options)
            if observable == TOTAL:
                return totals.prediction(p, row[0], epsilon=CONSTANTS['epsilon'], order=order, **options)
            lower, upper = (row[1], row[2]) if observable == BIN else density.native_y_bounds(
                row[0], dark_mass=CONSTANTS['dark_mass'], electron_mass=CONSTANTS['electron_mass'], epsilon=CONSTANTS['epsilon'])
            return density.y_integral(p, row[0], lower, upper, order=order, **options)
        return jax.jit(lambda p, x:jax.vmap(lambda row:one(p, row), out_axes=1)(x))

    fine = batch(n.fine_order)
    coarse = None if observable == POINT else batch(n.order)
    coordinates = ('energy_GeV', 'y') if observable == POINT else ('energy_GeV', 'y_lower', 'y_upper') if observable == BIN else ('energy_GeV',)
    normalization = 'per_electron' if free and observable != TOTAL else 'per_nucleus'
    measure = Measure(('y',) if observable == POINT else (), 'GeV^-2', normalization,
                      kind='density' if observable == POINT else 'total' if observable == TOTAL else 'integral',
                      support_description='Native outgoing dark-particle energy fraction; fresh total drops free-electron bit')
    registry = tuple(Parameter(ALGORITHM+'/'+spec['configuration'], 'resolved XML', key,
                               activity='inactive' if key in inactive else 'active') for key in density.KEYS)
    def denominator(e, y):
        return CONSTANTS['mediator_mass']**2+2*e*CONSTANTS['electron_mass']*(1-y)

    def near_pole(e, y):
        scale = jnp.maximum(CONSTANTS['mediator_mass']**2, jnp.abs(2*e*CONSTANTS['electron_mass']*(1-y)))
        residual = denominator(e, y)
        return jnp.isfinite(residual) & jnp.isfinite(scale) & (jnp.abs(residual) <= 16*jnp.finfo(jnp.float64).eps*scale)

    def contains_pole(x):
        e = x[:, 0]
        if observable == POINT:
            return near_pole(e, x[:, 1])[None, :]
        low, high = x[:, 1], x[:, 2]
        cross = (denominator(e, low) >= 0) & (denominator(e, high) <= 0)
        return ((high > low) & (cross | near_pole(e, low) | near_pole(e, high)))[None, :]

    def unsafe_interval(p, x):
        def one(row):
            e = row[0]
            low, high = row[1:] if observable == BIN else density.native_y_bounds(
                e, dark_mass=CONSTANTS['dark_mass'], electron_mass=CONSTANTS['electron_mass'], epsilon=CONSTANTS['epsilon'])
            middle = (low+high)/2
            samples = jnp.asarray([low, middle, high])
            raw_options = {key:options[key] for key in ('dark_mass', 'mediator_mass', 'electron_mass', 'probe_pdg', 'velocity_mode')}
            values = density.raw_dy(p, e, samples, **raw_options)
            # The numerator is quadratic in y (linear in Velocity2). Reconstruct
            # it in the bounded t chart, then check its only possible interior
            # minimum as well as both endpoints. Quadrature nodes cannot certify
            # the sign of a narrow negative sliver at an edge or between nodes.
            numerator = values*denominator(e, samples)**2
            a = (numerator[0]+numerator[2])/2-numerator[1]
            b = (numerator[2]-numerator[0])/2
            vertex = -b/(2*jnp.where(a > 0, a, 1.))
            interior = (a > 0) & (jnp.abs(vertex) < 1)
            y_vertex = middle+(high-low)/2*jnp.where(interior, vertex, 0.)
            minimum = density.raw_dy(p, e, y_vertex, **raw_options)
            unsafe = jnp.any(~jnp.isfinite(values) | (values < 0)) | (interior & (~jnp.isfinite(minimum) | (minimum < 0)))
            unsafe |= jnp.any(~jnp.isfinite(numerator)) | ~jnp.isfinite(a) | ~jnp.isfinite(b)
            return (high > low) & unsafe
        return jax.vmap(one)(x)[None, :]
    return CompiledDarkElectron(ALGORITHM, spec['configuration'], spec['reference_profile'], interaction, observable,
                                coordinates, measure, density.KEYS, selected,
                                jax.jit(lambda p,x:fine(p,x).values[0]),
                                jax.jit(lambda p,x:coarse(p,x).values[0]) if coarse else None,
                                n, fine, coarse, inactive, registry,
                                jax.jit(contains_pole) if observable in (POINT, BIN) else None,
                                jax.jit(unsafe_interval) if observable != POINT else None)

"""Checked Patton CEvNS interface, with separate moment/transfer refinement.

Only the upper-limit XML coordinate is active. Native default quadrature and
the owning CEvNSXSec Integral are not the converged projection used here.
"""
from dataclasses import dataclass
import math

import jax
import jax.numpy as jnp

from .compiled import CompiledModel, Numerics
from .contracts import Current, Interaction, Measure, Parameter, Prediction, Status
from ..models import cevns as c, cevns_integrals as checked
from ..models.nuclear_general import Target as NuclearTarget
from ..numerics.moving_boundary import gauss_legendre

ALGORITHM = 'genie::PattonCEvNSPXSec'
UPPER = 'nuclear-density-moment-gsl-upper-limit'
MASSES = {1000020040: 3.7273793, 1000060120: 11.1748631,
          1000180400: 37.2155259, 1000822080: 193.6871218}
CONSTANTS = dict(gf=1.16639e-5, hbarc=.19732698040000002,
                 radius_coefficient=6.081276861215274, q2_min=1e-12)
COORDINATES = {
    'dSigma_dQ2': ('energy_GeV', 'Q2_GeV2'),
    'native_dSigma_dTA': ('energy_GeV', 'Q2_GeV2'),
    'support_split_total': ('energy_GeV',),
    'Q2_bin': ('energy_GeV', 'Q2_lower_GeV2', 'Q2_upper_GeV2'),
    'recoil_bin': ('energy_GeV', 'TA_lower_GeV', 'TA_upper_GeV'),
}


@dataclass(frozen=True)
class CEvNSNumerics(Numerics):
    order: int = 64
    relative_tolerance: float = 1e-7
    absolute_tolerance: float = 0.
    moment_order: int = 512
    moment_tolerance: float = 1e-8
    derivative_tolerance: float = 1e-6
    derivative_absolute_tolerance: float = 0.

    def __post_init__(self):
        for n in (self.order, self.moment_order):
            if type(n) is not int or n < 2:
                raise ValueError('Moment and transfer orders must be integers >= 2')
        for x in (self.relative_tolerance, self.moment_tolerance, self.derivative_tolerance):
            if type(x) not in (int, float) or not math.isfinite(x) or x <= 0:
                raise ValueError('Positive finite relative tolerances required')
        for x in (self.absolute_tolerance, self.derivative_absolute_tolerance):
            if type(x) not in (int, float) or not math.isfinite(x) or x < 0:
                raise ValueError('Finite nonnegative absolute tolerances required')


@dataclass(frozen=True)
class CompiledCEvNS(CompiledModel):
    requires_checked_composition = True
    assessment_kernel: object = None
    prediction_kernel: object = None
    inactive_parameters: tuple = ('WeinbergAngle',)
    parameter_dispositions: tuple = tuple(c.PARAMETER_DISPOSITIONS.items()) + (
        ('FermiConstant', 'inherited metadata; native uses compiled kGF'),
        ('FineStructureConstant', 'inherited metadata; no Patton read'),
    )
    parameter_registry: tuple = (
        Parameter(ALGORITHM, 'optional XML', UPPER, activity='active', units='dimensionless'),
        Parameter(ALGORITHM, 'Common XML', 'WeinbergAngle', activity='inactive', units='radians'),
    )

    def raw_prediction(self, parameters, points):
        p, x = self._validate(parameters, points)
        return self.prediction_kernel(p, x)

    def _prediction(self, parameters, points):
        return self.assessment_kernel(parameters, points)[0]

    def _operators(self, parameters, points):
        if self.free_parameters not in ((), (UPPER,)):
            raise ValueError('Only the active upper-limit XML coordinate can be selected')
        p, x = self._validate(parameters, points)
        prediction, derivative, _ = self.assessment_kernel(p, x)
        if not bool(jnp.all(prediction.gradient_status <= Status.PHYSICAL_ZERO)):
            raise ValueError('CEvNS derivative unavailable for invalid, undefined or nonconverged prediction')
        jacobian = derivative[0, :, None] if self.free_parameters else jnp.zeros((x.shape[0], 0), dtype=jnp.float64)
        return prediction.total, jacobian

    def jacobian(self, parameters, points):
        return self._operators(parameters, points)[1]

    def jvp(self, parameters, points, direction):
        value, jac = self._operators(parameters, points)
        direction = jnp.asarray(direction, dtype=jnp.float64)
        if direction.shape != (len(self.free_parameters),) or not bool(jnp.all(jnp.isfinite(direction))):
            raise ValueError('JVP direction must match selected coordinates')
        return value, self._checked_derivative(jac @ direction, None)

    def vjp(self, parameters, points, cotangent):
        value, jac = self._operators(parameters, points)
        cotangent = jnp.asarray(cotangent, dtype=jnp.float64)
        if cotangent.shape != value.shape or not bool(jnp.all(jnp.isfinite(cotangent))):
            raise ValueError('VJP cotangent must match prediction points')
        return value, self._checked_derivative(cotangent @ jac, None)


def compile_cevns(spec, *, interaction, observable, numerics=None, free_parameters=None):
    if 'numerical_profile' in spec:
        from .cevns_extended import compile_extended
        return compile_extended(spec, interaction=interaction, observable=observable,
                                numerics=numerics, free_parameters=free_parameters)
    if not jax.config.x64_enabled:
        raise ValueError('CEvNS requires JAX x64')
    if not isinstance(interaction, Interaction):
        raise TypeError('Typed Interaction required')
    fields = {'schema_version', 'algorithm', 'configuration', 'reference_profile',
              'parameters', 'inactive_parameters', 'constants', 'target_mass_GeV', 'selectors'}
    if set(spec) != fields or type(spec['schema_version']) is not int or spec['schema_version'] != 1:
        raise ValueError('Exact version-one Patton manifest required')
    if (spec['algorithm'], spec['configuration']) != (ALGORITHM, 'Default'):
        raise NotImplementedError('Only the explicit Patton direct-model profile is supported')
    if not isinstance(spec['reference_profile'], str) or not spec['reference_profile'].strip():
        raise ValueError('Explicit reference profile required')
    if spec['selectors'] != {'XSec-Integrator': 'genie::CEvNSXSec/Default'}:
        raise NotImplementedError('Explicit native CEvNSXSec dependency required')
    if (interaction.current != Current.NC or interaction.process != 'CEvNS' or
            interaction.hit_pdg is not None or interaction.native_channel is not None):
        raise ValueError('CEvNS requires NC with no hit species or channel selector')
    if type(interaction.probe_pdg) is not int or abs(interaction.probe_pdg) not in (12, 14, 16):
        raise NotImplementedError('Signed neutrino probe required')
    if interaction.target.kind != 'nucleus' or interaction.target.pdg not in MASSES:
        raise NotImplementedError('This adapter supports the He4/C12/Ar40/Pb208 density profiles')
    if spec['constants'] != CONSTANTS or spec['target_mass_GeV'] != MASSES[interaction.target.pdg]:
        raise ValueError('Exact explicit reference constants and target mass required')
    if set(spec['parameters']) != {UPPER} or set(spec['inactive_parameters']) != {'WeinbergAngle'}:
        raise ValueError('One active upper-limit control and explicit inactive WeinbergAngle required')
    if not all(type(v) in (int, float) and math.isfinite(v) for v in (*spec['parameters'].values(), *spec['inactive_parameters'].values())):
        raise ValueError('Finite scalar XML defaults required')
    if spec['parameters'][UPPER] <= 0:
        raise ValueError('Positive upper-limit default required')
    selected = (UPPER,) if free_parameters is None else tuple(free_parameters)
    if len(set(selected)) != len(selected) or not set(selected) <= {UPPER}:
        raise ValueError('Only the active upper-limit XML coordinate can be selected')
    if observable not in COORDINATES:
        raise NotImplementedError('Unsupported Patton observable')
    n = CEvNSNumerics() if numerics is None else numerics
    if not isinstance(n, CEvNSNumerics):
        raise TypeError('Typed CEvNSNumerics required')
    target = NuclearTarget(interaction.target.A, interaction.target.Z)
    mass = spec['target_mass_GeV']
    m0, m1 = gauss_legendre(n.moment_order), gauss_legendre(2*n.moment_order)
    q0, q1 = gauss_legendre(n.order), gauss_legendre(2*n.order)
    integrated = observable not in ('dSigma_dQ2', 'native_dSigma_dTA')

    def raw(u, x, m, q):
        p = c.Parameters(upper_multiplier=u, **CONSTANTS)
        if not integrated:
            return c.differential(p, target, mass, x[:, 0], x[:, 1], m,
                                  coordinate='Q2' if observable == 'dSigma_dQ2' else 'TA',
                                  probe_pdg=interaction.probe_pdg)
        def one(row):
            if observable == 'recoil_bin':
                return c.recoil_bin(p, target, mass, row[0], row[1], row[2], m, q)
            return c.integral(p, target, mass, row[0], m, q,
                              lower=row[1] if observable == 'Q2_bin' else None,
                              upper=row[2] if observable == 'Q2_bin' else None)
        return jax.vmap(one, out_axes=1)(x)

    def assess(p, x):
        u = p[UPPER]
        values, derivatives = [], []
        for m, q in ((m0, q0), (m1, q0), (m1, q1)):
            values.append(raw(u, x, m, q))
            derivatives.append(jax.jvp(lambda v: raw(v, x, m, q).values, (u,), (jnp.ones_like(u),))[1])
        params = c.Parameters(upper_multiplier=u, **CONSTANTS)
        value = checked._assess(*values, c.density_moments(params, target, m0),
                                c.density_moments(params, target, m1),
                                n.relative_tolerance, n.absolute_tolerance, n.moment_tolerance).prediction
        error = jnp.abs(derivatives[1]-derivatives[0]) + jnp.abs(derivatives[2]-derivatives[1])
        sensitivity = jnp.maximum(jnp.abs(derivatives[2]), jnp.abs(value.values)/jnp.maximum(1., jnp.abs(u)))
        passed = jnp.isfinite(derivatives[2]) & jnp.isfinite(error) & (error <= n.derivative_absolute_tolerance+n.derivative_tolerance*sensitivity)
        undefined = jnp.any(jnp.stack([r.gradient_status == Status.UNDEFINED_DERIVATIVE for r in values]), axis=0)
        gradient = jnp.where(value.value_status > Status.PHYSICAL_ZERO, value.value_status,
                             jnp.where(undefined, Status.UNDEFINED_DERIVATIVE,
                                       jnp.where(passed, jnp.where(value.values == 0, Status.PHYSICAL_ZERO, Status.OK), Status.NONCONVERGED)))
        return Prediction(value.values, value.value_status, gradient, value.errors), derivatives[2], error

    prediction = jax.jit(lambda p, x: raw(p[UPPER], x, m1, q1))
    if integrated:
        measure = Measure((), 'GeV^-2', 'per_nucleus', kind='total' if observable == 'support_split_total' else 'integral',
                          support_description='Converged native-XSec projection with live form-factor root')
    else:
        measure = c.Q2_MEASURE if observable == 'dSigma_dQ2' else c.TA_MEASURE
    return CompiledCEvNS(ALGORITHM, 'Default', spec['reference_profile'], interaction, observable,
                        COORDINATES[observable], measure, (UPPER,), selected,
                        jax.jit(lambda p, x: prediction(p, x).total), numerics=n,
                        assessment_kernel=jax.jit(assess), prediction_kernel=prediction)

"""Checked common adapter for the original Rein–Sehgal coherent pion profile."""

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp

from .coherent_current import is_native_weak_mix
from .compiled import CompiledModel, Numerics
from .contracts import Current, Interaction, Measure, Parameter, Prediction, Status
from ..models import coherent_rs as rs

ALGORITHM = 'genie::ReinSehgalCOHPiPXSec'
INTEGRATOR = 'genie::COHXSec/Default'
POINT_OBSERVABLE = 'd2Sigma_dxdy'
TOTAL_OBSERVABLE = 'support_split_total'
ASSET_SHA256 = 'b93ab2c3384f6f07791ae9f98d44335177501c3d44a38ef7dd183bbe9f4caf5f'
TARGET_MASSES = {1000060120: 11.1748631, 1000180400: 37.2155259}
LEPTON_MASSES = {12: .0005109989461, 14: .1056583745, 16: 1.77686}
TOTAL_PROFILES = {
    (1000060120, 14, Current.CC),
    (1000180400, -14, Current.NC),
    (1000060120, 16, Current.CC),
}
INACTIVE_READS = ('COH-Q2-min', 'COH-Q2-max', 'COH-t-max')
CONSTANTS = rs.Constants(
    gf=1.16639e-5, nucleon_mass=.938918747, pion_mass=.13957018,
    neutral_pion_mass=.1349766, fermi=5.067730717679395,
    millibarn=2.5681894626911315, epsilon=1e-6,
)


@dataclass(frozen=True)
class CoherentRSNumerics(Numerics):
    """Explicit y order pair with x order y+4 on each of eight panels."""

    order: int = 12
    relative_tolerance: float = 2e-7
    absolute_tolerance: float = 1e-28
    derivative_tolerance: float = 2e-6
    fine_order: int = 20

    def __post_init__(self):
        super().__post_init__()
        if type(self.fine_order) is not int or self.fine_order <= self.order:
            raise ValueError('Fine y order must be an integer above coarse order')
        if not math.isfinite(self.derivative_tolerance) or self.derivative_tolerance <= 0:
            raise ValueError('Positive finite derivative tolerance required')


@dataclass(frozen=True)
class CompiledCoherentRS(CompiledModel):
    requires_checked_composition = True
    prediction_kernel: object = None
    coarse_prediction_kernel: object = None
    geometry_tie_kernel: object = None
    parameter_registry: tuple = ()
    integrator_reads: tuple = ()
    fixed_geometry_xml: bool = False

    def raw_prediction(self, parameters, points):
        """Keep all low-level value/gradient statuses and unknown raw errors."""
        p, x = self._validate(parameters, points)
        return self.prediction_kernel(p, x)

    def _prediction(self, parameters, points):
        fine = self.prediction_kernel(parameters, points)
        status, gradient, error = fine.value_status, fine.gradient_status, fine.errors
        if self.coarse_prediction_kernel is not None:
            coarse = self.coarse_prediction_kernel(parameters, points)
            fine_valid = status <= Status.PHYSICAL_ZERO
            coarse_valid = coarse.value_status <= Status.PHYSICAL_ZERO
            valid = fine_valid & coarse_valid
            error = jnp.where(valid, jnp.abs(fine.values - coarse.values), jnp.nan)
            converged = jnp.isfinite(error) & (
                error <= self.numerics.relative_tolerance *
                jnp.maximum(jnp.abs(fine.values), self.numerics.absolute_tolerance))
            status = jnp.where(fine_valid & ~coarse_valid, coarse.value_status, status)
            status = jnp.where(valid & ~converged, Status.NONCONVERGED, status)
            gradient = jnp.where((gradient <= Status.PHYSICAL_ZERO) &
                                 (coarse.gradient_status > Status.PHYSICAL_ZERO),
                                 coarse.gradient_status, gradient)
        if self.geometry_tie_kernel is not None:
            gradient = jnp.where((gradient <= Status.PHYSICAL_ZERO) & self.geometry_tie_kernel(points),
                                 Status.UNDEFINED_DERIVATIVE, gradient)
        if self.fixed_geometry_xml:
            # The low-level undefined marks kinematic and pion-table ties.
            # None moves under this adapter's three owning XML coordinates.
            gradient = jnp.where(gradient == Status.UNDEFINED_DERIVATIVE, status, gradient)
        gradient = jnp.where(status <= Status.PHYSICAL_ZERO, gradient, status)
        return Prediction(fine.values, status, gradient, error)


    def _operators(self, parameters, points):
        if (len(set(self.free_parameters)) != len(self.free_parameters)
                or not set(self.free_parameters) <= set(rs.PARAMETER_KEYS)):
            raise ValueError('Select unique active model XML coordinates')
        fine, vector, coarse = self._selected(parameters, points)
        scale = jnp.maximum(jnp.abs(vector), .1)
        budget = None
        if coarse is not None:
            budget = self.numerics.derivative_tolerance * jnp.maximum(
                jnp.abs(fine(vector)), self.numerics.absolute_tolerance)
        return fine, coarse, vector, scale, budget

    def _refined(self, fine, coarse, budget):
        if coarse is not None and not bool(jnp.all(jnp.isfinite(coarse) & (jnp.abs(fine-coarse) <= budget))):
            raise ValueError('Parameter/value-scaled derivative refinement did not converge')
        return self._checked_derivative(fine, None)

    def jacobian(self, parameters, points):
        fine, coarse, vector, scale, budget = self._operators(parameters, points)
        result = jax.jacfwd(fine)(vector)
        if coarse is None:
            return self._refined(result, None, None)
        return self._refined(result, jax.jacfwd(coarse)(vector), budget[:, None]/scale)

    def jvp(self, parameters, points, direction):
        fine, coarse, vector, scale, budget = self._operators(parameters, points)
        direction = jnp.asarray(direction, dtype=jnp.float64)
        if direction.shape != vector.shape or not bool(jnp.all(jnp.isfinite(direction))):
            raise ValueError('JVP direction must match selected coordinates')
        value, tangent = jax.jvp(fine, (vector,), (direction,))
        if coarse is None:
            return value, self._refined(tangent, None, None)
        previous = jax.jvp(coarse, (vector,), (direction,))[1]
        return value, self._refined(tangent, previous, budget*jnp.sum(jnp.abs(direction)/scale))

    def vjp(self, parameters, points, cotangent):
        fine, coarse, vector, scale, budget = self._operators(parameters, points)
        value, pull = jax.vjp(fine, vector)
        cotangent = jnp.asarray(cotangent, dtype=jnp.float64)
        if cotangent.shape != value.shape or not bool(jnp.all(jnp.isfinite(cotangent))):
            raise ValueError('VJP cotangent must match prediction points')
        result = pull(cotangent)[0]
        if coarse is None:
            return value, self._refined(result, None, None)
        previous = jax.vjp(coarse, vector)[1](cotangent)[0]
        return value, self._refined(result, previous, jnp.dot(jnp.abs(cotangent), budget)/scale)


def _exact(mapping, keys, label):
    if set(mapping) != set(keys):
        raise ValueError(f'{label} requires exactly {", ".join(keys)}')


def _table(assets):
    if len(assets) != 1:
        raise ValueError('Exactly one explicit sealed Rein–Sehgal pion asset required')
    asset = assets[0]
    _exact(asset, ('path', 'sha256', 'kind'), 'Pion asset')
    if asset['kind'] != 'rein_sehgal_pion_table' or asset['sha256'] != ASSET_SHA256:
        raise ValueError('Expected the sealed Rein–Sehgal pion asset kind and digest')
    if not isinstance(asset['path'], str) or not asset['path']:
        raise ValueError('Explicit pion asset path required')
    payload = Path(asset['path']).read_bytes()
    if hashlib.sha256(payload).hexdigest() != ASSET_SHA256:
        raise ValueError('Rein–Sehgal pion asset hash mismatch')
    values = json.loads(payload)['header']['table']
    return rs.PionTable(**{key: jnp.asarray(value, dtype=jnp.float64) for key, value in values.items()})


def compile_coherent_rs(spec, *, interaction, observable, numerics=None, free_parameters=None):
    """Compile checked native xy density or the deterministic split-support total."""
    if not jax.config.x64_enabled:
        raise ValueError('Rein–Sehgal requires JAX x64')
    if not isinstance(interaction, Interaction):
        raise TypeError('Typed Interaction required')
    broad = spec.get('family_contract') == 'heading14-rs-v1'
    fields = ('schema_version', 'algorithm', 'configuration', 'reference_profile',
              'parameters', 'selectors', 'assets', 'constants', 'integrator_reads')
    _exact(spec, fields + (('family_contract','target_catalogue') if broad else ()), 'Rein–Sehgal manifest')
    if type(spec['schema_version']) is not int or spec['schema_version'] != 1:
        raise ValueError('Unsupported manifest schema')
    if (spec['algorithm'], spec['configuration']) != (ALGORITHM, 'Default'):
        raise NotImplementedError('Only the named original Rein–Sehgal model is supported')
    if not isinstance(spec['reference_profile'], str) or not spec['reference_profile'].strip():
        raise ValueError('Explicit reference profile required')

    selectors = spec['selectors']
    _exact(selectors, ('COH-UseModifiedPCAC', 'XSec-Integrator'), 'Discrete selectors')
    pcac = selectors['COH-UseModifiedPCAC']
    if type(pcac) is not bool or selectors['XSec-Integrator'] != INTEGRATOR:
        raise NotImplementedError('Explicit modified PCAC choice and named COHXSec dependency required')
    mixed = broad and is_native_weak_mix(interaction)
    if (interaction.process != 'COH' or interaction.hit_pdg is not None
            or (interaction.native_channel is not None and not mixed)):
        raise ValueError('Inclusive coherent interaction requires no hit species or channel selector')
    current = Current.NC if mixed else interaction.current
    probe, target = interaction.probe_pdg, interaction.target
    if current not in (Current.CC, Current.NC) or type(probe) is not int or abs(probe) not in LEPTON_MASSES:
        raise NotImplementedError('Signed neutrino CC or NC required')
    if target.kind != 'nucleus' or target.A < 2 or (not broad and target.pdg not in TARGET_MASSES):
        raise NotImplementedError('A stationary supported nuclear ion is required')
    binned = broad and observable == 'xy_bin'
    if observable not in (POINT_OBSERVABLE, TOTAL_OBSERVABLE) and not binned:
        if not broad:
            raise NotImplementedError('Only xy density or support-split total is supported')
        raise NotImplementedError('Unknown checked RS xy observable')
    integrated = observable == TOTAL_OBSERVABLE or binned
    if not broad and integrated and ((target.pdg, probe, current) not in TOTAL_PROFILES or (current == Current.CC and not pcac)):
        raise NotImplementedError('Total requires one of the three bounded target/probe/current profiles and CC modified PCAC')

    keys = rs.PARAMETER_KEYS
    _exact(spec['parameters'], keys, 'Configured model XML consumers')
    if not all(type(v) in (int, float) and math.isfinite(v) for v in spec['parameters'].values()):
        raise ValueError('Finite scalar XML defaults required')
    selected = keys if free_parameters is None else tuple(free_parameters)
    if len(set(selected)) != len(selected) or not set(selected) <= set(keys):
        raise ValueError('Select unique active model XML coordinates')
    reads = spec['integrator_reads']
    _exact(reads, INACTIVE_READS, 'Inactive COHXSec reads')
    if not all(type(v) in (int, float) and math.isfinite(v) for v in reads.values()):
        raise ValueError('Finite scalar inactive integrator reads required')
    registry = tuple(Parameter(ALGORITHM+'/Default', 'resolved XML', key, activity='active') for key in keys)
    if integrated:
        registry += tuple(Parameter(INTEGRATOR, 'resolved XML', key, activity='inactive') for key in INACTIVE_READS)

    explicit = spec['constants']
    _exact(explicit, ('point', 'target_masses_GeV', 'charged_lepton_masses_GeV'), 'Pinned constants')
    if (dict(explicit['point']) != CONSTANTS._asdict() or
            dict(explicit['target_masses_GeV']) != {str(k): v for k, v in TARGET_MASSES.items()} or
            dict(explicit['charged_lepton_masses_GeV']) != {str(k): v for k, v in LEPTON_MASSES.items()}):
        raise NotImplementedError('Only the pinned constants and masses are supported')
    numerics = CoherentRSNumerics() if numerics is None else numerics
    if not isinstance(numerics, CoherentRSNumerics):
        raise TypeError('Explicit CoherentRSNumerics required')
    table = _table(spec['assets'])
    if broad:
        from .coherent_ar import target_mass
        mt = target_mass(spec['target_catalogue'],target)
    else:
        mt = TARGET_MASSES[target.pdg]
    ml = LEPTON_MASSES[abs(probe)] if current == Current.CC else 0.
    options = dict(mass_number=target.A, target_mass=mt, lepton_mass=ml,
                   current=current.value, modified_pcac=pcac, table=table, constants=CONSTANTS)

    def prediction_batch(order):
        @jax.jit
        def predict(p, x):
            if integrated:
                rows = jax.lax.map(lambda row: rs.integral(p, row[0], y_order=order,
                                                          x_order=order+4, x_panels=8,
                                                          bounds=row[1:] if binned else None, **options), x)
            else:
                rows = jax.vmap(lambda row: rs.density(p, row[0], row[1], row[2], **options))(x)
            return Prediction(*(field[None, :] for field in rows))
        return predict

    @jax.jit
    def geometry_tie(points):
        energy, x, y = points.T
        xl, xh, yl, yh, above, _ = rs.limits(energy, mt, ml, current=current.value, constants=CONSTANTS)
        supported = above & (x >= xl) & (x <= xh) & (y >= yl) & (y <= yh)
        ep = jnp.where(supported, energy*y, 1.)
        momentum = jnp.sqrt(jnp.maximum(ep**2-CONSTANTS.pion_mass**2, 1e-100))
        u = (jnp.log10(momentum)-table.log10_min)/table.log10_step
        knot = jnp.round(u)
        eps = 16*jnp.finfo(jnp.float64).eps
        knot_energy = jnp.hypot(CONSTANTS.pion_mass, 10.**(table.log10_min + jnp.clip(knot, 0, 58)*table.log10_step))
        tie = (knot >= 0) & (knot <= 58) & (jnp.abs(ep-knot_energy) <= eps*jnp.maximum(ep, knot_energy))
        if current == Current.CC and pcac:
            yy = jnp.where(supported, y, .5)
            q2 = 2*x*yy*CONSTANTS.nucleon_mass*energy
            qmin = ml**2*yy/(1-yy)
            tie |= jnp.abs(q2-qmin) <= eps*jnp.maximum(jnp.abs(q2), jnp.abs(qmin))
        return (supported & tie)[None, :]

    fine = prediction_batch(numerics.fine_order)
    coarse = prediction_batch(numerics.order) if integrated else None
    coordinates = ('energy_GeV',) if integrated else ('energy_GeV', 'x', 'y')
    if binned:
        coordinates += ('x_lower','x_upper','y_lower','y_upper')
    measure = (Measure((), 'GeV^-2', 'per_nucleus', kind='integral' if binned else 'total',
                       support_description='Deterministic original RS xy support')
               if integrated else Measure(('x', 'y'), 'GeV^-2', 'per_nucleus',
                                          support_description='Native original RS xy density'))
    return CompiledCoherentRS(ALGORITHM, 'Default', spec['reference_profile'], interaction, observable,
                              coordinates, measure, keys, selected, jax.jit(lambda p, x: fine(p, x).total),
                              jax.jit(lambda p, x: coarse(p, x).total) if coarse else None, numerics,
                              fine, coarse, geometry_tie if not integrated and not broad else None,
                              registry, tuple((key, reads[key]) for key in INACTIVE_READS) if integrated else (),
                              broad)

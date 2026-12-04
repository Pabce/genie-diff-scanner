"""Checked native-chart photon resonance and coherent photon adapters."""

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re

import jax
import jax.numpy as jnp

from .compiled import CompiledModel, Numerics
from .contracts import Current, Interaction, Measure, Parameter, Prediction, Status
from ..assets import photon_sf
from ..models import high_energy_born as born
from ..models import photon_coherent as coherent
from ..models import photon_coherent_integrals as coherent_total
from ..models import photon_res as resonance
from ..models import photon_res_integrals as resonance_bin

RES = 'genie::PhotonRESPXSec'
COH = 'genie::PhotonCOHPXSec'
INTEGRATOR = 'genie::HELeptonXSec/Default'
RES_POINT = 'd2Sigma_dn1dn2'
RES_BIN = 'n1n2_bin'
COH_POINT = 'd3Sigma_dn1dn2dn3'
COH_TOTAL = 'support_split_total'
TARGETS = (1000060120, 1000180400, 1000822080)
HIT_MASSES = {2212: .938272081, 2112: .939565413}
FINAL_MASSES = {11: .0005109989461, 13: .1056583745, 15: 1.77686, 211: .13957018}
FINAL_TAGS = {f'outgoing_pdg={sign*pdg}': sign*pdg for pdg in FINAL_MASSES for sign in (1, -1)}
BORN = born.Constants(1.16639e-5, 80.385, 91.1876, 2.07002, 2.48009)
COHERENT = coherent.Constants(BORN, HIT_MASSES[2212], HIT_MASSES[2112],
                              FINAL_MASSES[11], FINAL_MASSES[13], FINAL_MASSES[15], 5.067730717679395)
SF_COMMIT = '25ea060c7e42c8492c95be69360699fb81d4fcae'
SF_IDENTITY = '8d103b2fb5ad40c45a850a51557071c093bfd47effb95710e70810a5b1db2d57'
SF_NAMES = frozenset(f'PhotonSF_hitnuc{hit}_hitlep{probe}.dat' for hit, probe in photon_sf.CHANNELS)
BIN_GEOMETRIES = ((2212, 14, 211), (2112, 12, 13))
BIN_ROW = (1e5, -.5, .4, .3, .45)
PANELS = ((0., .01, .03, .07, .15, .3, .5, 1.), (0., .1, .25, .5, 1.))

def _direct_outgoing(tag_text, mass_override=None):
    match=re.fullmatch(r'outgoing_pdg=(-?[1-9][0-9]*)',tag_text or '')
    if match is None:
        raise ValueError('Explicit nonzero outgoing PDG tag required')
    tag=int(match.group(1))
    # The known self-conjugate neutral pion has no negative PDG entry.
    if tag==-111:
        raise ValueError('Neutral pion requires its registered positive PDG code')
    if mass_override is not None and (type(mass_override) not in (int,float) or
                                      not math.isfinite(mass_override) or mass_override<0):
        raise ValueError('A finite nonnegative resolved outgoing PDG mass is required')
    known={**FINAL_MASSES,12:0.,14:0.,16:0.,111:.1349766}.get(abs(tag))
    if known is not None:
        if mass_override is not None and mass_override!=known:
            raise ValueError('Explicit mass conflicts with the pinned outgoing PDG mass')
        return tag,known
    if type(mass_override) not in (int,float) or not math.isfinite(mass_override) or mass_override<0:
        raise ValueError('Other registered outgoing tags require their explicit resolved PDG mass')
    return tag,float(mass_override)


@dataclass(frozen=True)
class PhotonNumerics(Numerics):
    """RES bin n1 coarse order, with n2 half and fine axes doubled."""

    order: int = 8
    relative_tolerance: float = 2e-7
    absolute_tolerance: float = 1e-28
    derivative_tolerance: float = 2e-6

    def __post_init__(self):
        super().__post_init__()
        if self.order < 4 or self.order % 2:
            raise ValueError('Photon RES bin order must be even and at least four')
        if not math.isfinite(self.derivative_tolerance) or self.derivative_tolerance <= 0:
            raise ValueError('Positive finite derivative tolerance required')


@dataclass(frozen=True)
class CompiledPhoton(CompiledModel):
    requires_checked_composition = True
    prediction_kernel: object = None
    refinement_kernel: object = None
    regularity_kernel: object = None
    inactive_parameters: tuple = ()
    parameter_registry: tuple = ()

    def raw_prediction(self, parameters, points):
        p, x = self._validate(parameters, points)
        return self.prediction_kernel(p, x)

    def _prediction(self, parameters, points):
        result = self.prediction_kernel(parameters, points)
        status, gradient, error = result.value_status, result.gradient_status, result.errors
        if self.refinement_kernel is not None:
            other = self.refinement_kernel(parameters, points)
            original_valid = status <= Status.PHYSICAL_ZERO
            valid = original_valid & (other.value_status <= Status.PHYSICAL_ZERO)
            error = jnp.where(valid, jnp.abs(result.values-other.values), jnp.nan)
            allowed = self.numerics.relative_tolerance * jnp.maximum(jnp.abs(result.values),
                                                                    self.numerics.absolute_tolerance)
            status = jnp.where(original_valid & ~valid, other.value_status, status)
            status = jnp.where(valid & (~jnp.isfinite(error) | (error > allowed)), Status.NONCONVERGED, status)
            gradient = jnp.where((gradient != Status.UNDEFINED_DERIVATIVE) &
                                 (other.gradient_status == Status.UNDEFINED_DERIVATIVE),
                                 Status.UNDEFINED_DERIVATIVE, gradient)
        eligible, tie = (True, False) if self.regularity_kernel is None else self.regularity_kernel(parameters, points)
        gradient = jnp.where((gradient == Status.UNQUALIFIED) & eligible, status, gradient)
        gradient = jnp.where(tie, Status.UNDEFINED_DERIVATIVE, gradient)
        return Prediction(result.values, status, jnp.where(status <= Status.PHYSICAL_ZERO, gradient, status), error)

    def _derivatives(self, parameters, points):
        active = set(self.parameter_names)-set(self.inactive_parameters)
        if len(set(self.free_parameters)) != len(self.free_parameters) or not set(self.free_parameters) <= active:
            raise ValueError('Select unique active owning XML coordinates')
        p, x = self._validate(parameters, points)
        prediction = self._prediction(p, x)
        if not bool(jnp.all(prediction.gradient_status <= Status.PHYSICAL_ZERO)):
            raise ValueError('Derivative unavailable for this status or chart geometry')
        if not self.free_parameters:
            return prediction.total, jnp.zeros((len(x), 0), dtype=jnp.float64), None, None, None
        vector = jnp.asarray([p[k] for k in self.free_parameters], dtype=jnp.float64)

        def differentiate(kernel):
            return jax.jacfwd(lambda v: kernel({**p, **dict(zip(self.free_parameters, v))}, x))(vector)

        scale = jnp.where(vector != 0, jnp.abs(vector), 1.)
        budget = self.numerics.derivative_tolerance * jnp.maximum(jnp.abs(prediction.total),
                                                                 self.numerics.absolute_tolerance)
        return (prediction.total, differentiate(self.kernel),
                differentiate(self.coarse_kernel) if self.coarse_kernel is not None else None,
                scale, budget)

    def _refined(self, derivative, other, tolerance):
        if other is not None and not bool(jnp.all(jnp.isfinite(other) & (jnp.abs(derivative-other) <= tolerance))):
            raise ValueError('Parameter/value-scaled derivative refinement did not converge')
        return self._checked_derivative(derivative, None)

    def jacobian(self, parameters, points):
        _, jac, other, scale, budget = self._derivatives(parameters, points)
        return self._refined(jac, other, budget[:, None]/scale if other is not None else None)

    def jvp(self, parameters, points, direction):
        value, jac, other, scale, budget = self._derivatives(parameters, points)
        direction = jnp.asarray(direction, dtype=jnp.float64)
        if direction.shape != (len(self.free_parameters),) or not bool(jnp.all(jnp.isfinite(direction))):
            raise ValueError('JVP direction must match selected coordinates')
        return value, self._refined(jac @ direction, other @ direction if other is not None else None,
                                    budget*jnp.sum(jnp.abs(direction)/scale) if other is not None else None)

    def vjp(self, parameters, points, cotangent):
        value, jac, other, scale, budget = self._derivatives(parameters, points)
        cotangent = jnp.asarray(cotangent, dtype=jnp.float64)
        if cotangent.shape != value.shape or not bool(jnp.all(jnp.isfinite(cotangent))):
            raise ValueError('VJP cotangent must match prediction points')
        return value, self._refined(cotangent @ jac, cotangent @ other if other is not None else None,
                                    (jnp.abs(cotangent) @ budget)/scale if other is not None else None)


def _tables(assets):
    if set(assets) != {'directory', 'source_commit', 'sha256'} or assets['source_commit'] != SF_COMMIT:
        raise ValueError('Explicit pinned twelve-table photon SF asset required')
    hashes = dict(assets['sha256'])
    identity = hashlib.sha256(json.dumps(hashes, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    if set(hashes) != SF_NAMES or identity != SF_IDENTITY:
        raise ValueError('Photon SF manifest does not match the sealed asset identities')
    if not isinstance(assets['directory'], str) or not assets['directory']:
        raise ValueError('Explicit photon SF asset directory required')
    path = Path(assets['directory'])
    for name, expected in hashes.items():
        if hashlib.sha256((path/name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Photon SF asset hash mismatch: {name}')
    return photon_sf.load(path)


def _near(a, b):
    tolerance = 32*jnp.finfo(jnp.float64).eps*jnp.maximum(jnp.abs(a), jnp.abs(b))
    return jnp.abs(a-b) <= tolerance


def _res_regularity(p, row, *, spline, hit_mass, outgoing_mass, pion, binned, reviewed):
    energy = row[0]
    xmin = p['Q2Grid-Min']/(2*energy*hit_mass) if binned else p['Q2Grid-Min']/2/energy/hit_mass
    span = -jnp.log(xmin)
    s = born.s_invariant(hit_mass, energy)
    floor = p['XGrid-Min']
    threshold = p['Xsec-Wmin']**2/s

    def x_at(n2):
        return jnp.exp(jnp.log(xmin)+span*n2)

    if not binned:
        x = x_at(row[2])
        sr = x*s
        tie = _near(x, floor) | jnp.any(_near(x, spline.x)) | _near(sr, hit_mass**2) | _near(sr, outgoing_mass**2)
        if pion:
            tie |= _near(x, threshold)
        # Both possible Born numerators are smooth above their mass branch
        # away from the forward endpoint and the literal flux pole.
        regular = (span > 0) & (sr > hit_mass**2) & (sr > outgoing_mass**2) & (row[1] < 1)
        return regular, tie

    lower, upper = x_at(row[3]), x_at(row[4])
    cut = jnp.maximum(floor, threshold) if pion else floor
    active = jnp.maximum(cut, lower)
    near_cut_edge = _near(cut, lower) | _near(cut, upper)
    near_knot = (cut <= upper) & (jnp.any(_near(active, spline.x)) | jnp.any(_near(upper, spline.x)))
    max_tie = (cut >= lower) & (cut <= upper) & _near(floor, threshold) if pion else False
    exact_chart = jnp.all(row == jnp.asarray(BIN_ROW))
    return reviewed & exact_chart, near_cut_edge | near_knot | max_tie


def _batch(row):
    @jax.jit
    def predict(p, points):
        result = jax.lax.map(lambda x: row(p, x), points)
        return Prediction(*(field.T for field in result))

    return predict


def _res_bind(spec, interaction, observable, numerics):
    if interaction.process != 'PhotonResonance' or interaction.hit_pdg not in HIT_MASSES or interaction.native_channel not in FINAL_TAGS:
        raise ValueError('PhotonRES requires a stationary p/n hit and an explicit signed outgoing PDG tag')
    if interaction.target.pdg not in TARGETS[:2]:
        raise NotImplementedError('PhotonRES supports stationary C12 and Ar40')
    if observable not in (RES_POINT, RES_BIN):
        raise NotImplementedError('PhotonRES exposes only the ordinary density and regular finite bin')
    hit, probe, tag = interaction.hit_pdg, interaction.probe_pdg, FINAL_TAGS[interaction.native_channel]
    free = spec['selectors']['assume_free_nucleon']
    fixed = {'born': BORN._asdict(), 'hit_masses_GeV': {str(k): v for k, v in HIT_MASSES.items()},
             'outgoing_masses_GeV': {str(k): v for k, v in FINAL_MASSES.items()}}
    if spec['constants'] != fixed:
        raise NotImplementedError('Only the pinned PhotonRES masses and constants are supported')
    tables = _tables(spec['assets'])
    opts = dict(target=interaction.target, hit_pdg=hit, probe_pdg=probe, outgoing_pdg=tag,
                hit_mass=HIT_MASSES[hit], outgoing_mass=FINAL_MASSES[abs(tag)], constants=BORN,
                assume_free_nucleon=free)
    binned = observable == RES_BIN
    reviewed = ((hit, probe, tag) in BIN_GEOMETRIES and not free and interaction.target.pdg == TARGETS[0]
                and numerics.order == 8)
    if binned and not (interaction.target.pdg == TARGETS[0] and (hit, probe, tag) in BIN_GEOMETRIES and not free):
        raise NotImplementedError('PhotonRES bins require one of the two sealed C12 interactions')

    @jax.jit
    def regularity(p, points):
        eligible, tie = jax.vmap(lambda row: _res_regularity(
            p, row, spline=tables[(hit, probe)], hit_mass=opts['hit_mass'], outgoing_mass=opts['outgoing_mass'],
            pion=abs(tag) == 211, binned=binned, reviewed=reviewed))(points)
        return eligible[None, :], tie[None, :]

    if binned:
        def batch(order):
            return _batch(lambda p, x: resonance_bin.prediction(
                tables, p, x[0], n1_bounds=x[1:3], n2_bounds=x[3:5],
                n1_order=order, n2_order=order//2, **opts))
        primary, refinement = batch(2*numerics.order), batch(numerics.order)
        coordinates = ('energy_GeV', 'n1_lower', 'n1_upper', 'n2_lower', 'n2_upper')
        measure = Measure((), 'GeV^-2', 'per_nucleus', kind='integral',
                          support_description='Regular finite native PhotonRES chart integral')
    else:
        primary = _batch(lambda p, x: resonance.prediction(tables, p, *x, **opts))
        refinement = None
        coordinates = ('energy_GeV', 'n1', 'n2')
        measure = Measure(('n1', 'n2'), 'GeV^-2', 'per_nucleon' if free else 'per_nucleus',
                          support_description='Literal ordinary native PhotonRES chart')
    inactive = () if abs(tag) == 211 else ('Xsec-Wmin',)
    return primary, refinement, regularity, coordinates, measure, resonance.KEYS, inactive


def _coh_bind(spec, interaction, observable, numerics):
    if interaction.process != 'PhotonCoherent' or interaction.hit_pdg is not None or interaction.native_channel is not None:
        raise ValueError('PhotonCOH requires an ion without a hit or outgoing channel selector')
    if observable not in (COH_POINT, COH_TOTAL):
        raise NotImplementedError('PhotonCOH exposes only the ordinary density and sealed full-support total')
    fixed = COHERENT._asdict()
    fixed['born'] = BORN._asdict()
    if spec['constants'] != fixed or spec['assets']:
        raise NotImplementedError('Only the pinned PhotonCOH masses and constants are supported')
    opts = dict(target=interaction.target, probe_pdg=interaction.probe_pdg, constants=COHERENT,
                assume_free_nucleon=spec['selectors']['assume_free_nucleon'])
    if observable == COH_POINT:
        return (_batch(lambda p, x: coherent.prediction(p, *x, **opts)), None, None,
                ('energy_GeV', 'n1', 'n2', 'n3'),
                Measure(('n1', 'n2', 'n3'), 'GeV^-2', 'per_nucleus',
                        support_description='Literal ordinary native PhotonCOH chart'), (), ())

    if interaction.target.pdg != TARGETS[0] or interaction.probe_pdg != 14 or numerics.order != 8:
        raise NotImplementedError('PhotonCOH full-support projection requires the sealed C12 +14 rules')

    def batch(orders):
        def row(p, x):
            energy = x[0]
            valid = jnp.isfinite(energy) & (energy > 0)
            return jax.lax.cond(
                energy == 1e5,
                lambda _: coherent_total.prediction(p, energy, orders=orders, rule='log-propagator',
                                                    panels=PANELS, threshold_map=True, **opts),
                lambda _: Prediction(jnp.full((1,), jnp.nan),
                                     jnp.asarray([jnp.where(valid, Status.UNSUPPORTED, Status.INVALID_INPUT)]),
                                     jnp.asarray([jnp.where(valid, Status.UNSUPPORTED, Status.INVALID_INPUT)]),
                                     jnp.full((1,), jnp.nan)),
                None)
        return _batch(row)

    return (batch((32, 8, 8)), batch((40, 12, 12)), None, ('energy_GeV',),
            Measure((), 'GeV^-2', 'per_nucleus', kind='total',
                    support_description='Sealed full native PhotonCOH chart'), (), ())


def compile_photon(spec, *, interaction, observable, numerics=None, free_parameters=None):
    """Bind one named stationary photon model and its checked native chart."""
    if spec.get('family_contract') == 'heading18-v1':
        from .photon_complete import compile_complete_photon
        return compile_complete_photon(spec, interaction=interaction, observable=observable,
                                       numerics=numerics, free_parameters=free_parameters)
    if not jax.config.x64_enabled:
        raise ValueError('Photon adapters require JAX x64')
    if not isinstance(interaction, Interaction):
        raise TypeError('Typed Interaction required')
    expected = {'schema_version', 'algorithm', 'configuration', 'reference_profile',
                'parameters', 'selectors', 'assets', 'constants'}
    if set(spec) != expected or type(spec['schema_version']) is not int or spec['schema_version'] != 1:
        raise ValueError('Exact version-1 photon manifest required')
    algorithm = spec['algorithm']
    if algorithm not in (RES, COH) or spec['configuration'] != 'Default':
        raise NotImplementedError('Only the named PhotonRES and PhotonCOH Default profiles are supported')
    if not isinstance(spec['reference_profile'], str) or not spec['reference_profile'].strip():
        raise ValueError('Explicit reference profile required')
    if (interaction.current != Current.CC or type(interaction.probe_pdg) is not int or
            abs(interaction.probe_pdg) not in (12, 14, 16) or interaction.target.kind != 'nucleus' or
            interaction.target.pdg not in TARGETS):
        raise NotImplementedError('Stationary ion with an explicit signed CC neutrino interaction required')
    selectors = spec['selectors']
    if (set(selectors) != {'XSec-Integrator', 'assume_free_nucleon'} or
            selectors['XSec-Integrator'] != INTEGRATOR or type(selectors['assume_free_nucleon']) is not bool):
        raise ValueError('Explicit native integrator and discrete assume-free selector required')
    numerics = PhotonNumerics() if numerics is None else numerics
    if not isinstance(numerics, PhotonNumerics):
        raise TypeError('Typed PhotonNumerics required')
    bind = _res_bind if algorithm == RES else _coh_bind
    primary, refinement, regularity, coordinates, measure, keys, inactive = bind(
        spec, interaction, observable, numerics)
    if set(spec['parameters']) != set(keys) or any(type(v) not in (int, float) or not math.isfinite(v)
                                                  for v in spec['parameters'].values()):
        raise ValueError('Exact finite owning XML defaults required')
    active = tuple(key for key in keys if key not in inactive)
    selected = active if free_parameters is None else tuple(free_parameters)
    if len(set(selected)) != len(selected) or not set(selected) <= set(active):
        raise ValueError('Select unique active owning XML coordinates')
    registry = tuple(Parameter(algorithm+'/Default', 'resolved XML', key,
                               activity='inactive' if key in inactive else 'active') for key in keys)
    return CompiledPhoton(
        algorithm, 'Default', spec['reference_profile'], interaction, observable,
        coordinates, measure, keys, selected, jax.jit(lambda p, x: primary(p, x).values[0]),
        jax.jit(lambda p, x: refinement(p, x).values[0]) if refinement is not None and algorithm == RES else None,
        numerics, primary, refinement, regularity, inactive, registry,
    )

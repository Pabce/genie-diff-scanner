"""Checked stationary HEDIS channel observables at retained continuous anchors."""
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp

from .compiled import CompiledModel, Numerics
from .contracts import Current, Interaction, Measure, Parameter, Prediction, Status
from ..assets import lhagrid, lhagrid_multi, lhapdf_alphas
from ..models import apfel_grid, hedis_lo as lo, hedis_lo_integrals as geometry
from ..models import hedis_lo_xsec as lo_xs, hedis_nlo_integrals as nlo_bin
from ..models import hedis_nlo_massless as nlo, hedis_nlo_xsec as nlo_xs

ALGORITHM = 'genie::HEDISPXSec'
DENSITY = 'd2Sigma_dx_dQ2'
BIN = 'hedis_w_q2_bin'
LO = 'lo_continuous'
NLO = 'nlo_continuous_log'
VALUE_GATE = 2e-7
DERIVATIVE_GATE = 2e-6
MANIFEST_KEYS = {
    'schema_version', 'algorithm', 'configuration', 'reference_profile', 'profile',
    'observable', 'interaction', 'quark', 'parameters', 'selectors', 'assets', 'anchors',
}
ASSETS = {
    LO: ('cteq6', 'ea59560a2a8ad9c777b078478df14c652eb499dd0cf696696160cc784e23146a',
         '84e6ff69d29e1e2d24787248f316c899687116efcf9b05344e6e672e20d83980'),
    NLO: ('HERAPDF15NLO_EIG', '19f403cffd19e9f484bbed9d9282a0f726efc0487b87a5cccf539c5e2a28cd9a',
          '5d2f9a983dd19a7f090550933a87fe397906389271431a6270a3bf70bda80718'),
}
QUALIFIED = frozenset({
    '7a309ccc4e0ee4ff2c489541d351cd49fdc8079c1e605a3c1c01d339958ed3c9',
    '4d018fb7a5368bbe1eb4af9802448744e2e408adeafdc0096d34c5f96312e0fa',
    'b71c7561070de0fc924ced753ebffaf3c20738e0f1424dca399558e4f027df4e',
    '5153aaa39ccb1713cb78b48966ca98fe1bb903bc4956101b9887d9b03c1b8b66',
    'dff34044aad899bc4f05916ee23a25e90c5223281e39a7491948cc8991140b95',
    '4df9970b85d1ea95d1e6d2d898a6d20b2efcdff6b4f1a7696d3b51c719062520',
    '84ef91b2fd9d5731d65fd29ea32e65055213840a0f02c658257f4ed5a63a7ad6',
    '046227f4f82fb09c7cd046743e1916fb90f039f2a3b20c02ef8a49d906811178',
})


def _digest(spec):
    assets = {key: value for key, value in spec['assets'].items() if key not in ('info_path', 'member_path')}
    return hashlib.sha256(json.dumps({**spec, 'assets': assets}, sort_keys=True, default=dict).encode()).hexdigest()


def channel_name(initial, sea, final):
    return f'quark:{initial}:{"sea" if sea else "valence"}:{final}'


def _asset(spec, profile, asset_root):
    if set(spec) != {'set', 'member', 'info_path', 'member_path', 'info_sha256', 'member_sha256'}:
        raise ValueError('Explicit HEDIS PDF set, central member and both file identities required')
    expected = ASSETS[profile]
    if (spec['set'], spec['info_sha256'], spec['member_sha256']) != expected or type(spec['member']) is not int or spec['member'] != 0:
        raise ValueError('Unsupported HEDIS PDF identity')
    root = Path.cwd() if asset_root is None else Path(asset_root)
    for key in ('info_path', 'member_path'):
        if not isinstance(spec[key], str) or not spec[key]:
            raise ValueError('Explicit HEDIS PDF file paths required')
    info, member = (root / spec[key] for key in ('info_path', 'member_path'))
    if hashlib.sha256(info.read_bytes()).hexdigest() != expected[1]:
        raise ValueError('HEDIS PDF metadata hash mismatch')
    if profile == LO:
        return lhagrid.prepare(lhagrid.load(member, expected_sha256=expected[2],
                                           force_positive=1, interpolator='logcubic')), None
    return (lhagrid_multi.prepare(lhagrid_multi.load(member, expected_sha256=expected[2],
                                                    force_positive=0, interpolator='logcubic')),
            lhapdf_alphas.load([(info, expected[1])]))


def _active(channel, profile):
    keys = set(lo_xs.KEYS)
    if channel.current == 'NC':
        return keys.difference(lo.CKM_KEYS)
    keys.difference_update(('MassZ', 'Rho', 'Sin2ThW'))
    if profile == LO:
        initial, final = abs(channel.initial), abs(channel.final)
        up, down = (initial, final) if initial in (2, 4, 6) else (final, initial)
        ckm = 'M'+'uct'[(up-2)//2]+'dsb'[(down-1)//2]
        keys.difference_update(set(lo.CKM_KEYS)-{ckm})
    return keys


@dataclass(frozen=True)
class CompiledHEDIS(CompiledModel):
    requires_checked_composition = True
    prediction_kernel: object = None
    coarse_prediction_kernel: object = None
    inactive_parameters: tuple = ()
    parameter_registry: tuple = ()

    def raw_prediction(self, parameters, points):
        p, x = self._validate(parameters, points)
        return self.prediction_kernel(p, x)

    def _prediction(self, parameters, points):
        fine = self.prediction_kernel(parameters, points)
        status = fine.value_status
        gradient = jnp.where((status <= Status.PHYSICAL_ZERO)
                             & (fine.gradient_status == Status.UNQUALIFIED), status, fine.gradient_status)
        error = fine.errors
        if self.coarse_prediction_kernel is not None:
            coarse = self.coarse_prediction_kernel(parameters, points)
            error = jnp.abs(fine.values-coarse.values)
            usable = status <= Status.PHYSICAL_ZERO
            converged = ((coarse.value_status <= Status.PHYSICAL_ZERO) & jnp.isfinite(error)
                         & (error <= self.numerics.relative_tolerance*jnp.maximum(jnp.abs(fine.values), 1e-30)))
            status = jnp.where(usable & ~converged, Status.NONCONVERGED, status)
            gradient = jnp.where((gradient <= Status.PHYSICAL_ZERO)
                                 & (coarse.gradient_status == Status.UNDEFINED_DERIVATIVE),
                                 Status.UNDEFINED_DERIVATIVE, gradient)
        gradient = jnp.where((status > Status.PHYSICAL_ZERO)
                             & (gradient != Status.UNDEFINED_DERIVATIVE), status, gradient)
        return Prediction(fine.values, status, gradient, error)

    def _selected(self, parameters, points):
        if (len(set(self.free_parameters)) != len(self.free_parameters)
                or not set(self.free_parameters) <= set(self.parameter_names)-set(self.inactive_parameters)):
            raise ValueError('Select unique structurally active HEDIS XML coordinates')
        return super()._selected(parameters, points)

    def _scale(self, vector):
        return jnp.stack([jnp.abs(v) if key == 'XGrid-Min' else jnp.maximum(jnp.abs(v), .1)
                          for key, v in zip(self.free_parameters, vector, strict=True)]) if vector.size else vector

    @staticmethod
    def _budget(value):
        return DERIVATIVE_GATE*jnp.maximum(jnp.abs(value), 1e-30)

    @staticmethod
    def _verify(result, coarse=None, budget=None):
        if not bool(jnp.all(jnp.isfinite(result))):
            raise ValueError('Nonfinite derivative in requested HEDIS domain')
        if coarse is not None and not bool(jnp.all(jnp.isfinite(coarse) & (jnp.abs(result-coarse) <= budget))):
            raise ValueError('Parameter/value-scaled HEDIS derivative refinement did not converge')
        return result

    def jacobian(self, parameters, points):
        fine, vector, coarse = self._selected(parameters, points)
        if not vector.size:
            return jnp.zeros((len(points), 0), dtype=jnp.float64)

        def with_value(v):
            value = fine(v)
            return value, value

        result, value = jax.jacrev(with_value, has_aux=True)(vector)
        if coarse is None:
            return self._verify(result)
        return self._verify(result, jax.jacrev(coarse)(vector), self._budget(value)[:, None]/self._scale(vector))

    def jvp(self, parameters, points, direction):
        fine, vector, coarse = self._selected(parameters, points)
        direction = jnp.asarray(direction, dtype=jnp.float64)
        if direction.shape != vector.shape or not bool(jnp.all(jnp.isfinite(direction))):
            raise ValueError('JVP direction must match selected coordinates')
        value, tangent = jax.jvp(fine, (vector,), (direction,))
        if coarse is None:
            return value, self._verify(tangent)
        previous = jax.jvp(coarse, (vector,), (direction,))[1]
        return value, self._verify(tangent, previous, self._budget(value)*jnp.sum(jnp.abs(direction)/self._scale(vector)))

    def vjp(self, parameters, points, cotangent):
        fine, vector, coarse = self._selected(parameters, points)
        value, pull = jax.vjp(fine, vector)
        cotangent = jnp.asarray(cotangent, dtype=jnp.float64)
        if cotangent.shape != value.shape or not bool(jnp.all(jnp.isfinite(cotangent))):
            raise ValueError('VJP cotangent must match prediction points')
        result = pull(cotangent)[0]
        if coarse is None:
            return value, self._verify(result)
        previous = jax.vjp(coarse, vector)[1](cotangent)[0]
        return value, self._verify(result, previous, jnp.dot(jnp.abs(cotangent), self._budget(value))/self._scale(vector))


def compile_hedis(spec, *, interaction, observable, numerics=None, free_parameters=None, asset_root=None):
    """Compile one explicit HEDIS quark channel with live XML table construction."""
    if not jax.config.x64_enabled:
        raise ValueError('Compiled HEDIS requires JAX x64')
    if (set(spec) != MANIFEST_KEYS or type(spec['schema_version']) is not int
            or spec['schema_version'] != 1):
        raise ValueError('Exact version-1 HEDIS manifest required')
    if (spec['algorithm'], spec['configuration']) != (ALGORITHM, 'Default'):
        raise NotImplementedError('Only the named HEDISPXSec/Default profile is supported')
    if not isinstance(spec['reference_profile'], str) or not spec['reference_profile'].strip():
        raise ValueError('Explicit HEDIS reference profile required')
    if not isinstance(interaction, Interaction):
        raise TypeError('Typed Interaction required')
    if observable not in (DENSITY, BIN) or observable != spec['observable']:
        raise NotImplementedError('HEDIS supports only the declared dx dQ2 density or finite W/Q2 bin')
    profile = spec['profile']
    if profile not in ASSETS:
        raise NotImplementedError('Only continuous LO and massless continuous-log NLO are supported')
    higher = profile == NLO
    binned = observable == BIN
    q = spec['quark']
    if (set(q) != {'initial', 'sea', 'final'} or type(q['initial']) is not int
            or type(q['final']) is not int or type(q['sea']) is not bool):
        raise ValueError('Explicit discrete HEDIS quark channel required')
    current, probe, hit = interaction.current, interaction.probe_pdg, interaction.hit_pdg
    if (interaction.process != 'DIS' or current not in (Current.CC, Current.NC)
            or interaction.target.kind == 'electron' or hit not in (2212, 2112)
            or probe not in (12, -12, 14, -14, 16, -16)
            or interaction.native_channel != channel_name(q['initial'], q['sea'], q['final'])):
        raise ValueError('Explicit matching HEDIS weak quark-channel interaction required')
    channel = lo.Channel(current.value, probe, hit, q['initial'], q['sea'], q['final'])
    channels = lo.channels(channel.current, probe, hit)
    if channel not in channels:
        raise ValueError('Unsupported native HEDIS quark channel')
    index = channels.index(channel)
    binding = dict(target=interaction.target.pdg, hit=hit, probe=probe, current=current.value,
                   kind=interaction.target.kind)
    if dict(spec['interaction']) != binding:
        raise ValueError('HEDIS manifest must match the supplied interaction')
    flags = spec['selectors']
    if (set(flags) != {'mass_terms', 'assume_free_nucleon', 'lepton_mass'}
            or any(type(flags[key]) is not bool for key in ('mass_terms', 'assume_free_nucleon'))):
        raise ValueError('Explicit HEDIS mass and assume-free selectors required')
    ml = flags['lepton_mass']
    if type(ml) not in (int, float) or not math.isfinite(ml) or ml < 0:
        raise ValueError('Finite nonnegative native outgoing lepton mass required')
    nominal = dict(spec['parameters'])
    if set(nominal) != set(lo_xs.KEYS) or any(
            type(v) not in (int, float) or not math.isfinite(v) for v in nominal.values()):
        raise ValueError('Complete finite seventeen-control HEDIS XML closure required')
    coordinates = ('energy_GeV', 'W_lower_GeV', 'W_upper_GeV', 'Q2_lower_GeV2', 'Q2_upper_GeV2') if binned else (
        'energy_GeV', 'x', 'Q2_GeV2')
    anchors = tuple(tuple(row) for row in spec['anchors'])
    if not anchors or any(len(row) != len(coordinates) or any(type(v) not in (int, float)
                            or not math.isfinite(v) for v in row) for row in anchors):
        raise ValueError('Explicit finite HEDIS anchor rows required')
    active = _active(channel, profile)
    names = lo_xs.KEYS
    selected = tuple(key for key in names if key in active) if free_parameters is None else tuple(free_parameters)
    if len(set(selected)) != len(selected) or not set(selected) <= active:
        raise ValueError('Select unique structurally active HEDIS XML coordinates')
    inactive = tuple(key for key in names if key not in active)
    registry = tuple(Parameter(ALGORITHM+'/Default', 'HEDIS-SF', key,
                               activity='active' if key in active else 'inactive') for key in names)
    policy = Numerics(order=12 if binned else 64, relative_tolerance=VALUE_GATE)
    if numerics is None:
        numerics = policy
    elif (not isinstance(numerics, Numerics) or numerics.order != policy.order
          or numerics.relative_tolerance > VALUE_GATE):
        raise ValueError('Only retained HEDIS rules and unchanged or tighter value gates are supported')

    pdf, alpha = _asset(spec['assets'], profile, asset_root)
    topology = apfel_grid.prepare(nominal['XGrid-Min']) if higher else None
    constants = lo.Constants(quark_masses=(0., 0., 0., 1.4, 4.75, 180.)) if higher else lo.Constants()
    options = dict(target=interaction.target, mass_terms=flags['mass_terms'], lepton_mass=ml,
                   assume_free_nucleon=flags['assume_free_nucleon'], constants=constants)
    qualified_profile = _digest(spec) in QUALIFIED
    count = interaction.target.Z if hit == 2212 else interaction.target.A-interaction.target.Z
    no_species = count == 0 and not options['assume_free_nucleon']
    mass = constants.proton_mass if hit == 2212 else constants.neutron_mass
    normalization = 'per_nucleon' if options['assume_free_nucleon'] or interaction.target.kind == 'nucleon' else 'per_nucleus'
    measure = Measure(() if binned else ('x', 'Q2'), 'GeV^-2' if binned else 'GeV^-4', normalization,
                      kind='integral' if binned else 'density',
                      support_description='Stationary selected native quark channel with continuous structure-function construction')
    shape = dict(nx=8, nq2=4, threshold=1) if higher else dict(nx=16, nq2=16, threshold=0)

    def build(rule):
        bin_order, coefficient_order = rule

        @jax.jit
        def predict(p, points):
            if higher:
                table = nlo_xs.build_tables(p, pdf, alpha, channels, topology, nlo_constants=nlo.Constants(1.4, 4.75),
                                            nlo_profile='continuous_log', order=coefficient_order, constants=constants, **shape)
                construction = table.value_status
            else:
                table = lo.structure_tables({key: p[key] for key in lo.KEYS}, pdf, (channel,),
                                            constants=constants, **shape)
                construction = jnp.where(table.defined, Status.OK, Status.INVALID_INPUT)
            on_vector = qualified_profile & jnp.all(jnp.asarray([p[key] == nominal[key] for key in names]))

            def row_prediction(row):
                energy = row[0]
                valid = jnp.all(jnp.isfinite(row)) & (energy > 0) & (p['Xsec-Wmin'] >= 0)
                if current == Current.NC:
                    valid &= p['Rho'] != 1
                if binned:
                    wl, wh, ql, qh = row[1:]
                    valid &= (wl >= mass) & (wh >= wl) & (ql > 0) & (qh >= ql)
                    bounds = dict(w_bounds=(wl, wh), q2_bounds=(ql, qh))
                    supported = geometry.rectangle_supported(p, channel, energy, mass, ml, **bounds)
                    empty = (wh <= jnp.maximum(wl, p['Xsec-Wmin'])) | (qh == ql)
                    w_tie = (wh > wl) & (qh > ql) & ((wl == p['Xsec-Wmin']) | (wh == p['Xsec-Wmin']))
                    if higher:
                        raw = nlo_bin.from_tables(p, table, channels, index, energy, order=bin_order,
                                                  **bounds, **options)
                    else:
                        value = geometry.integral(p, pdf, channel, energy, order=bin_order,
                                                  **bounds, **shape, **options)
                        status = jnp.where(jnp.isfinite(value), Status.OK, Status.NONCONVERGED)
                        raw = Prediction(value[None], status[None], jnp.asarray([Status.UNQUALIFIED]), jnp.asarray([jnp.nan]))
                else:
                    x, q2 = row[1:]
                    valid &= (x >= 0) & (x <= 1) & (q2 >= 0)
                    supported = jnp.asarray(True)
                    w = lo_xs.phase.positive_sqrt(mass*mass+q2*(1/jnp.where(x > 0, x, 1.)-1))
                    native_support = (x > 0) & lo_xs.phase.dis_supported(energy, mass, ml, w, q2, current=current)
                    empty = ~(native_support & (w >= p['Xsec-Wmin']))
                    w_tie = native_support & (w == p['Xsec-Wmin'])
                    if higher:
                        raw = nlo_xs.from_tables(p, table, channels, index, energy, x, q2, **options)
                    else:
                        value = lo_xs.from_tables(p, table, channel, energy, x, q2, **options)
                        status = jnp.where(jnp.isfinite(value), Status.OK, Status.INVALID_INPUT)
                        raw = Prediction(value[None], status[None], jnp.asarray([Status.UNQUALIFIED]), jnp.asarray([jnp.nan]))

                value, raw_status, raw_gradient = raw.values[0], raw.value_status[0], raw.gradient_status[0]
                on_row = on_vector & jnp.any(jnp.all(row == jnp.asarray(anchors), axis=1))
                structural_zero = (empty | no_species) & (value == 0)
                status = jnp.where(~valid, Status.INVALID_INPUT, jnp.where(construction != Status.OK, construction,
                    jnp.where(~supported, Status.UNSUPPORTED, jnp.where(raw_status > Status.PHYSICAL_ZERO, raw_status,
                    jnp.where(structural_zero, Status.PHYSICAL_ZERO,
                              jnp.where(on_row & (value > 0), Status.OK, Status.UNQUALIFIED))))))
                rho_tie = (current == Current.NC) & (p['Rho'] == 0) & ~empty & (not no_species)
                tie = ((not no_species) & w_tie) | rho_tie | (raw_gradient == Status.UNDEFINED_DERIVATIVE)
                grad = jnp.where((status <= Status.PHYSICAL_ZERO) | (status == Status.UNQUALIFIED),
                    jnp.where(tie, Status.UNDEFINED_DERIVATIVE,
                              jnp.where(structural_zero, Status.PHYSICAL_ZERO, Status.UNQUALIFIED)), status)
                value = jnp.where((status <= Status.PHYSICAL_ZERO) | (status == Status.UNQUALIFIED), value, jnp.nan)
                return value, status, grad

            values, status, gradient = jax.lax.map(row_prediction, points)
            return Prediction(values[None, :], status[None, :], gradient[None, :],
                              jnp.full((1, values.size), jnp.nan))

        return predict

    fine = build((20, 128))
    coarse = build((12, 128)) if binned else build((20, 64)) if higher else None
    return CompiledHEDIS(ALGORITHM, 'Default', spec['reference_profile'], interaction, observable, coordinates,
        measure, names, selected, lambda p, x: fine(p, x).values[0],
        (lambda p, x: coarse(p, x).values[0]) if coarse is not None else None, numerics,
        prediction_kernel=fine, coarse_prediction_kernel=coarse,
        inactive_parameters=inactive, parameter_registry=registry)

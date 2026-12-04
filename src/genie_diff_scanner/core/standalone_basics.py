"""Checked adapters for source-backed free elastic and total-only providers."""
from collections.abc import Mapping
from pathlib import Path
import math

import jax
import jax.numpy as jnp

from .compiled import Numerics
from .contracts import Current, Interaction, Measure, Parameter, Status
from .prediction_adapter import compile_prediction, scalar_prediction
from . import rosenbluth_projection
from ..assets.event_library import load as load_event_library
from ..models import event_library, free_elastic, free_weak, native_dispatch
from ..models.elastic_form_factors import elastic_form_factors, elastic_parameter_keys
from ..numerics.moving_boundary import gauss_legendre


_STANDARD = {'schema_version', 'algorithm', 'configuration', 'reference_profile',
             'parameters', 'assets'}
_Q2 = ('energy_GeV', 'Q2_GeV2')
_TOTAL = ('energy_GeV',)


def _manifest(spec, interaction, *, fields=(), keys=(), assets=False):
    if not isinstance(interaction, Interaction):
        raise TypeError('Typed Interaction required')
    if set(spec) != _STANDARD | set(fields) or type(spec['schema_version']) is not int or spec['schema_version'] != 1:
        raise ValueError('Exact version-1 family manifest required')
    if spec['configuration'] != 'Default':
        raise NotImplementedError('Explicit Default configuration required')
    if set(spec['parameters']) != set(keys):
        raise ValueError('Manifest must contain exactly its continuous XML parameters')
    if not assets and spec['assets']:
        raise ValueError('This family profile requires no external assets')


def _positive_constants(constants, names):
    if set(constants) != set(names) or any(type(v) not in (int, float) or
                                          not math.isfinite(v) or v <= 0 for v in constants.values()):
        raise ValueError('Explicit positive finite physical constants required')
    return constants


def _free_target(interaction, current, process, probes):
    if (interaction.current != current or interaction.process != process or
            interaction.probe_pdg not in probes or interaction.target.kind != 'nucleon' or
            interaction.hit_pdg != interaction.target.pdg or interaction.native_channel is not None):
        raise NotImplementedError(f'{process} adapter requires its explicit stationary free p/n interaction')


def _policy(numerics):
    if numerics is None:
        return Numerics()
    if not isinstance(numerics, Numerics):
        raise TypeError('Typed Numerics required')
    return numerics


def compile_rosenbluth(spec, *, interaction, observable, numerics=None, free_parameters=None):
    """Free Rosenbluth natural density and its checked physical projections."""
    model = spec['form_factor_model']
    options = dict(spec.get('form_factor_options', {}))
    if model == 'ZExp':
        if (set(options) != {'kmax', 'q4_limit'} or type(options['kmax']) is not int
                or options['kmax'] < 1 or type(options['q4_limit']) is not bool):
            raise ValueError('Explicit native elastic z-expansion topology required')
    elif 'form_factor_options' in spec:
        raise ValueError('Elastic expansion options are consumed only by ZExp')
    names = elastic_parameter_keys(model, options.get('kmax', 4)) + ('QEL-EM-XSecScale',)
    live_cut = 'EM-Q2-min' in spec['parameters']
    if live_cut:
        names += ('EM-Q2-min',)
    fields = ('form_factor_model', 'observable', 'selectors', 'constants', 'q2_min_GeV2',
              'qualification', 'parameter_consumers')
    _manifest(spec, interaction, keys=names, fields=fields+('form_factor_options',) if options else fields)
    _free_target(interaction, Current.EM, 'QEL', (11, -11))
    ff_consumer = ('genie::ZExpELFormFactorModel/Default' if model == 'ZExp'
                   else f'genie::{model}ELFormFactorsModel/Default')
    if spec['observable'] != 'dSigma_dQ2' or dict(spec['selectors']) != {
            'UseElFFTransverseEnhancement': False, 'ElasticFormFactorsModel': ff_consumer}:
        raise NotImplementedError('Explicit direct native elastic form factors required')
    if spec['selectors']['UseElFFTransverseEnhancement'] is not False:
        raise ValueError('Explicit Boolean transverse enhancement selector required')
    consumers = {k: ff_consumer for k in names}
    consumers['QEL-EM-XSecScale'] = 'genie::RosenbluthPXSec/Default'
    if live_cut:
        consumers['EM-Q2-min'] = 'genie::KPhaseSpace'
    if dict(spec['parameter_consumers']) != consumers:
        raise ValueError('Manifest consumer identities differ from the selected native paths')
    constants = _positive_constants(spec['constants'], ('proton_mass_GeV', 'neutron_mass_GeV', 'alpha', 'electron_mass_GeV'))
    fixed_cut = _positive_constants({'cut': spec['q2_min_GeV2']}, ('cut',))['cut']
    proton = interaction.hit_pdg == 2212
    mass = constants['proton_mass_GeV' if proton else 'neutron_mass_GeV']
    lepton = constants['electron_mass_GeV']
    numerics = _policy(numerics)

    def cut(p):
        return p['EM-Q2-min'] if live_cut else fixed_cut

    def density(p, energy, q2):
        ff = elastic_form_factors(model, p, q2, mass, **options)
        value = free_elastic.rosenbluth_dq2(energy, q2, mass, ff, proton=proton, alpha=constants['alpha'],
                                           scale=p['QEL-EM-XSecScale'], q2_min=cut(p), lepton_mass=lepton)
        return jnp.where(cut(p) > 0, value, jnp.nan)

    def integrated(order):
        rule = gauss_legendre(order)

        def evaluate(p, row):
            energy = row[0]
            lo, hi = free_elastic.native_em_q2_limits(energy, mass, lepton, cut(p))
            lo_safe = jnp.where(lo > 0, lo, 1.)

            def panel(left, right):
                width = jnp.log1p(jnp.maximum(right-left, 0.) / left)
                q2 = left * jnp.exp(width * rule.nodes)
                return width * jnp.dot(rule.weights, q2 * density(p, energy, q2))

            if model == 'BBA03':
                middle = jnp.clip(p['BBA03-Q2Max'], lo_safe, jnp.maximum(hi, lo_safe))
                value = panel(lo_safe, middle) + panel(middle, hi)
            else:
                value = panel(lo_safe, hi)
            return scalar_prediction(jnp.where(jnp.isfinite(density(p, energy, lo_safe)), value, jnp.nan))

        return evaluate

    coarse, projection_tie = None, None
    if observable == 'dSigma_dQ2':
        coordinates = _Q2
        measure = Measure(('Q2',), 'GeV^-4', 'per_nucleon', support_description='Pinned native electromagnetic Q² support')
        fine = lambda p, row: scalar_prediction(density(p, *row))
    elif observable == 'support_split_total':
        coordinates = _TOTAL
        measure = Measure((), 'GeV^-2', 'per_nucleon', kind='total',
                          support_description='Natural Q² density integral over its support')
        coarse, fine = integrated(numerics.order), integrated(2*numerics.order)
    elif observable in (rosenbluth_projection.ANGLE, rosenbluth_projection.BIN):
        args = (observable, model, mass, lepton, proton, constants['alpha'], cut)
        coordinates, measure, fine, projection_tie = rosenbluth_projection.build(*args, 2*numerics.order, options)
        if observable == rosenbluth_projection.BIN:
            _, _, coarse, _ = rosenbluth_projection.build(*args, numerics.order, options)
    else:
        raise NotImplementedError('Unknown free Rosenbluth density or projection')

    def boundary(p, rows, selection):
        result = (p['QEL-EM-XSecScale'] == 0) if 'QEL-EM-XSecScale' in selection else False
        lo, hi = free_elastic.native_em_q2_limits(rows[:, 0], mass, lepton, 0.)
        if model == 'BBA03' and 'BBA03-Q2Max' in selection:
            if observable == 'dSigma_dQ2':
                q2 = rows[:, 1]
                result |= (q2 == p['BBA03-Q2Max']) & (q2 >= jnp.maximum(lo, cut(p))) & (q2 <= hi)
            elif observable == rosenbluth_projection.ANGLE:
                q2 = free_elastic.q2_from_cosine(rows[:, 0], rows[:, 1], mass, lepton)
                result |= (q2 == p['BBA03-Q2Max']) & (q2 >= jnp.maximum(lo, cut(p))) & (q2 <= hi)
        if 'EM-Q2-min' not in selection:
            return result
        if projection_tie is not None:
            return result | projection_tie(p, rows)
        if observable == 'dSigma_dQ2':
            q2 = rows[:, 1]
            return result | ((q2 == cut(p)) & (q2 >= lo) & (q2 <= hi))
        return result | (cut(p) == hi) | ((cut(p) == lo) & (lo < hi))

    moments = {'AnomMagnMoment-N', 'AnomMagnMoment-P'}
    energy2 = {'EM-Q2-min', 'BBA03-Q2Max', 'QEL-T0', 'QEL-Tcut'}
    registry = tuple(Parameter(consumers[key], 'CommonParamList/MagnMoments' if key in moments else
                               'CommonParamList/Kinematics' if key == 'EM-Q2-min' else consumers[key], key,
                               activity='active', units='GeV^2' if key in energy2 else
                               'GeV' if key in ('EL-Mv', 'QEL-Mv') else '1')
                     for key in spec['parameters'])
    return compile_prediction(spec, interaction=interaction, observable=observable, coordinates=coordinates,
                              measure=measure, fine=fine, coarse=coarse, numerics=numerics,
                              free_parameters=free_parameters, registry=registry, boundary=boundary)


def compile_ahrens_nc(spec, *, interaction, observable, numerics=None, free_parameters=None):
    if 'selectors' in spec:
        from .ahrens_nuclear import compile_ahrens_nuclear
        return compile_ahrens_nuclear(spec, interaction=interaction, observable=observable,
                                      numerics=numerics, free_parameters=free_parameters)
    _manifest(spec, interaction, keys=free_weak.AHRENS_KEYS, fields=('constants',))
    _free_target(interaction, Current.NC, 'QEL', (12, -12, 14, -14, 16, -16))
    c = _positive_constants(spec['constants'], ('proton_mass_GeV', 'neutron_mass_GeV',
                                                'fermi_constant_GeV_minus2', 'q2_min_GeV2'))
    probe, hit = interaction.probe_pdg, interaction.hit_pdg
    mass = c['proton_mass_GeV' if hit == 2212 else 'neutron_mass_GeV']
    options = dict(probe_pdg=probe, hit_pdg=hit, mass=mass, gf=c['fermi_constant_GeV_minus2'], q2_min=c['q2_min_GeV2'])
    numerics = _policy(numerics)

    def point(p, row):
        energy, transfer = row
        prediction = _prediction(p, free_weak.ahrens_nc(p, energy, transfer, **options))
        low, high, above = free_weak.weak_q2_limits(energy, mass, mass, 0., q2_min=options['q2_min'])
        boundary = above & ((transfer == low) | (transfer == high))
        return prediction._replace(gradient_status=jnp.where(
            (prediction.value_status <= Status.PHYSICAL_ZERO) & boundary,
            Status.UNDEFINED_DERIVATIVE, prediction.gradient_status))

    def angle_transfer(energy, cosine):
        return 2*mass*energy**2*(1-cosine)/(mass+energy*(1-cosine))

    def integrated(order):
        def evaluate(p, row):
            energy = row[0]
            interval = {}
            valid = jnp.asarray(True)
            if observable in ('lepton_energy_bin', 'lepton_energy_angle_bin'):
                lower, upper = row[1], row[2]
                valid &= jnp.isfinite(lower) & jnp.isfinite(upper) & (lower >= 0) & (lower <= upper)
                qlow, qhigh = 2*mass*(energy-upper), 2*mass*(energy-lower)
                if observable == 'lepton_energy_angle_bin':
                    clo, chi = row[3], row[4]
                    valid &= jnp.isfinite(clo) & jnp.isfinite(chi) & (clo >= -1) & (chi <= 1) & (clo <= chi)
                    qlow = jnp.maximum(qlow, angle_transfer(energy, chi))
                    qhigh = jnp.minimum(qhigh, angle_transfer(energy, clo))
                interval = dict(q2_lower=qlow, q2_upper=qhigh)
            value = free_weak.q2_integral('AhrensNC', p, energy, order=order, **interval, **options)
            return _prediction(p, jnp.where(valid, value, jnp.nan))
        return evaluate

    def _prediction(p, value):
        valid = (p['QEL-Ma'] != 0) & (p['QEL-Mv'] != 0)
        return scalar_prediction(jnp.where(valid, value, jnp.nan))

    coarse = None
    if observable == 'dSigma_dQ2':
        coordinates, fine = _Q2, point
        measure = Measure(('Q2',), 'GeV^-4', 'per_nucleon')
    elif observable in ('total', 'support_split_total'):
        coordinates = _TOTAL
        measure = Measure((), 'GeV^-2', 'per_nucleon', kind='total',
                          support_description='Native Q² density with explicit support integration')
        coarse, fine = integrated(numerics.order), integrated(2*numerics.order)
    elif observable == 'dSigma_dEprime':
        coordinates = ('energy_GeV', 'Eprime_GeV')
        measure = Measure(('Eprime',), 'GeV^-3', 'per_nucleon',
                          support_description='Exact two-body recoil energy map; full azimuth')

        def fine(p, row):
            energy, outgoing = row
            transfer = 2*mass*(energy-outgoing)
            value = free_weak.ahrens_nc(p, energy, jnp.maximum(0., transfer), **options)
            valid = jnp.isfinite(outgoing) & (outgoing >= 0)
            return _prediction(p, jnp.where(valid, 2*mass*value, jnp.nan))
    elif observable == 'dSigma_dcostheta':
        coordinates = ('energy_GeV', 'costheta')
        measure = Measure(('costheta',), 'GeV^-2', 'per_nucleon',
                          support_description='Exact two-body outgoing direction map; full azimuth')

        def fine(p, row):
            energy, cosine = row
            transfer = angle_transfer(energy, cosine)
            jacobian = 2*mass**2*energy**2/(mass+energy*(1-cosine))**2
            value = free_weak.ahrens_nc(p, energy, transfer, **options)
            valid = jnp.isfinite(cosine) & (jnp.abs(cosine) <= 1)
            return _prediction(p, jnp.where(valid, jacobian*value, jnp.nan))
    elif observable in ('lepton_energy_bin', 'lepton_energy_angle_bin'):
        coordinates = ('energy_GeV', 'Eprime_lower_GeV', 'Eprime_upper_GeV')
        if observable == 'lepton_energy_angle_bin':
            coordinates += ('costheta_lower', 'costheta_upper')
        measure = Measure((), 'GeV^-2', 'per_nucleon', kind='integral',
                          support_description='Exact two-body curve in the lab energy/angle rectangle; full azimuth')
        coarse, fine = integrated(numerics.order), integrated(2*numerics.order)
    else:
        raise NotImplementedError('Unsupported stationary free NC elastic observable')
    owner = 'genie::AhrensNCELPXSec/Default'
    registry = []
    for key in spec['parameters']:
        layer = ('CommonParamList/MagnMoments' if key.startswith('AnomMagnMoment-') else
                 'CommonParamList/QuasiElastic' if key.startswith('QEL-') else
                 'CommonParamList/WeakInt' if key == 'WeinbergAngle' else owner)
        unit = 'GeV' if key in ('QEL-Ma', 'QEL-Mv') else 'radians' if key == 'WeinbergAngle' else '1'
        registry.append(Parameter(owner, layer, key, activity='active', units=unit))
    return compile_prediction(spec, interaction=interaction, observable=observable, coordinates=coordinates,
                              measure=measure, fine=fine, coarse=coarse, numerics=numerics,
                              free_parameters=free_parameters, registry=registry)


def compile_norm(spec, *, interaction, observable, numerics=None, free_parameters=None):
    _manifest(spec, interaction, keys=('NormScale',))
    if observable != 'total':
        raise NotImplementedError('NormXSec returns an energy-independent normalization, without a density')

    def point(p, row):
        prediction = native_dispatch.norm_prediction(p, target=interaction.target)
        return scalar_prediction(jnp.where(jnp.isfinite(row[0]) & (row[0] >= 0), prediction.values[0], jnp.nan))

    measure = Measure((), 'GeV^-2', 'per_nucleus', kind='total', support_description='NormXSec normalization channel')
    registry = (Parameter('genie::NormXSec/Default', 'explicit resolved XML', 'NormScale', activity='active', units='1'),)
    return compile_prediction(spec, interaction=interaction, observable=observable, coordinates=_TOTAL,
                              measure=measure, fine=point, numerics=numerics, free_parameters=free_parameters,
                              registry=registry)


def compile_event_library(spec, *, interaction, observable, numerics=None, free_parameters=None, asset_root=None):
    _manifest(spec, interaction, fields=('constants',), assets=True)
    if observable != 'total':
        raise NotImplementedError('EvtLibPXSec is a native total-only graph provider')
    if (interaction.target.kind != 'nucleus' or interaction.hit_pdg is not None or
            interaction.probe_pdg not in (12, -12, 14, -14, 16, -16) or
            interaction.current not in (Current.CC, Current.NC)):
        raise NotImplementedError('EvtLib requires the declared per-nucleus CC/NC graph channel')
    if len(spec['assets']) != 1 or not isinstance(spec['assets'][0], Mapping):
        raise ValueError('One portable EvtLib graph asset required')
    asset, = spec['assets']
    if set(asset) != {'path', 'sha256'}:
        raise ValueError('Portable EvtLib asset path and SHA256 required')
    path = Path(asset['path'])
    if not path.is_absolute():
        if asset_root is None:
            raise ValueError('Relative asset paths require an explicit asset_root')
        root = Path(asset_root).resolve()
        path = (root / path).resolve()
        if not path.is_relative_to(root):
            raise ValueError('Relative asset path escapes asset_root')
    graphs, _ = load_event_library(path, expected_sha256=asset['sha256'])
    constants = _positive_constants(spec['constants'], ('graph_unit_GeV_minus2',))

    def point(_, row):
        result = event_library.total(graphs, row[0], target_pdg=interaction.target.pdg,
                                     probe_pdg=interaction.probe_pdg, current=interaction.current.value,
                                     graph_unit=constants['graph_unit_GeV_minus2'])
        # The graph's derivative status refers to energy. This XML operator
        # has no parameter coordinates, including at interpolation knots.
        coordinate_status = (result.gradient_status == Status.UNQUALIFIED) | (
            result.gradient_status == Status.UNDEFINED_DERIVATIVE)
        gradient = jnp.where((result.value_status <= Status.PHYSICAL_ZERO) & coordinate_status,
                             result.value_status, result.gradient_status)
        return result._replace(gradient_status=gradient)

    measure = Measure((), 'GeV^-2', 'per_nucleus', kind='total',
                      support_description='Pinned ROOT TGraph linear interpolation and extrapolation')
    return compile_prediction(spec, interaction=interaction, observable=observable, coordinates=_TOTAL,
                              measure=measure, fine=point, numerics=numerics, free_parameters=free_parameters)

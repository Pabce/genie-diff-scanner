"""Common checked access to the source-completed free KLN profile."""
import math

import jax.numpy as jnp

from .compiled import Numerics
from .contracts import Current, Interaction, Measure, Parameter, Target
from .prediction_adapter import compile_prediction, scalar_prediction
from .weak_res import _topology, _total_geometry, _width_cap
from ..models import res_bskln, res_em, res_weak


def compile_kln(spec, *, interaction, observable, numerics=None, free_parameters=None):
    required = {'schema_version', 'algorithm', 'configuration', 'reference_profile', 'parameters',
                'assets', 'constants', 'selectors', 'resonance'}
    if set(spec) != required or spec['assets']:
        raise ValueError('Exact KLN-completed manifest required')
    if spec['configuration'] != 'KLN-completed':
        raise NotImplementedError('Advertised KLN NoPauliBlock lacks required BSKLN entries; use an explicit completed profile')
    if not isinstance(interaction, Interaction) or interaction.current not in (Current.CC, Current.NC):
        raise TypeError('Explicit weak RES interaction required')
    probe, hit, current = interaction.probe_pdg, interaction.hit_pdg, interaction.current.value
    resonance = spec['resonance']
    res_weak._selectors(current, probe, hit, resonance)
    if (interaction.process != 'RES' or interaction.native_channel != f'resonance:{resonance}' or
            interaction.target != Target(hit, 1, int(hit == 2212), 'nucleon')):
        raise NotImplementedError('Exact selected stationary free-hit resonance required')
    expected = {'lepton_model': 'KLN', 'vector_model': 'MiniBooNE', 'axial_model': 'MiniBooNE',
                'assume_free_nucleon': True, 'registry_completion': 'explicit_BSKLN_entries'}
    if dict(spec['selectors']) != expected or spec['selectors']['assume_free_nucleon'] is not True:
        raise NotImplementedError('Pinned KLN/MiniBooNE profile with explicit registry completion required')
    profile = res_bskln.Profile('KLN', 'MiniBooNE', 'MiniBooNE')
    keys = res_bskln.parameter_keys(current, profile)
    p0 = spec['parameters']
    if set(p0) != set(keys) or any(type(v) not in (int, float) or not math.isfinite(v) for v in p0.values()):
        raise ValueError('Exact continuous source controls required')
    constants = {key: tuple(value) if key in ('masses', 'widths') else value
                 for key, value in spec['constants'].items()}
    c = res_weak.Constants()
    if constants != c._asdict():
        raise ValueError('Explicit pinned KLN constants required')
    counts = res_weak.normalization_counts(p0, c)
    if any(n < 3 or n > 25001 for n in counts):
        raise NotImplementedError('Native BW normalization count outside the bounded profile')
    options = dict(current=current, probe=probe, hit=hit, resonance=resonance, counts=counts, constants=c, profile=profile)
    numerics = Numerics(order=48, relative_tolerance=2e-6) if numerics is None else numerics
    if not isinstance(numerics, Numerics):
        raise TypeError('Typed Numerics required')
    coarse = None
    if observable == 'd2Sigma_dW_dQ2':
        coordinates = ('energy_GeV', 'W_GeV', 'Q2_GeV2')
        measure = Measure(('W', 'Q2'), 'GeV^-5', 'per_nucleon')
        fine = lambda p, row: scalar_prediction(res_bskln.density(p, *row, **options))
    elif observable == 'resonance_total':
        coordinates = ('energy_GeV',)
        measure = Measure((), 'GeV^-2', 'per_nucleon', kind='total', support_description='Deterministic support-split KLN density integral')

        def integrated(order):
            return lambda p, row: scalar_prediction(res_bskln.integral(p, row[0], w_order=order, q_order=order, **options))

        coarse, fine = integrated(numerics.order), integrated(2*numerics.order)
    else:
        raise NotImplementedError('Only W/Q² density and support-split KLN total are available')

    ir = res_em.INDEX[resonance]
    own, general = res_weak.WIDTH_KEYS[ir], res_weak.WIDTH_KEYS[1]

    def boundary(p, rows, selection):
        geometry_live = bool(set(selection) & {'Wcut', own, general})
        _, topology = _topology(p, c, resonance, counts[resonance])
        guard = (own in selection) & topology
        if not geometry_live:
            return guard
        cap = _width_cap(p, c, resonance)
        if observable == 'd2Sigma_dW_dQ2':
            energy, w, q2 = rows.T
            allowed = res_weak.support(c, energy, w, q2, current=current, probe=probe, hit=hit)
            return guard | (allowed & (((w == p['Wcut']) & (w <= cap)) | ((w == cap) & (w < p['Wcut']))))
        lower, upper, angular, above = _total_geometry(p, c, rows[:, 0], current, probe, hit, resonance)
        live_upper = jnp.minimum(p['Wcut'], cap)
        widths_tie = (ir != 1) & (p[own] == p[general]) & (cap <= p['Wcut'])
        overlap = (upper > lower) & (live_upper <= angular)
        return guard | (above & ((upper == lower) | (overlap & ((p['Wcut'] == cap) | widths_tie | (live_upper == angular)))))

    owner = 'genie::KuzminLyubushkinNaumovRESPXSec/KLN-completed'
    helicity = 'genie::RSHelicityAmplModel'+('CC' if current == 'CC' else 'NCp' if hit == 2212 else 'NCn')+'/Default'
    registry = tuple(Parameter(helicity if key == 'WeinbergAngle' else owner, 'explicit completed XML', key,
                               activity='inactive' if key in res_weak.WIDTH_KEYS and key not in (own, general) else 'active')
                     for key in p0)
    return compile_prediction(spec, interaction=interaction, observable=observable, coordinates=coordinates,
                              measure=measure, fine=fine, coarse=coarse, numerics=numerics,
                              free_parameters=free_parameters, registry=registry, boundary=boundary)

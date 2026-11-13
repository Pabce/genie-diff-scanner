"""Compiled access to the explicit P33 profile and its supported observables."""
import math

import jax.numpy as jnp

from .compiled import Numerics
from .contracts import Current, Interaction, Measure, Parameter, Prediction, Status
from .prediction_adapter import compile_prediction
from ..models import res_p33, res_p33_observables


def compile_p33(spec, *, interaction, observable, numerics=None, free_parameters=None):
    required = {'schema_version', 'algorithm', 'configuration', 'reference_profile',
                'parameters', 'assets', 'constants', 'selectors'}
    if set(spec) != required or set(spec['parameters']) != set(res_p33.PARAMETER_KEYS) or spec['assets']:
        raise ValueError('Exact explicit P33 profile and all four continuous inputs required')
    if spec['configuration'] != 'ExplicitNoLegacyChild':
        raise NotImplementedError('Native Default cannot construct its declared legacy child; use the explicit diagnostic profile')
    if not isinstance(interaction, Interaction):
        raise TypeError('Typed Interaction required')
    current, probe, hit = interaction.current, interaction.probe_pdg, interaction.hit_pdg
    target = interaction.target
    if (current not in (Current.CC, Current.NC) or abs(probe) not in (12, 14, 16) or hit not in (2212, 2112) or
            interaction.process != 'RES' or interaction.native_channel != 'P33(1232)' or target.kind == 'electron' or
            (target.kind == 'nucleon' and target.pdg != hit)):
        raise NotImplementedError('An explicit P33(1232) stationary-hit weak RES interaction is required')
    centers = 1 if target.kind == 'nucleon' else target.Z if hit == 2212 else target.A - target.Z
    normalization = 'per_nucleon' if target.kind == 'nucleon' else 'per_nucleus'
    selectors = dict(spec['selectors'])
    if (set(selectors) != {'running-gamma', 'TurnOnPauliSuppr'} or type(selectors['running-gamma']) is not str or
            type(selectors['TurnOnPauliSuppr']) is not bool):
        raise ValueError('Explicit native width and Pauli selectors required')
    constants = spec['constants']
    if set(constants) != set(res_p33.Constants._fields) or any(
            type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in constants.values()):
        raise ValueError('Explicit positive finite P33 constants required')
    options = dict(current=current.value, probe=probe, hit=hit, constants=res_p33.Constants(**constants),
                   running_gamma=selectors['running-gamma'], turn_on_pauli=selectors['TurnOnPauliSuppr'],
                   scattering_centers=centers)
    numerics = Numerics(order=24, relative_tolerance=3e-6) if numerics is None else numerics
    if not isinstance(numerics, Numerics):
        raise TypeError('Typed Numerics required')

    def prediction(result):
        # None of the four XML coordinates moves the support: the phase-space
        # inputs, pion threshold and optional Pauli joins are explicit constants.
        status = result.value_status[None]
        return Prediction(result.value[None], status, status, jnp.asarray(result.error)[None])

    coarse = None
    if observable == 'd2Sigma_dW_dQ2':
        coordinates = ('energy_GeV', 'W_GeV', 'Q2_GeV2')
        measure = Measure(('W', 'Q2'), 'GeV^-5', normalization)
        fine = lambda p, row: prediction(res_p33.density(p, *row, **options))
    elif observable == 'd2Sigma_dEprime_dcostheta':
        coordinates = ('energy_GeV', 'Eprime_GeV', 'costheta_l')
        measure = Measure(('Eprime', 'costheta_l'), 'GeV^-3', normalization,
                          support_description='Stationary massive-lepton map, azimuth integrated')
        fine = lambda p, row: prediction(res_p33_observables.outgoing_density(p, *row, **options))
    elif observable == 'supported_WQ2_box':
        coordinates = ('energy_GeV', 'W_lower_GeV', 'W_upper_GeV', 'Q2_lower_GeV2', 'Q2_upper_GeV2')
        measure = Measure((), 'GeV^-2', normalization, kind='integral',
                          support_description='Explicit W/Q² box above the charged-pion threshold')

        def integrated(order):
            return lambda p, row: prediction(res_p33_observables.supported_box(
                p, row[0], w_bounds=row[1:3], q2_bounds=row[3:5], w_order=order, q_order=order, **options))

        coarse, fine = integrated(numerics.order), integrated(2*numerics.order)
    else:
        raise NotImplementedError('P33 full native total encounters native-valid undefined charged-pion density')
    owner = 'genie::P33PaschosLalakulichPXSec/ExplicitNoLegacyChild'
    units = {'FermiConstant': 'GeV^-2', 'RES-Ma': 'GeV', 'RES-Mv': 'GeV', 'CabibboAngle': 'radians'}
    source_reads = dict(zip(res_p33.PARAMETER_KEYS, ('290:2', '293:3', '294:4', '297:5')))
    registry = tuple(Parameter(owner, 'explicit diagnostic XML', key, activity='active', units=units[key],
                               source_read='src/Physics/Resonance/XSection/P33PaschosLalakulichPXSec.cxx:'+source_reads[key])
                     for key in spec['parameters'])
    return compile_prediction(spec, interaction=interaction, observable=observable, coordinates=coordinates,
                              measure=measure, fine=fine, coarse=coarse, numerics=numerics,
                              free_parameters=free_parameters, registry=registry)

"""Checked signed CC and EM SuSAv2 QE rectangle with portable source assets."""
import math

import jax.numpy as jnp

from .compiled import Numerics
from .contracts import Current, Interaction, Parameter, Status
from .prediction_adapter import compile_prediction
from .susav2 import ASSET_HASHES
from .tensor_dispatch import relocate_tensor_assets
from ..models import nuclear_general, qel_susav2_general as point, qel_tensor_totals as rectangle
from ..numerics.moving_boundary import gauss_legendre


OBSERVABLE = 'native_MECXSec_domain_projection'


def tensor_parameter(algorithm, configuration, key, *, inactive=False):
    units = 'GeV' if key.startswith(('RFG-NucRemovalE', 'FermiMomentumTable::', 'q0-Blend-', 'q-Blend-')) or key == 'NSV-Q3Max' else (
        'GeV^2' if key == 'EM-Q2-min' else '1')
    owner, layer = algorithm+'/'+configuration, 'resolved XML'
    if key.startswith('FermiMomentumTable::'):
        owner, layer = 'genie::FermiMomentumTable', key.split('::')[1]
    elif key == 'EM-Q2-min':
        owner, layer = 'genie::KPhaseSpace', 'CommonParamList/Kinematics'
    elif key == 'CKM-Vud':
        layer = 'CommonParamList/CKM'
    elif key.startswith('RFG-NucRemovalE@'):
        layer = 'CommonParamList/FermiGas'
    elif key == 'NSV-Q3Max':
        owner, layer = 'genie::MECXSec/Default', 'CommonParamList/MultiNucleons'
    elif key.startswith('QvalueShift'):
        owner = 'genie::QvalueShifter/Default'
    return Parameter(owner, layer, key, activity='inactive' if inactive else 'active', units=units)


def compile_qe_rectangle(spec, *, interaction, numerics=None, free_parameters=None, asset_root=None):
    fields = {'schema_version', 'algorithm', 'configuration', 'reference_profile', 'parameters',
              'assets', 'selectors', 'constants', 'profile', 'source_recipe'}
    if (set(spec) != fields or spec['source_recipe'] != 'MECXSec-rectangle' or
            (spec['algorithm'], spec['configuration']) != ('genie::SuSAv2QELPXSec', 'SuSAv2')):
        raise ValueError('Exact named SuSAv2 Config1 rectangle manifest required')
    if not isinstance(interaction, Interaction):
        raise TypeError('Typed Interaction required')
    target, probe, hit = interaction.target, interaction.probe_pdg, interaction.hit_pdg
    if (target.kind != 'nucleus' or target.pdg not in (1000060120, 1000180400)
            or interaction.process != 'QEL' or interaction.native_channel is not None
            or probe not in (11, 12, -12, 14, -14, 16, -16)
            or interaction.current != (Current.EM if probe == 11 else Current.CC)
            or hit not in (2212, 2112)):
        raise NotImplementedError('Selected stationary C12/Ar40 EM or signed CC QE hit required')
    if dict(spec['selectors']) != {'Model-Config': 1, 'FermiMomentumTable': 'SuSA'} or type(spec['selectors']['Model-Config']) is not int:
        raise ValueError('Named Config1 SuSA source selectors required')
    p = dict(spec['profile'])
    if set(p) != {'target_pdg', 'probe_pdg', 'hit_pdg', 'kf_target_pdg', 'kf_reference_pdg', 'qvalue_shifter', 'reference_q_value'}:
        raise ValueError('Complete selected QE target/table/shifter recipe required')
    kf_target = 1000200400 if target.A == 40 else 1000060120
    if ((p['target_pdg'], p['probe_pdg'], p['hit_pdg'], p['kf_target_pdg'], p['kf_reference_pdg']) !=
            (target.pdg, probe, hit, kf_target, 1000060120) or type(p['qvalue_shifter']) is not bool
            or not p['qvalue_shifter'] and p['reference_q_value'] is not None):
        raise ValueError('Native Config1 target/table/shifter route disagrees with the interaction')
    nucleus = nuclear_general.Target(target.A, target.Z, hit == 2112)
    profile = point.Profile(nucleus, probe, hit, 'SuSA', kf_target, 1000060120,
                            p['qvalue_shifter'], p['reference_q_value'])
    constants = dict(spec['constants'])
    if set(constants) != {'incident_mass', 'final_mass', 'hit_mass', 'recoil_mass', 'alpha', 'fermi_constant'} or any(
            type(v) not in (int, float) or not math.isfinite(v) or v < 0 or (v == 0 and k != 'incident_mass')
            for k, v in constants.items()):
        raise ValueError('Explicit physical lepton, hit, recoil and coupling constants required')
    if (probe == 11 and constants['incident_mass'] != constants['final_mass']) or (probe != 11 and constants['incident_mass'] != 0):
        raise ValueError('Physical incident mass must match the declared lepton species')
    keys = point.parameter_keys(profile, spec['parameters']) | {'NSV-Q3Max'}
    if set(spec['parameters']) != keys:
        raise ValueError('Exact live tensor, shift and domain controls required')
    if len(spec['assets']) != 1:
        raise ValueError('Exactly one selected native QE species tensor required')
    asset, = relocate_tensor_assets(spec['assets'], asset_root)
    if (set(asset) != {'path', 'sha256', 'kind', 'policy'} or asset['kind'] != profile.kind
            or asset['sha256'] != ASSET_HASHES[profile.kind] or asset['policy'] not in ('strict', 'g21_verified_zero_tail')):
        raise ValueError('Explicit selected C12 native tensor identity and loader policy required')
    tensor = point.load_tensor(asset['path'], profile, expected_sha256=asset['sha256'], policy=asset['policy']).tensor
    numerics = Numerics(order=4, relative_tolerance=3e-6) if numerics is None else numerics
    if not isinstance(numerics, Numerics):
        raise TypeError('Typed Numerics required')

    def build(order):
        rule = gauss_legendre(order)

        def evaluate(values, row):
            result = rectangle.integral(tensor, profile, values, row[0], rule, **constants)
            return result._replace(gradient_status=jnp.where(result.gradient_status == Status.UNQUALIFIED,
                                                            result.value_status, result.gradient_status))
        return evaluate

    def boundary(values, rows, selected):
        return ('NSV-Q3Max' in selected) & (rows[:, 0] == values['NSV-Q3Max'])

    registry = tuple(tensor_parameter(spec['algorithm'], spec['configuration'], key,
                    inactive=target.pdg == 1000060120 and not profile.qvalue_shifter and key == point.CARBON)
                    for key in spec['parameters'])
    return compile_prediction(spec, interaction=interaction, observable=OBSERVABLE, coordinates=('energy_GeV',),
                              measure=rectangle.MEASURE, fine=build(2*numerics.order), coarse=build(numerics.order),
                              numerics=numerics, free_parameters=free_parameters, registry=registry, boundary=boundary, sequential_rows=True)

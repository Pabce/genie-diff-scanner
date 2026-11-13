"""Compiled direct Nieves/Simo/Vacas MEC profiles with immutable tensor inputs."""
import math

from .compiled import Numerics
from .contracts import Current, Interaction, Measure, Parameter
from .mec_map import controls, scaler_parameter
from .prediction_adapter import compile_prediction
from ..assets.manifest import AssetManifest
from ..assets.tensors import read_tensor_bytes
from ..models import mec_map_integrals, mec_nieves, mec_nieves_integrals, nuclear_general
from ..numerics.moving_boundary import gauss_legendre


def compile_nieves_mec(spec, *, interaction, observable, numerics=None, free_parameters=None, asset_root=None):
    fields = {'schema_version', 'algorithm', 'configuration', 'reference_profile', 'parameters', 'assets',
              'profile', 'constants'}
    if set(spec) != fields or spec['configuration'] != 'Default':
        raise ValueError('Exact direct Nieves MEC Default manifest required')
    if not isinstance(interaction, Interaction):
        raise TypeError('Typed Interaction required')
    target, probe, current = interaction.target, interaction.probe_pdg, interaction.current
    if (target.kind != 'nucleus' or interaction.process != 'MEC' or abs(probe) not in (12, 14, 16) or
            current not in (Current.CC, Current.NC)):
        raise NotImplementedError('Explicit nuclear weak MEC interaction required')
    raw = dict(spec['profile'])
    expected = {'tensor_target_pdg', 'target_q_value', 'channel', 'signed_response', 'available_full_all', 'qvalue_shifter_consumer'}
    scaler = raw.pop('scale_consumer', None)
    if scaler is not None and scaler not in ('genie::MECScaleVsW/Default', 'genie::MECScaleVsW/MECScaleNieves1000060120'):
        raise ValueError('Explicit native MECScaleVsW consumer required')
    if set(raw) != expected or raw['qvalue_shifter_consumer'] not in (None, 'genie::QvalueShifter/Default', 'genie::QvalueShifter/2p2h'):
        raise ValueError('Complete selected native tensor and shifter profile required')
    shifter = raw.pop('qvalue_shifter_consumer')
    channel = raw['channel']
    if (channel == 'inclusive' and interaction.native_channel is not None or
            channel != 'inclusive' and interaction.native_channel != channel):
        raise ValueError('Explicit selected tensor subset must agree with the native channel')
    hit_pair = 2000000201 if channel in ('pn', 'delta_pn') else None
    if interaction.hit_pdg != hit_pair:
        raise ValueError('Native pn subset requires the np cluster; inclusive/all subsets leave the hit unset')
    nuclear = nuclear_general.Target(target.A, target.Z)
    available = tuple(raw.pop('available_full_all'))
    if (len(available) != len(set(available)) or any(type(v) is not int or v // 100000000 != 10 for v in available) or
            raw['tensor_target_pdg'] != mec_nieves.resolve_tensor_target(nuclear, available)):
        raise ValueError('Declared tensor target differs from the native exact/fallback route')
    profile = mec_nieves.Profile(nuclear, probe, current=current.value, qvalue_shifter=shifter is not None,
                                 scale_vs_w=scaler is not None, **raw)
    if profile.tensor_target_pdg is None:
        raise NotImplementedError('Native target mapping has no tensor route for this light target')
    integrate = observable in ('guard_q0_q3_bin', 'native_domain_total')
    is_total = observable == 'native_domain_total'
    if scaler is not None and is_total:
        raise NotImplementedError('MECScaleVsW uses the checked finite map integral; owning-total map domain is unprepared')
    if scaler is None:
        keys, bind, identities = set(spec['parameters']), lambda p: p, {key: (key, None) for key in spec['parameters']}
    else:
        keys, bind, identities = controls(spec['parameters'])
    expected_keys = mec_nieves.parameter_keys(profile, keys) | ({'NSV-Q3Max'} if is_total else set())
    if keys != expected_keys:
        raise ValueError('Exact live selected Nieves MEC controls required')
    constants = dict(spec['constants'])
    expected_constants = {'fermi_constant', 'incident_mass', 'final_mass'} | ({'threshold_energy'} if is_total else set())
    if set(constants) != expected_constants or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0
                                                    for v in constants.values()):
        raise ValueError('Explicit finite native masses and coupling required')
    if constants['fermi_constant'] <= 0 or constants['incident_mass'] != 0 or constants['final_mass'] != profile.final_mass:
        raise ValueError('Explicit pinned neutrino and final-lepton masses required')
    if is_total and hit_pair is None and constants['threshold_energy'] != profile.final_mass:
        raise ValueError('Native hit-unset threshold is the final-lepton mass')
    suffix = 'Delta' if channel.startswith('delta') else 'Full'
    kind_all, kind_pn = suffix+'All', suffix+'pn'
    entries = [{**row, 'construction_inputs': [dict(item) for item in row['construction_inputs']]} for row in spec['assets']]
    manifest = AssetManifest.from_dict({'schema_version': 1, 'assets': entries})
    if {record.id for record in manifest.records} != {'FullAll', kind_all, kind_pn} or any(
            record.loader != 'hadron-tensor' or record.policy != 'strict' or record.construction_inputs for record in manifest.records):
        raise ValueError('Exactly the native guard, all, and pn tensor dependencies required')
    roots = {} if asset_root is None else {entry.root: asset_root for entry in manifest.records}
    tensors = {}
    for item in manifest.read_verified(roots):
        data = read_tensor_bytes(item.payload, expected_sha256=item.record.sha256, policy='strict', source_name=item.record.path)
        if data.kind != item.record.id or 1000000000+10000*data.z+10*data.a != profile.tensor_target_pdg:
            raise ValueError('Wrong native tensor target or response kind')
        tensors[item.record.id] = data.tensor
    bundle = mec_nieves.TensorBundle(tensors['FullAll'], tensors[kind_all], tensors[kind_pn])
    numerics = Numerics(order=8, relative_tolerance=3e-6) if numerics is None else numerics
    if not isinstance(numerics, Numerics):
        raise TypeError('Typed Numerics required')

    def rule(order):
        nodes = gauss_legendre(order)
        if is_total:
            return lambda p, row: mec_nieves_integrals.native_total(bundle, profile, p, row[0], nodes, **constants)
        if scaler is not None:
            options = {key: value for key, value in constants.items() if key != 'incident_mass'}
            return lambda p, row: mec_map_integrals.integral_q0_q3(bundle, profile, bind(p), row[0], row[1:],
                                                                  nodes, nodes, **options)
        return lambda p, row: mec_nieves_integrals.integral_q0_q3(bundle, profile, p, row[0], row[1:], nodes, **constants)

    if integrate:
        coordinates = ('energy_GeV',) if is_total else ('energy_GeV', 'q0_lower_GeV', 'q0_upper_GeV', 'q3_lower_GeV', 'q3_upper_GeV')
        measure = Measure((), 'GeV^-2', 'per_nucleus', kind='total' if is_total else 'integral',
                          support_description='Deterministic native MECXSec rectangle' if is_total else 'Stored guard q0/q3 rectangle')
        fine, coarse = rule(2*numerics.order), rule(numerics.order)
    elif observable == 'd2Sigma_dTl_dcostheta':
        coordinates, measure = ('energy_GeV', 'Tl_GeV', 'costheta_l'), mec_nieves.MEASURE
        fine = lambda p, row: mec_nieves.differential(bundle, profile, bind(p), *row, **constants)
        coarse = None
    else:
        raise NotImplementedError('Only direct Tl/cosθ density and supported native-domain projections are exposed')

    def boundary(p, _, selected):
        return (p[profile.scale_key] == 0) if profile.scale_key in selected else False

    def identity(name):
        key, index = identities[name]
        if key.startswith(('MECScaleVsW-', 'MECScleVsW-')):
            return scaler_parameter(scaler, key, index)
        if key == 'NSV-Q3Max':
            return Parameter('genie::MECXSec/Default', 'resolved XML', key, activity='active', units='GeV')
        owner = 'genie::NievesSimoVacasMECPXSec2016/Default' if key == profile.scale_key else shifter
        return Parameter(owner, 'resolved XML', key, activity='active', units='1')

    return compile_prediction(spec, interaction=interaction, observable=observable, coordinates=coordinates,
                              measure=measure, fine=fine, coarse=coarse, numerics=numerics,
                              free_parameters=free_parameters, registry=tuple(map(identity, spec['parameters'])),
                              boundary=boundary, sequential_rows=scaler is not None and integrate)

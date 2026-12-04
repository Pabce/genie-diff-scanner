"""Replay explicit quark densities and live native MEC XML map coordinates."""
from pathlib import Path

import jax
import numpy as np
import pytest

from genie_diff_scanner.core import Current, Interaction, Numerics, Status, Target, compile_model
from genie_diff_scanner.core.mec import EM_HASH
from genie_diff_scanner.models import mec_general
from genie_diff_scanner.reference.native_charts import read_rows
from test_heading04_extra_routes import GENIE, PRIOR, ROOT, read


@pytest.fixture(autouse=True)
def x64():
    with jax.enable_x64():
        yield


def _flatten(p):
    return {name: value for key, vector in p.items()
            for name, value in ([(f'{key}[{i}]', x) for i, x in enumerate(vector)]
                               if isinstance(vector, list) else [(key, vector)])}


@pytest.mark.parametrize('index', (10, 11))
def test_qpm_explicit_hit_quark_and_sea_common_density(index):
    root = GENIE/'data/evgen/pdfs'
    if not (root/'GRV98lo_patched.LHgrid').is_file():
        pytest.skip('Pinned external GRV98 grid required')
    f = read(PRIOR/'dis-general/total-integrand-standalone-v1/inputs.json')['cases'][index]
    options = f['options']
    spec = read(ROOT/'config/dis-qpm.json')
    p = {f'{role}:{key}': value for role, tree in f['parameters'].items() for key, value in tree.items()}
    spec['parameters'] = p
    spec['selectors']['hit_quark'] = options['hit_quark']
    spec['stationary_kinematics'].update(hit_mass=options['mass'], lepton_mass=options['lepton_mass'],
                                        incident_mass=options['lepton_mass'])
    interaction = Interaction(options['probe_pdg'], Current.EM, Target(**options['target']), 'DIS', options['hit_pdg'])
    key = 'xsec:DIS-EM-XSecScale'
    model = compile_model(spec, interaction=interaction, observable='dSigma_dxdy',
                          free_parameters=(key,), asset_root=root)
    rows = [[f['energy'], f['x'], f['y']]]
    result, tangent = model.jvp(p, rows, [1.])
    native = ROOT/'audit/heading-closure-3-4-5-2026-11-12/heading04-standalone/native-dis/native.jsonl'
    _, values = read_rows(native, expected_count=2)
    row = values[index-10]
    assert row['valid_process'] and row['valid_kinematics']
    np.testing.assert_allclose(result, row['value'], rtol=2e-9)
    assert not np.isclose(result[0], f['native'], rtol=1e-3)
    np.testing.assert_allclose(tangent, result/p[key], rtol=1e-13)
    fresh = compile_model(spec, interaction=interaction, observable='dis_fresh_owner_integrand',
                          free_parameters=(key,), asset_root=root)
    np.testing.assert_allclose(fresh.evaluate(p, rows).total, f['native'], rtol=5e-10)
    step = 1e-5
    upper, lower = (fresh.evaluate({**p, key: p[key]+sign*step}, rows).total for sign in (1., -1.))
    expected = (upper-lower)/(2*step)
    np.testing.assert_allclose(fresh.jvp(p, rows, [1.])[1], expected, rtol=3e-9)
    np.testing.assert_allclose(fresh.vjp(p, rows, [1.])[1], expected, rtol=3e-9)
    charm = fresh.parameter_registry[fresh.parameter_names.index('charm:Charm-Mass')]
    assert charm.activity == 'active'


def test_susav2_optional_map_native_points_and_selected_vector_element():
    root = GENIE/'data/evgen/hadron_tensors/crpa_susav2'
    asset = 'SuSAv2_1000060120_MEC_EM.dat'
    if not (root/asset).is_file():
        pytest.skip('Pinned C12 electromagnetic MEC tensor required')
    f = read(PRIOR/'mec-general/susa-v1/optional-xml-columns.json')
    baseline = read(PRIOR/'mec-general/susa-v1/baseline.json')
    qvalue = next(row['native']['reference_q_value'] for row in baseline['cases']
                  if row['native']['target'] == 1000060120 and row['native']['probe'] == 11)
    keys = set(mec_general.SCALER_REQUIRED + mec_general.SCALER_OPTIONAL) | {
        'EM-Q2-min', 'MEC-EM-XSecScale', mec_general.CARBON_REMOVAL, 'QvalueShiftDefault'}
    p = _flatten({key: f['parameters'][key] for key in keys})
    mass = .0005109989461
    spec = dict(schema_version=1, algorithm='genie::SuSAv2MECPXSec', configuration='Default',
                reference_profile='Native C12 EM optional MEC map and shifter', parameters=p,
                assets=[dict(path=asset, sha256=EM_HASH, policy='strict', kind='MEC_EM')],
                selectors={'FermiMomentumTable': 'SuSA', 'MECScaleAlg': 'genie::MECScaleVsW/Default',
                           'QvalueShifterAlg': 'genie::QvalueShifter/Default', 'weak_asset_profile': 'not_applicable'},
                profile=dict(target_pdg=1000060120, probe_pdg=11, kf_target_pdg=1000060120,
                             kf_reference_pdg=1000060120, reference_q_value=qvalue),
                constants=dict(incident_mass=mass, final_mass=mass, alpha=1/137.03599976, fermi_constant=1.16639e-5))
    interaction = Interaction(11, Current.EM, Target(1000060120, 12, 6), 'MEC')
    key = 'MECScaleVsW-Weights[0]'
    model = compile_model(spec, interaction=interaction, observable='d2Sigma_dTl_dcostheta',
                          free_parameters=(key,), asset_root=root)
    points = [row[2:5] for row in f['points'][:2]]
    value, tangent = model.jvp(p, points, [1.])
    np.testing.assert_allclose(value, f['native'][:2], rtol=2e-9)
    native = next(row['steps'][-1]['native_fd'][:2] for row in f['records'] if row['column'] == key)
    np.testing.assert_allclose(tangent, native, rtol=2e-6, atol=2e-13)
    parameter = model.parameter_registry[model.parameter_names.index(key)]
    assert parameter.consumer == spec['selectors']['MECScaleAlg']
    assert parameter.key == 'MECScaleVsW-Weights' and parameter.element == 0


def test_nieves_optional_live_map_common_box_selected_and_empty_operators():
    source = PRIOR/'mec-general'
    qualification = read(source/'map-integrals-cubic-v6/qualification.json')
    cases = read(source/'nieves-v3/fixtures.json')['cases']
    f = next(f for f in cases if tuple(f['native'][k] for k in ('target','probe','current','channel'))
             == (1000180400, 14, 'CC', 'inclusive'))
    native = f['native']
    root = GENIE/'data/evgen/hadron_tensors/nieves'
    if not all((root/Path(row['path']).name).is_file() for row in f['assets'].values()):
        pytest.skip('Pinned external Nieves tensor bundle required')
    assets = []
    for key, row in f['assets'].items():
        path = root/Path(row['path']).name
        assets.append(dict(id=key, root='nieves', path=path.name, sha256=row['sha256'], size_bytes=path.stat().st_size,
                           role='nominal', loader='hadron-tensor', policy='strict',
                           source_contract='NievesSimoVacasMECPXSec2016 native Ca40 reference', construction_inputs=[]))
    p = _flatten(qualification['parameters'])
    spec = dict(schema_version=1, algorithm='genie::NievesSimoVacasMECPXSec2016', configuration='Default',
                reference_profile='Native nineteen-control lower cubic and W weight map', parameters=p, assets=assets,
                constants={'fermi_constant': 1.16639e-5, 'incident_mass': 0., 'final_mass': native['final_mass']},
                profile={'tensor_target_pdg': f['profile']['tensor_target'], 'target_q_value': native['target_q_value'],
                         'channel': 'inclusive', 'signed_response': False, 'available_full_all': [1000200400],
                         'qvalue_shifter_consumer': 'genie::QvalueShifter/Default',
                         'scale_consumer': 'genie::MECScaleVsW/Default'})
    reaction = Interaction(14, Current.CC, Target(1000180400, 40, 18), 'MEC')
    names = ('MECScaleVsW-LowerLimitQ0[0]', 'MECScaleVsW-WValues[1]')
    model = compile_model(spec, interaction=reaction, observable='guard_q0_q3_bin', free_parameters=names,
                          asset_root=root, numerics=Numerics(order=4, relative_tolerance=3e-6, absolute_tolerance=1e-22))
    points = [[1., *qualification['bounds']]]
    expected = {row['parameter']: row['ad'] for row in qualification['columns']}
    result = model.evaluate(p, points)
    assert int(result.value_status[0, 0]) == Status.OK
    np.testing.assert_allclose(result.total, qualification['native'][-1], rtol=2e-9)
    np.testing.assert_allclose(model.jvp(p, points, [.3, .7])[1], [.3*expected[names[0]]+.7*expected[names[1]]], rtol=2e-8)
    np.testing.assert_allclose(model.vjp(p, points, [1.])[1], [expected[name] for name in names], rtol=2e-8)
    empty = compile_model(spec, interaction=reaction, observable='guard_q0_q3_bin',
                          free_parameters=(), asset_root=root, numerics=model.numerics)
    assert empty.jacobian(p, points).shape == (1, 0)


@pytest.mark.parametrize('channel', ('pn', 'delta_pn'))
def test_nieves_native_pair_subset_binds_actual_np_cluster(channel):
    source = PRIOR/'mec-general/nieves-v3/fixtures.json'
    f = next(row for row in read(source)['cases'] if tuple(row['native'][key] for key in
             ('target', 'probe', 'current', 'channel')) == (1000180400, 14, 'CC', channel))
    root = GENIE/'data/evgen/hadron_tensors/nieves'
    if not all((root/Path(row['path']).name).is_file() for row in f['assets'].values()):
        pytest.skip('Pinned external Nieves pair tensors required')
    assets = []
    for key, row in f['assets'].items():
        path = root/Path(row['path']).name
        assets.append(dict(id=key, root='nieves', path=path.name, sha256=row['sha256'], size_bytes=path.stat().st_size,
                           role='nominal', loader='hadron-tensor', policy='strict',
                           source_contract='Native selected Nieves np and guard tensors', construction_inputs=[]))
    native = f['native']
    name = 'MEC-CC-XSecScale'
    p = {name: 1.}
    spec = dict(schema_version=1, algorithm='genie::NievesSimoVacasMECPXSec2016', configuration='Default',
                reference_profile='Native np cluster subset in Ar40 with Ca40 reference', parameters=p, assets=assets,
                constants={'fermi_constant': 1.16639e-5, 'incident_mass': 0., 'final_mass': native['final_mass']},
                profile={'tensor_target_pdg': f['profile']['tensor_target'], 'target_q_value': native['target_q_value'],
                         'channel': channel, 'signed_response': False, 'available_full_all': [1000200400],
                         'qvalue_shifter_consumer': None})
    target = Target(1000180400, 40, 18)
    reaction = Interaction(14, Current.CC, target, 'MEC', 2000000201, channel)
    options = dict(observable='d2Sigma_dTl_dcostheta', asset_root=root)
    model = compile_model(spec, interaction=reaction, **options)
    rows = [[native['energy'], native['kinetic'], native['cosine']]]
    value, tangent = model.jvp(p, rows, [1.])
    np.testing.assert_allclose(value, native['value'], rtol=3e-11)
    np.testing.assert_allclose(tangent, value, rtol=3e-13)
    with pytest.raises(ValueError, match='np cluster'):
        compile_model(spec, interaction=Interaction(14, Current.CC, target, 'MEC', None, channel), **options)

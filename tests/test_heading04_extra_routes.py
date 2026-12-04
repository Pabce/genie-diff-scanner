"""Common native-density routes and the live KNO cached point contract."""
import json
from pathlib import Path
from genie_diff_scanner.genie_paths import genie_data_root

import jax
import numpy as np
import pytest

from genie_diff_scanner.core import Current, Interaction, Status, Target, compile_model, load_model_manifest
from genie_diff_scanner.models import free_weak
from genie_diff_scanner.models.qel_crpa_hybrid import CONFIGS


ROOT = Path(__file__).resolve().parents[1]
PRIOR = ROOT/'audit/full-port-execution-2026-10-31'
GENIE_DATA = genie_data_root()


@pytest.fixture(autouse=True)
def x64():
    with jax.enable_x64():
        yield


def read(path):
    return json.loads(path.read_text())


def test_native_stationary_ahrens_child_total_and_scale_column():
    fixture = read(PRIOR/'mec-general/empirical-nc-xml-v2/fixture.json')
    target = Target(1000180400, 40, 18)
    interaction = Interaction(14, Current.NC, target, 'QEL', 2212)
    p = fixture['parameters']['ahrens']
    spec = dict(schema_version=1, algorithm='genie::AhrensNCELPXSec', configuration='Default',
                reference_profile='Native Ar40 Ahrens integrand selected by empirical MEC', assets=[], parameters=p,
                constants=dict(mass=free_weak.PROTON_MASS, gf=free_weak.FERMI_CONSTANT,
                               hbarc=fixture['header']['hbarc'], radius=fixture['native'][0]['proton_radius']),
                selectors={'NuclearModelType': 'LocalFermiGas', 'XSec-Integrator': 'genie::QELXSec/Default',
                           'assume_free_nucleon': False})
    name = 'QEL-Ma'
    model = compile_model(spec, interaction=interaction, observable='support_split_total', free_parameters=(name,))
    result = model.evaluate(p, [[1.]])
    assert model.measure.normalization == 'per_nucleus'
    np.testing.assert_allclose(result.total, fixture['native'][0]['proton_total'], rtol=2e-8)
    points = [[1.]]
    step = 1e-5
    numerical = (model.evaluate({**p, name: p[name]+step}, points).total -
                 model.evaluate({**p, name: p[name]-step}, points).total)/(2*step)
    np.testing.assert_allclose(model.jvp(p, points, [1.])[1], numerical, rtol=2e-7)
    np.testing.assert_allclose(model.vjp(p, points, [1.])[1], numerical, rtol=2e-7)


def test_rs_em_common_ordinary_density_native_point_and_parameter_identity():
    f = read(PRIOR/'maid/fallback-rs-em-standalone-v1/input-2212.json')
    meta = f['meta']
    p = meta['parameters']
    constants = {**meta['constants'], 'lepton_mass': f['native_rows'][0]['lepton_mass'],
                 'masses': [row['mass'] for row in meta['resonances']],
                 'widths': [row['width'] for row in meta['resonances']]}
    spec = dict(schema_version=1, algorithm=meta['algorithm'], configuration=meta['profile'],
                reference_profile='Native free ordinary RS EM', parameters=p, assets=[], constants=constants,
                resonance=0, selectors={'HelicityAmplEMpAlg': 'genie::RSHelicityAmplModelEMp/Default',
                    'UseDRJoinScheme': True, 'BreitWignerWeight': True, 'BreitWignerNorm': True,
                    'assume_free_nucleon': True})
    interaction = Interaction(11, Current.EM, Target(2212, 1, 1, 'nucleon'), 'RES', 2212, 'resonance:0')
    name = 'RES-EM-XSecScale'
    model = compile_model(spec, interaction=interaction, observable='d2Sigma_dW_dQ2', free_parameters=(name,))
    rows = [row[3:] for row in f['rows'][:3]]
    value, tangent = model.jvp(p, rows, [1.])
    np.testing.assert_allclose(value, f['native'][:3], rtol=5e-12)
    np.testing.assert_allclose(tangent, value/p[name], rtol=1e-13)
    assert model.parameter_registry[model.parameter_names.index(name)].consumer.endswith('/EM-NoPauliBlock')


@pytest.mark.parametrize('index', (0, 2, 8))
def test_microscopic_qe_common_verified_point_and_required_missing_asset(index, tmp_path):
    f = read(PRIOR/'qel-crpa-hybrid/standalone-points-v1/inputs.json')['cases'][index]
    root = GENIE_DATA/'evgen/hadron_tensors/crpa_susav2'
    if not root.is_dir():
        pytest.skip('Native microscopic tensor bytes required')
    target, probe, hit, *row = f['row']
    p = dict(zip(f['keys'], f['vector']))
    kf = [key.rsplit('=', 1)[-1] for key in p if key.startswith('FermiMomentumTable::SuSA::p')]
    ref = int(next(iter(f['assets'])).split('=')[-1])
    model_name = f['model']
    asset_rows = []
    for key, saved in f['assets'].items():
        path = Path(saved['path'])
        asset_rows.append(dict(id=key, root='tensors', path=str(path.relative_to(root)), sha256=saved['sha256'],
                               size_bytes=path.stat().st_size, role='nominal', loader='hadron-tensor', policy='strict',
                               source_contract=f'GENIE native {saved["kind"]}', construction_inputs=[]))
    spec = dict(schema_version=1, algorithm='genie::SuSAv2QELPXSec', configuration=model_name,
                reference_profile='Native named microscopic tensor point', parameters=p, assets=asset_rows,
                selectors={'Model-Config': CONFIGS[model_name], 'Blend-Mode': f['blend_mode'], 'FermiMomentumTable': 'SuSA',
                           'QvalueShifterAlg': 'genie::QvalueShifter/Default'},
                constants={'final_mass': f['final_mass'], 'alpha': f['alpha'], 'fermi_constant': f['gf']},
                profile={'target_pdg': target, 'reference_pdg': ref, 'kf_target_pdg': int(kf[-1]),
                         'kf_reference_pdg': int(kf[0]), 'reference_q_value': f['reference_q_value']})
    path = tmp_path/'manifest.json'
    path.write_text(json.dumps(spec))
    spec = load_model_manifest(path)
    interaction = Interaction(probe, Current.CC, Target(target, 40, 20), 'QEL', hit)
    name = 'QEL-CC-XSecScale'
    options = dict(interaction=interaction, observable='d2Sigma_dTl_dcostheta', free_parameters=(name,))
    model = compile_model(spec, asset_root=root, **options)
    result = model.evaluate(p, [row])
    np.testing.assert_allclose(result.total, f['native'], rtol=5e-12)
    np.testing.assert_allclose(model.jvp(p, [row], [1.])[1], result.total/p[name], rtol=1e-13)
    missing = compile_model(spec, asset_root=tmp_path, **{**options, 'free_parameters': ()})
    assert int(missing.evaluate(p, [row]).value_status[0, 0]) == Status.MISSING_ASSET
    with pytest.raises(ValueError, match='required component'):
        missing.vjp(p, [row], [0.])


def test_kno_cached_common_point_replays_factor_and_live_cache_column():
    root = GENIE_DATA/'evgen/pdfs'
    if not (root/'GRV98lo_patched.LHgrid').is_file():
        pytest.skip('Pinned external GRV98 grid required')
    f = read(PRIOR/'dis-general/kno-standalone-v1/inputs.json')['cases'][12]
    spec = read(ROOT/'config/heading04-kno-cached-bin.json')
    p = spec['parameters']
    for name in p:
        role, key = name.split(':', 1)
        if role in ('join', 'hadronizer'):
            p[name] = f['parameters'][role][key]
    reaction = Interaction(11, Current.EM, Target(1000060120, 12, 6), 'DIS', 2212)
    weight = 'hadronizer:DIS-HMultWgt-vp-EM-m2'
    point = [f['coordinates']]
    names = ('join:Wcut', weight)
    model = compile_model(spec, interaction=reaction, observable='dSigma_dxdy', free_parameters=names, asset_root=root)
    bare_spec = spec['dis_manifest']
    bare = compile_model(bare_spec, interaction=reaction, observable='dSigma_dxdy', asset_root=root)
    value = model.evaluate(p, point)
    np.testing.assert_allclose(value.total, bare.evaluate(bare_spec['parameters'], point).total*f['native'], rtol=5e-12)
    cols = []
    for name in names:
        step = 1e-6
        upper, lower = (model.evaluate({**p, name: p[name]+sign*step}, point).total for sign in (1., -1.))
        cols.append(((upper-lower)/(2*step))[0])
    jac = model.jacobian(p, point)
    np.testing.assert_allclose(jac[0], cols, rtol=3e-6, atol=2e-16)
    np.testing.assert_allclose(model.vjp(p, point, [1.])[1], jac[0], rtol=5e-11, atol=1e-23)


def test_native_linear_rs_branches_keep_per_child_support_and_nested_operator():
    rs = read(ROOT/'config/weak-res-rs-density-cc.json')
    brs = read(ROOT/'config/weak-res-brs-density-cc.json')
    observable = 'd2Sigma_dW_dQ2'
    channel = 'resonance:0'
    interaction = Interaction(14, Current.CC, Target(2112, 1, 0, 'nucleon'), 'RES', 2112, channel)

    def wrapper(children, config):
        parameters = {}
        rows = []
        for i, child in enumerate(children):
            bindings = {key: f'child{i}:{key}' for key in child['parameters']}
            parameters.update({bindings[key]: value for key, value in child['parameters'].items()})
            parameters[f'LinearCoefficients-{i}'] = 1.
            rows.append(dict(manifest=child, observable=observable, native_channel=channel, bindings=bindings))
        return dict(schema_version=1, algorithm='genie::XSecLinearCombinations', configuration=config,
                    reference_profile='Explicit ordered native stationary RES', assets=[], children=rows,
                    parameters=parameters, normalise=False)

    # Both native children have a common retained anchor. Below the native
    # Q² cut the wrapper must preserve each child's physical zero.
    children = wrapper((rs, brs), 'RESXSec')
    outer = wrapper((children,), 'Default')
    name = 'child0:child0:RES-CC-XSecScale'
    model = compile_model(outer, interaction=interaction, observable=observable, free_parameters=(name,))
    points = [[5., 1.2, .2], [5., 1.2, .00001]]
    result = model.evaluate(outer['parameters'], points)
    submodel = compile_model(children, interaction=interaction, observable=observable, free_parameters=())
    sub = submodel.evaluate(children['parameters'], points)
    np.testing.assert_array_equal(sub.value_status, [[Status.OK, Status.PHYSICAL_ZERO],
                                                     [Status.OK, Status.PHYSICAL_ZERO]])
    np.testing.assert_allclose(result.total, sub.total, rtol=2e-14)
    expected = sub.values[0]/rs['parameters']['RES-CC-XSecScale']
    np.testing.assert_allclose(model.jacobian(outer['parameters'], points)[:, 0], expected, rtol=3e-13)
    np.testing.assert_allclose(model.jvp(outer['parameters'], points, [1.])[1], expected, rtol=3e-13)
    np.testing.assert_allclose(model.vjp(outer['parameters'], points, [1., 0.])[1],
                               [expected.sum()], rtol=3e-13)

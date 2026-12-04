"""Common family routes replay saved native values and exact active controls."""
import hashlib
import json
from pathlib import Path
from genie_diff_scanner.genie_paths import genie_data_root
import shutil

import jax
import numpy as np
import pytest

from genie_diff_scanner.core import Current, Interaction, Status, Target, compile_model
from genie_diff_scanner.core.bosted_christy import flatten_parameters
from genie_diff_scanner.models import bosted_christy, mec_nieves


ROOT = Path(__file__).resolve().parents[1]
GENIE_DATA = genie_data_root()
AUDIT = ROOT/'audit/full-port-execution-2026-10-31'
CARBON = Target(1000060120, 12, 6)


@pytest.fixture(autouse=True)
def x64():
    with jax.enable_x64():
        yield


def test_bosted_fit_elements_and_moving_cut_tie():
    f = json.loads((AUDIT/'bosted-christy/free-standalone-v2/inputs.json').read_text())
    row = f['cases'][0]
    c = bosted_christy.Constants(**f['response_constants'])._asdict()
    p = flatten_parameters(f['parameters'])
    spec = dict(schema_version=1, algorithm='genie::BostedChristyEMPXSec', configuration='Fit',
                reference_profile='Named stationary Fit neutron density', parameters=p, assets=[],
                constants={'response': c, 'alpha': f['cross_section_constants']['alpha'], 'free_w2_floor': 1.155})
    interaction = Interaction(11, Current.EM, Target(2112, 1, 0, 'nucleon'), 'RES', 2112)
    names = ('BostedChristyFitEM-NRXSecT1D[0]', 'BostedChristyFitEM-Q2min')
    model = compile_model(spec, interaction=interaction, observable='d2Sigma_dW_dQ2', free_parameters=names)
    points = [row['row'][4:7]]
    np.testing.assert_allclose(model.evaluate(p, points).total, row['native'], rtol=3e-13)
    leaf = model.parameter_registry[model.parameter_names.index(names[0])]
    assert leaf.key == 'BostedChristyFitEM-NRXSecT1D' and leaf.element == 0
    j = model.jacobian(p, points)
    assert np.isfinite(j).all() and j[0, 1] == 0.
    boundary = {**p, names[1]: points[0][2]}
    assert int(model.evaluate(boundary, points).gradient_status[0, 0]) == Status.UNDEFINED_DERIVATIVE


def test_kln_completed_point_matches_native_and_derivative_scale():
    inputs = json.loads((AUDIT/'weak-res/bskln-standalone-v1/inputs.json').read_text())
    case = next(row for row in inputs['cases'] if row['profile_name'] == 'KLN-completed')
    _, current, hit, probe, energy, w, q2, resonance = case['row']
    assert current == 0
    p = case['parameters']
    spec = dict(schema_version=1, algorithm='genie::KuzminLyubushkinNaumovRESPXSec2014', configuration='KLN-completed',
                reference_profile='Diagnostic native completion with all BSKLN reads explicit', parameters=p, assets=[],
                constants=case['constants'], resonance=resonance,
                selectors={'lepton_model': 'KLN', 'vector_model': 'MiniBooNE', 'axial_model': 'MiniBooNE',
                           'assume_free_nucleon': True, 'registry_completion': 'explicit_BSKLN_entries'})
    interaction = Interaction(probe, Current.CC, Target(hit, 1, int(hit == 2212), 'nucleon'), 'RES', hit, f'resonance:{resonance}')
    name = 'RES-CC-XSecScale'
    model = compile_model(spec, interaction=interaction, observable='d2Sigma_dW_dQ2', free_parameters=(name,))
    points = [[energy, w, q2]]
    value = model.evaluate(p, points).total
    np.testing.assert_allclose(value, case['native'], rtol=1e-9, atol=1e-27)
    np.testing.assert_allclose(model.vjp(p, points, [1.])[1], value/p[name], rtol=3e-13)


def test_uncached_kno_replays_selected_native_child_and_normalization(tmp_path):
    path = GENIE_DATA/'evgen/pdfs/GRV98lo_patched.LHgrid'
    if not path.is_file():
        pytest.skip('Pinned external GRV98 asset required')
    shutil.copyfile(path, tmp_path/path.name)
    profile = json.loads((AUDIT/'dis-general/kno-standalone-v1/inputs.json').read_text())['cases'][0]
    parts = profile['parameters']
    bare = json.loads((ROOT/'config/dis-qpm.json').read_text())
    bare['parameters'] = {role+':'+key: value for role, group in parts['dis'].items() for key, value in group.items()}
    bare['stationary_kinematics']['lepton_mass'] = profile['options']['lepton_mass']
    bare['stationary_kinematics']['incident_mass'] = profile['options']['lepton_mass']
    p = {**{'dis:'+k: v for k, v in bare['parameters'].items()},
         **{role+':'+k: v for role in ('join', 'hadronizer') for k, v in parts[role].items()}}
    name = 'join:NRB-EM-XSecScale'
    spec = dict(schema_version=1, algorithm='genie::KNOTunedQPMDISPXSec', configuration='Default',
                reference_profile='Uncached EM C12 direct fixture', parameters=p, assets=[], dis_manifest=bare,
                share_Wcut=False, selectors={'DISModel': 'genie::QPMDISPXSec/Default',
                                            'Hadronizer': 'genie::AGKYLowW2019/Default', 'UseCache': False})
    interaction = Interaction(11, Current.EM, CARBON, 'DIS', 2212)
    model = compile_model(spec, interaction=interaction, observable='dSigma_dxdy', free_parameters=(name,), asset_root=tmp_path)
    points = [profile['coordinates']]
    np.testing.assert_allclose(model.evaluate(p, points).total, profile['native'], rtol=3e-12)
    np.testing.assert_allclose(model.jacobian(p, points), [[profile['native']/p[name]]], rtol=3e-12)


def test_nieves_common_strict_tensor_and_status_contract(tmp_path):
    source = GENIE_DATA/'evgen/hadron_tensors/nieves'
    kinds = ('FullAll', 'Fullpn')
    assets = []
    for kind in kinds:
        file = source/f'HadTensor120-Nieves-1000060120-{kind}-20150210.dat'
        if not file.is_file():
            pytest.skip('Pinned external Nieves tensor bundle required')
        payload = file.read_bytes()
        (tmp_path/file.name).write_bytes(payload)
        assets.append(dict(id=kind, root='tensors', path=file.name, sha256=hashlib.sha256(payload).hexdigest(),
                           size_bytes=len(payload), role='nominal', loader='hadron-tensor', policy='strict',
                           source_contract='NievesSimoVacasMECPXSec2016 native C12 pair/guard', construction_inputs=[]))
    p = {'MEC-CC-XSecScale': 1.}
    spec = dict(schema_version=1, algorithm='genie::NievesSimoVacasMECPXSec2016', configuration='Default',
                reference_profile='Direct C12 native tensors', parameters=p, assets=assets,
                constants={'fermi_constant': 1.16639e-5, 'incident_mass': 0., 'final_mass': mec_nieves.MASSES[14]},
                profile={'tensor_target_pdg': CARBON.pdg, 'target_q_value': .017, 'channel': 'inclusive',
                         'signed_response': False, 'available_full_all': [CARBON.pdg], 'qvalue_shifter_consumer': None})
    interaction = Interaction(14, Current.CC, CARBON, 'MEC')
    model = compile_model(spec, interaction=interaction, observable='d2Sigma_dTl_dcostheta', asset_root=tmp_path)
    points = [[1., .6, .85]]
    expected = model.evaluate(p, points)
    assert float(expected.total[0]) > 0.
    np.testing.assert_allclose(model.jacobian(p, points)[:, 0], expected.total, rtol=2e-14)
    assert int(model.evaluate({'MEC-CC-XSecScale': -1.}, points).value_status[0, 0]) == Status.INVALID_INPUT

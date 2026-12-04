"""Common dispatch with resolved hybrid, Smith–Moniz and charm providers."""
import json
import shutil
from pathlib import Path
from genie_diff_scanner.genie_paths import genie_data_root

import jax
import numpy as np
import pytest

from genie_diff_scanner.assets import grv98
from genie_diff_scanner.core import Current, Interaction, Status, Target, compile_model, load_model_manifest
from genie_diff_scanner.models import charm_kovalenko, inelastic_phase_space, nuclear_smith_moniz


ROOT = Path(__file__).resolve().parents[1]
CARBON = Target(1000060120, 12, 6)


@pytest.fixture(autouse=True)
def x64():
    with jax.enable_x64():
        yield


@pytest.fixture
def grv_asset(tmp_path):
    source = genie_data_root()/'evgen/pdfs/GRV98lo_patched.LHgrid'
    if not source.is_file():
        pytest.skip('Pinned external GRV98 grid required')
    portable = tmp_path/source.name
    shutil.copyfile(source, portable)
    return dict(id='grv98_lo', root='pdf', path=portable.name, sha256=grv98.REFERENCE_SHA256,
                size_bytes=portable.stat().st_size, role='nominal', loader='grv98',
                policy='ROOT6.40-log-triangular', source_contract='genie::GRV98LO/Default', construction_inputs=[])


def test_smith_moniz_3d_scale_inactive_and_native96_value():
    base = ROOT/'audit/full-port-execution-2026-10-31/nuclear-smith-moniz/pilot-v2'
    metadata, *rows = map(json.loads, (base/'nominal.jsonl').read_text().splitlines())
    native = next(row for row in rows if row['probe'] == 14 and row['energy'] == 8. and row['momentum'] == .13)
    constants = {key: metadata[key] for key in nuclear_smith_moniz.Constants._fields}
    parameters = json.loads((base/'nominal-comparison.json').read_text())['parameters']
    kf_key, removal = 'FermiMomentumTable::Default::n@Pdg=1000060120', 'RFG-NucRemovalE@Pdg=1000060120'
    p = {**parameters, kf_key: native['resolved_fermi_momentum'], removal: native['resolved_binding_energy']}
    spec = dict(schema_version=1, algorithm='genie::SmithMonizQELCCPXSec', configuration='Dipole',
                reference_profile='C12 native utility fixed-state evidence', parameters=p, assets=[], constants=constants,
                selectors={'FermiMomentumTable': 'Default', 'UseParametrization': False,
                           'FormFactorsAlg': 'genie::LwlynSmithFFCC/Dipole',
                           'ElasticFormFactorsModel': 'genie::BBA07ELFormFactorsModel/Default',
                           'AxialFormFactorModel': 'genie::DipoleAxialFormFactorModel/Default'},
                medium={k: native[k] for k in ('initial_mass', 'final_mass', 'target_mass', 'lepton_mass')},
                fermi_cell={'target_pdg': CARBON.pdg, 'species': 'n'}, removal_key=removal)
    interaction = Interaction(14, Current.CC, CARBON, 'QEL', 2112)
    coordinates = [[native[k] for k in ('energy', 'q2', 'nu', 'momentum')]]
    density = compile_model(spec, interaction=interaction, observable='d3Sigma_dQ2_dnu_dp', free_parameters=('CKM-Vud',))
    assert density.inactive_parameters == ('QEL-CC-XSecScale',)
    np.testing.assert_allclose(density.evaluate(p, coordinates).total, native['value'], rtol=2e-13)
    np.testing.assert_allclose(density.vjp(p, coordinates, [1.])[1], [2*native['value']/p['CKM-Vud']], rtol=1e-12)
    with pytest.raises(ValueError, match='active continuous'):
        compile_model(spec, interaction=interaction, observable='d3Sigma_dQ2_dnu_dp', free_parameters=('QEL-CC-XSecScale',))
    projection = compile_model(spec, interaction=interaction, observable='native96_d2Sigma_dQ2_dnu',
                               free_parameters=('QEL-CC-XSecScale',))
    projected = projection.evaluate(p, [coordinates[0][:3]]).total
    assert float(projected[0]) > 0.
    np.testing.assert_allclose(projection.jacobian(p, [coordinates[0][:3]])[:, 0], projected/p['QEL-CC-XSecScale'], rtol=1e-12)


def test_kovalenko_common_asset_and_selected_operator(grv_asset, tmp_path):
    p = dict(zip(charm_kovalenko.KEYS, (.8*.0102, .8*.0028, .8*.0159, .56, .2, float(np.sqrt(.1)))))
    constants = {'hit_mass': .939565413, 'resonance_mass': 2.28646, 'lepton_mass': .1056583745, 'gf': 1.16639e-5}
    spec = dict(schema_version=1, algorithm='genie::KovalenkoQELCharmPXSec', configuration='Default',
                reference_profile='Kovalenko C12 direct GRV98LO', parameters=p, assets=[grv_asset], constants=constants,
                selectors={'PDF-Set': 'genie::GRV98LO/Default', 'assume_free_nucleon': False, 'charm_pdg': 4122})
    reaction = Interaction(14, Current.CC, CARBON, 'QEL', 2112, 'charm:4122')
    model = compile_model(spec, interaction=reaction, observable='dSigma_dQ2', asset_root=tmp_path)
    assert set(model.free_parameters) == {'Scale-LambdaP', 'Res-DeltaM-Lambda', 'Mo'}
    points = [[20., .2], [20., .6]]
    assert np.all(model.evaluate(p, points).value_status == Status.OK)
    jac = model.jacobian(p, points)
    np.testing.assert_allclose(model.vjp(p, points, [1., -.5])[1], np.asarray([1., -.5]) @ jac, rtol=1e-10, atol=1e-22)
    with pytest.raises(ValueError, match='asset root'):
        compile_model(spec, interaction=reaction, observable='dSigma_dQ2')


def test_slow_rescale_common_density_uses_same_immutable_grv_bytes(grv_asset, tmp_path):
    p = {'Charm-Mass': 1.3, 'CKM-Vcd': .225, 'CKM-Vcs': .973}
    spec = dict(schema_version=1, algorithm='genie::SlowRsclCharmDISPXSecLO', configuration='CC-Default',
                reference_profile='SlowRescale C12 direct GRV98LO', parameters=p, assets=[grv_asset],
                constants={'mass': .938272081, 'nucleon_mass': .938272081, 'lepton_mass': .1056583745,
                           'gf': 1.16639e-5, 'w_mass': 80.385}, phase_space=inelastic_phase_space.Constants()._asdict(),
                selectors={'PDF-Set': 'genie::GRV98LO/Default', 'assume_free_nucleon': False, 'hit_quark': None})
    reaction = Interaction(14, Current.CC, CARBON, 'DIS', 2212, 'inclusive_charm')
    model = compile_model(spec, interaction=reaction, observable='d2Sigma_dx_dy', asset_root=tmp_path)
    points = [[20., .12, .6], [.2, .3, .5]]
    values, tangent = model.jvp(p, points, [.01, .02, .03])
    assert values[0] > 0 and values[1] == 0
    assert tangent[1] == 0
    np.testing.assert_allclose(tangent, model.jacobian(p, points) @ np.asarray([.01, .02, .03]), rtol=1e-12)


def test_hybrid_routes_exact_pointer_and_forced_q2():
    child = load_model_manifest(ROOT/'config/free-elastic-bba07.json')
    default = ['genie::RosenbluthPXSec', 'Default', 'default-owned']
    override = ['genie::RosenbluthPXSec', 'Default', 'override-owned']
    rows = [{'identity': identity, 'manifest': child, 'native_channel': None,
             'observables': {'dSigma_dQ2': 'dSigma_dQ2'}} for identity in (default, override)]
    native_state = 'explicit native Interaction.AsString route key'
    spec = dict(schema_version=1, algorithm='genie::HybridXSecAlgorithm', configuration='SuSAv2-QEL',
                reference_profile='Explicit route, distinct owned instances', parameters=child['parameters'], assets=[],
                ownership='owned', default_identity=default,
                routes={'XSecAlg@Interaction='+native_state: override}, children=rows)
    reaction = Interaction(11, Current.EM, Target(2212, 1, 1, 'nucleon'), 'QEL', 2212, native_state)
    with pytest.raises(ValueError, match='forces Q²'):
        compile_model(spec, interaction=reaction, observable='d2Sigma_dTl_dcostheta')
    model = compile_model(spec, interaction=reaction, observable='dSigma_dQ2', free_parameters=())
    assert model.measure.coordinates == ('Q2',)
    assert float(model.evaluate(child['parameters'], [[1., .2]]).total[0]) > 0.

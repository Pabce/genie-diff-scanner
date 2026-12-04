"""Required empirical CC/EM tensor children preserve status and species order."""
import json
from pathlib import Path

import jax
import numpy as np
import pytest

from genie_diff_scanner.core import Current, Interaction, Status, Target, compile_model


ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT/'audit/full-port-execution-2026-10-31/mec-general'


@pytest.mark.parametrize('index', (0, 1))
def test_empirical_cc_em_common_totals_replay_native_and_keep_children(index):
    f = json.loads((AUDIT/'empirical-tensor-standalone-v1/inputs.json').read_text())['cases'][index]
    target = Target(1000180400, 40, 18)
    current, probe = Current(f['current']), f['probe']
    tree = {role: {} for role in ('empirical', 'qe')}
    for (role, key), val in zip(f['keys'], f['vector'], strict=True):
        tree[role][key] = val
    options = f['options']
    qe_children = []
    for profile, info in zip(f['profiles'], f['assets'], strict=True):
        hit = profile['hit']
        asset = Path(info['path'])
        if not asset.is_file():
            pytest.skip('Pinned nominal QE reference tensor required')
        c = {key: options[key] for key in ('alpha', 'fermi_constant', 'incident_mass', 'final_mass')}
        c.update(hit_mass=options['proton_mass'] if hit == 2212 else options['neutron_mass'],
                 recoil_mass=(options['proton_mass'] if hit == 2212 else options['neutron_mass']) if current == Current.EM
                              else (options['neutron_mass'] if hit == 2212 else options['proton_mass']))
        kind = ('QE_EM_proton' if hit == 2212 else 'QE_EM_neutron') if current == Current.EM else 'QE_Full'
        qe_children.append(dict(schema_version=1, algorithm='genie::SuSAv2QELPXSec', configuration='SuSAv2',
            reference_profile='Resolved required QE child', parameters=tree['qe'],
            source_recipe='MECXSec-rectangle', constants=c, selectors={'Model-Config': 1, 'FermiMomentumTable': 'SuSA'},
            assets=[{'path': asset.name, 'sha256': info['sha256'], 'kind': kind,
                     'policy': 'g21_verified_zero_tail' if current == Current.EM else 'strict'}],
            profile={'hit_pdg': hit, 'reference_q_value': profile['reference_q_value'],
                     'target_pdg': target.pdg, 'probe_pdg': probe, 'kf_target_pdg': 1000200400,
                     'kf_reference_pdg': 1000060120, 'qvalue_shifter': True}))
    p = {**tree['empirical'], **tree['qe']}
    spec = dict(schema_version=1, algorithm='genie::EmpiricalMECPXSec2015', configuration='Default',
                reference_profile=f['name'], parameters=p, assets=[], qe_children=qe_children,
                selectors={'XSecModel-QEL-'+current.value: 'genie::HybridXSecAlgorithm/SuSAv2-QEL',
                           'HybridDefaultXSecAlg': 'genie::SuSAv2QELPXSec/SuSAv2', 'IntegrateForReweighting': False})
    reaction = Interaction(probe, current, target, 'MEC', 2000000201)
    key = f'EmpiricalMEC-Frac{current.value}QE'
    points = [[f['energy']]]
    with jax.enable_x64():
        model = compile_model(spec, interaction=reaction, observable='normal_susav2_tensor_total',
                              free_parameters=(key,), asset_root=asset.parent)
        assert model.component_labels == (('qe_proton', 'qe_neutron') if current == Current.EM else ('qe_neutron',))
        value, tangent = model.jvp(p, points, [1.])
        np.testing.assert_allclose(value, f['native'], rtol=2e-10)
        np.testing.assert_allclose(tangent, value/p[key], rtol=1e-12)
        invalid = dict(p, **{key: 0., 'NSV-Q3Max': -1.})
        assert np.all(model.evaluate(invalid, points).value_status == Status.INVALID_INPUT)
        with pytest.raises(ValueError, match='required native linear child'):
            model.jvp(invalid, points, [0.])

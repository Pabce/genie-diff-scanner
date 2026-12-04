"""Checked ordinary and averaged Nieves values and moving operators."""
from dataclasses import replace
import json
from pathlib import Path

import jax
import numpy as np
import pytest

from genie_diff_scanner.core import Current, Interaction, Status, Target, compile_model
from genie_diff_scanner.models import free_weak, nuclear_general, nuclear_qel_com


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'audit/full-port-execution-2026-10-31'
MOVING = ROOT/'audit/heading-closure-3-4-5-2026-11-12/heading04-standalone/native-nieves-moving'


def test_nieves_held_named_flags_require_exact_resolved_overrides():
    target = Target(1000180400, 40, 18)
    interaction = Interaction(14, Current.CC, target, 'QEL', 2112)
    observable = 'averaged_fixed_state_d2Sigma_dcostheta_star_dphi_star'
    selectors = {'FormFactorsAlg': 'genie::LwlynSmithFFCC/Dipole',
                 'ElasticFormFactorsModel': 'genie::BBA07ELFormFactorsModel/Default',
                 'AxialFormFactorModel': 'genie::DipoleAxialFormFactorModel/Default',
                 'PrintDebugData': True, 'do_rpa': False, 'do_coulomb': True, 'do_pauli': True,
                 'binding_mode': 'UseNuclearModel', 'empty_target_model_type': 'FermiTable',
                 'FermiMomentumTable': 'SuSA', 'QvalueShifterAlg': None,
                 'registry_overrides': {'PrintDebugData': True}}
    spec = dict(schema_version=1, algorithm='genie::NievesQELCCPXSec', configuration='Dipole',
                reference_profile='Explicit medium selection before state validation', parameters={}, assets=[],
                fermi_table={}, fixed_state={}, selectors=selectors, constants={})
    with pytest.raises(ValueError, match='exact explicit overrides'):
        compile_model(spec, interaction=interaction, observable=observable)
    selectors['registry_overrides']['RPA'] = False
    with pytest.raises(ValueError, match='Complete held four-vector'):
        compile_model(spec, interaction=interaction, observable=observable)


@pytest.mark.parametrize('averaged,index', ((True, 0), (True, 3), (False, 3)))
def test_nieves_averaged_common_source_value_and_available_amplitude_operators(averaged, index):
    family = 'nuclear-nieves-averaged-provider' if averaged else 'nuclear-nieves-provider'
    source = BASE/family/f'pilot-v1/profile-{index}/native.jsonl'
    meta, *native = map(json.loads, source.read_text().splitlines())
    row = next(row for row in native if row['a'] == 40 and row['probe'] == 14 and row['value'] > 0)
    target = Target(1000180400, 40, 18)
    interaction = Interaction(14, Current.CC, target, 'QEL', 2112)
    p = {key: entry['value'] for registry in ('elastic_registry', 'axial_registry', 'registry')
         for key, entry in meta[registry].items() if key in free_weak.cc_parameter_keys()}
    qkey = 'QvalueShiftDefault'
    table_name = meta['lindhard_table_name']
    table = meta['table_entries']
    _, winning = nuclear_general.table_fermi_momentum({int(k): tuple(v) for k, v in table.items()},
                                                    nuclear_general.Target(40, 18, True))
    p.update({qkey: row['selected_shift'],
              **{f'FermiMomentumTable::{table_name}::{species}@Pdg={winning}': value
                 for species, value in zip(('p', 'n'), table[str(winning)], strict=True)}})
    fields = ('momentum', 'removal_input', 'nucleus_mass', 'remnant_mass', 'isobar_mass',
              'kf_initial', 'kf_final', 'pauli_kf')
    overrides = {key: False for key, source in (('RPA','resolved_rpa'), ('Coulomb','resolved_coulomb'),
                 ('DoPauliBlocking','resolved_pauli')) if meta[source] is False}
    if averaged:
        overrides['PrintDebugData'] = True
    spec = dict(schema_version=1, algorithm='genie::NievesQELCCPXSec', configuration='Dipole',
                reference_profile='Bound native averaged debug tensor with actual Fermi-table provider',
                parameters=p, assets=[], fermi_table=table,
                fixed_state=dict(zip(nuclear_qel_com.State._fields, (row[field] for field in fields))),
                selectors={'FormFactorsAlg': 'genie::LwlynSmithFFCC/Dipole',
                           'ElasticFormFactorsModel': 'genie::BBA07ELFormFactorsModel/Default',
                           'AxialFormFactorModel': 'genie::DipoleAxialFormFactorModel/Default',
                           'PrintDebugData': averaged, 'do_rpa': meta['resolved_rpa'],
                           'do_coulomb': meta['resolved_coulomb'], 'do_pauli': meta['resolved_pauli'],
                           'binding_mode': row['binding_mode'], 'empty_target_model_type': 'FermiTable',
                           'FermiMomentumTable': table_name, 'QvalueShifterAlg': 'genie::QvalueShifter/Default',
                           'registry_overrides': overrides},
                constants={'initial_mass': meta['masses']['2112'], 'final_mass': meta['masses']['2212'],
                           'lepton_mass': meta['masses']['13'], 'gf': meta['gf'], 'pion_mass': meta['pion_mass'],
                           'q2_min': meta['q2_min'], 'hbarc': meta['pauli_hbarc'], 'radius': row['radius'],
                           'potential': row['native_vcr']})
    observable = 'averaged_fixed_state_d2Sigma_dcostheta_star_dphi_star' if averaged else 'fixed_state_d2Sigma_dcostheta_star_dphi_star'
    name = 'QEL-CC-XSecScale'
    points = [[row[k] for k in ('energy', 'cosine', 'phi')]]
    with jax.enable_x64():
        if overrides:
            wrong = {**spec, 'selectors': {**spec['selectors'], 'registry_overrides': {}}}
            with pytest.raises(ValueError, match='explicit overrides'):
                compile_model(wrong, interaction=interaction, observable=observable, free_parameters=(name,))
        model = compile_model(spec, interaction=interaction, observable=observable, free_parameters=(name,))
        value, tangent = model.jvp(p, points, [1.])
        np.testing.assert_allclose(value, row['value'], rtol=3e-11)
        np.testing.assert_allclose(tangent, value/p[name], rtol=2e-13)
        np.testing.assert_allclose(model.vjp(p, points, [1.])[1], tangent, rtol=2e-13)
        cells = tuple(f'FermiMomentumTable::{table_name}::{species}@Pdg={winning}' for species in ('p', 'n'))
        names = (qkey, *cells)
        moving = replace(model, free_parameters=names)
        checked = moving.evaluate(p, points)
        np.testing.assert_array_equal(checked.gradient_status, [[Status.OK]])
        jac = moving.jacobian(p, points)[0]
        np.testing.assert_allclose(moving.jvp(p, points, [.2,.3,.4])[1], [jac@np.array([.2,.3,.4])], rtol=2e-11)
        np.testing.assert_allclose(moving.vjp(p, points, [1.])[1], jac, rtol=2e-11, atol=1e-22)
        if index == 3:
            native_mode = 'averaged' if averaged else 'ordinary'
            summary = json.loads((MOVING/native_mode/'summary.json').read_text())
            assert summary['passed'] and summary['nominal'] == row['value']
            mapping = dict(zip((qkey,f'KF@{winning}:p',f'KF@{winning}:n'), range(3), strict=True))
            for entry in summary['rows']:
                column = mapping[entry['control']]
                np.testing.assert_allclose((jac[column]-entry['fd'])*max(abs(entry['center']), .1),
                                           0., atol=5e-7*abs(row['value']))
        if index == 3 and averaged:
            full = replace(model, free_parameters=model.parameter_names)
            columns = [full.parameter_names.index(key) for key in names]
            np.testing.assert_allclose(full.jacobian(p, points)[0, columns], jac, rtol=2e-12, atol=1e-23)
        empty = replace(model, free_parameters=())
        assert empty.jacobian(p, points).shape == (1, 0)
        bad = {**p, cells[0]: -.1}
        assert int(empty.evaluate(bad, points).value_status[0, 0]) == Status.INVALID_INPUT
        with pytest.raises(ValueError, match='required component'):
            empty.vjp(bad, points, [0.])
        if not averaged:
            # Locate a real support edge. One of the operator's local
            # perturbations crosses it even though the requested value is
            # in the native positive cell.
            lo, hi = -1., p[qkey]
            assert int(empty.evaluate({**p, qkey: lo}, points).value_status[0, 0]) == Status.PHYSICAL_ZERO
            for _ in range(36):
                middle = (lo+hi)/2
                supported = int(empty.evaluate({**p, qkey: middle}, points).value_status[0, 0]) == Status.OK
                lo, hi = (lo, middle) if supported else (middle, hi)
            edge = {**p, qkey: hi}
            selected = replace(model, free_parameters=(qkey,))
            result = selected.evaluate(edge, points)
            assert int(result.value_status[0, 0]) == Status.OK
            assert int(result.gradient_status[0, 0]) == Status.UNQUALIFIED
            with pytest.raises(ValueError, match='required component'):
                selected.jvp(edge, points, [1.])

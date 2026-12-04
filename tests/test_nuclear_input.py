"""Portable nuclear graph routing and live XML identity contracts."""
from copy import deepcopy
from pathlib import Path
import hashlib

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import pytest

from genie_diff_scanner.core.nuclear_input import resolve_nuclear
from genie_diff_scanner.models import nuclear_general as nuclear, nuclear_measure as measure


def asset(path):
    return {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def node(name, registry, bindings=None):
    return {'algorithm': {'name': 'genie::'+name, 'config': 'Default'},
            'registry': registry, 'children': [], 'bindings': bindings or {}}


def fixture(tmp_path):
    table = tmp_path/'fermi.xml'
    table.write_text('<fermi_momentum_const><kf_table name="Default">'
                     '<kf nucleus_pdgc="1000060120"><p>0.22</p><n>0.23</n></kf>'
                     '</kf_table><kf_table name="Pauli">'
                     '<kf nucleus_pdgc="1000060120"><p>0.24</p><n>0.25</n></kf>'
                     '</kf_table></fermi_momentum_const>')
    reg = {'FermiMomentumTable': 'Default', 'MomentumMax': 4.0005,
           'RFG-MomentumCutOff': .65037, 'RFG-UseParametrization': False,
           'RFG-NucRemovalE@Pdg=1000060120': .025}
    bindings = {'MomentumMax': 'nuclear.pmax', 'RFG-MomentumCutOff': 'nuclear.cutoff',
                'RFG-NucRemovalE@Pdg=1000060120': 'nuclear.removal'}
    return {'schema_version': 1, 'integral': node('FGMBodekRitchie', reg, bindings),
            'global': node('LocalFGM', {'FermiMomentumTable': 'Pauli'}),
            'fermi_table_default': 'Default', 'pauli_fermi_table': 'Pauli',
            'fermi_tables': {'Default': asset(table), 'Pauli': asset(table)},
            'spectral_assets': {}}


def test_target_and_empty_target_selection_and_named_tables_are_independent(tmp_path):
    spec = fixture(tmp_path)
    direct = deepcopy(spec['integral'])
    registry = {'NuclearModel': {'name': 'genie::LocalFGM', 'config': 'Default'},
                'NuclearModel@Pdg=1000060120': direct['algorithm'],
                'NuclearModel@Pdg=1000060130': {'name': 'genie::SpectralFunc', 'config': 'Default'}}
    children = [{'algorithm': direct['algorithm'], 'registry': direct['registry']},
                {'algorithm': registry['NuclearModel'], 'registry': {'FermiMomentumTable': 'Pauli'}}]
    mapped = node('NuclearModelMap', registry, direct['bindings'])
    mapped['children'] = children
    spec['integral'] = mapped
    spec['global'] = dict(deepcopy(mapped), bindings={})
    result = resolve_nuclear(spec, target=nuclear.Target(13, 6, True))
    assert result.child.selection.key == 'NuclearModel@Pdg=1000060120'
    assert result.child.model_type == 0 and result.global_model_type == 1
    assert result.integral_empty_model_type == 1
    assert result.pauli_table_name == 'Pauli' and result.table_name == 'Default'
    assert result.table[1000060120] == (.22, .23)
    assert result.pauli_table[1000060120] == (.24, .25)
    assert set(result.parameter_defaults) == {'nuclear.pmax', 'nuclear.cutoff', 'nuclear.removal'}


def test_live_xml_rebuilds_measure_and_preserves_original_baseline(tmp_path):
    resolved = resolve_nuclear(fixture(tmp_path), target=nuclear.Target(12, 6, True))
    parameters = dict(resolved.parameter_defaults)
    def moment(pmax):
        child = resolved.rebind(dict(parameters, **{'nuclear.pmax': pmax}))
        rule = measure.conditional_rule(child, 1., mass=.94, table=resolved.table, order=5)
        return rule.weights@rule.momentum**2
    value, derivative = jax.jit(jax.value_and_grad(moment))(4.0005)
    assert jnp.isfinite(value) and abs(derivative) > 1e-5
    step = 1e-5
    assert float(derivative) == pytest.approx(float((moment(4.0005+step)-moment(4.0005-step))/(2*step)), rel=3e-8)
    assert resolved.child.parameters.momentum.pmax == 4.0005


def test_xml_clamp_preserves_source_coordinate(tmp_path):
    spec = fixture(tmp_path)
    spec['integral']['registry']['RFG-NucRemovalE@Pdg=1000060120'] = -.01
    resolved = resolve_nuclear(spec, target=nuclear.Target(12, 6, True))
    assert resolved.parameter_defaults['nuclear.removal'] == -.01
    assert resolved.rebind(resolved.parameter_defaults).parameters.removal == 0.


def test_named_fermi_cells_remain_live_with_independent_species(tmp_path):
    spec = fixture(tmp_path)
    spec['table_bindings'] = [dict(coordinate='kf.n',table='Default',pdg=1000060120,species='n')]
    resolved = resolve_nuclear(spec,target=nuclear.Target(12,6,True))
    assert resolved.parameter_defaults['kf.n'] == .23
    def lookup(value):
        p = dict(resolved.parameter_defaults,**{'kf.n':value})
        tables = resolved.rebind_tables(p)
        return nuclear.table_fermi_momentum(tables['Default'],resolved.child.target)[0]
    assert jax.jit(jax.grad(lookup))(.23) == 1.
    changed = resolved.rebind_tables(dict(resolved.parameter_defaults,**{'kf.n':.27}))
    assert changed['Default'][1000060120] == (.22,.27)
    assert changed['Pauli'][1000060120] == (.24,.25)
    assert resolved.table[1000060120] == (.22,.23)


@pytest.mark.parametrize('mutation, message', [
    (lambda s: s['integral']['bindings'].pop('MomentumMax'), 'every selected'),
    (lambda s: s['integral']['registry'].update({'RFG-UseParametrization': 'false'}), 'booleans'),
    (lambda s: s['fermi_tables']['Default'].update(sha256='0'*64), 'identity mismatch'),
    (lambda s: s['global']['bindings'].update({'unused': 'x'}), 'empty-target'),
    (lambda s: s['integral']['bindings'].update({'MomentumMax': 'nuclear.cutoff'}), 'unequal'),
    (lambda s: s['integral']['registry'].update({'MomentumMax': '4.0005'}), 'numeric'),
])
def test_malformed_and_incomplete_inputs_fail(tmp_path, mutation, message):
    spec = fixture(tmp_path)
    mutation(spec)
    with pytest.raises((ValueError, TypeError), match=message):
        resolve_nuclear(spec, target=nuclear.Target(12, 6, True))


def test_relative_assets_require_root_and_verified_bytes_survive_source_removal(tmp_path):
    spec = fixture(tmp_path)
    for declaration in spec['fermi_tables'].values():
        declaration['path'] = 'fermi.xml'
    with pytest.raises(ValueError, match='asset root'):
        resolve_nuclear(spec, target=nuclear.Target(12, 6, True))
    resolved = resolve_nuclear(spec, target=nuclear.Target(12, 6, True), base_dir=tmp_path)
    (tmp_path/'fermi.xml').unlink()
    assert jax.jit(lambda x:resolved.rebind(dict(resolved.parameter_defaults, **{'nuclear.removal': x})).parameters.removal)(.032) == .032


def test_sf1d_prepared_assets_select_by_charge_and_stay_portable(tmp_path):
    spec = fixture(tmp_path)
    source = Path(__file__).resolve().parents[1]/'audit/heading-closure-6-7-8-2026-11-15/heading06-general-nuclear/general-spectral-snapshots/v2'
    spec['integral'] = node('SpectralFunc1d', {'RFG-MomentumCutOff': .6537,
        'UseRFGMomentumCutoff': True, 'UseRFGRemovalE': False}, {'RFG-MomentumCutOff': 'sf.cutoff'})
    spec['spectral_assets'] = {'SpectralFunc1d:Z=6': {
        'momentum': asset(source/'benhar-sf1dk-12c.data'), 'removal': asset(source/'benhar-sf1dw-12c.data')}}
    resolved = resolve_nuclear(spec, target=nuclear.Target(13, 6, True))
    states = measure.conditional_rule(resolved.rebind(resolved.parameter_defaults), 1.,
        mass=.94, assets=resolved.assets, table=resolved.table, order=4)
    assert states.valid and states.weights.sum() == pytest.approx(1., abs=3e-15)
    assert jnp.ptp(states.removal) > .1

import pytest

from genie_diff_scanner.parameters.source_contracts import (
    expand_key_rule, expand_resolved_key_rule, read_sites, resolve_parameter, validate_reviews,
)


def scalar(value, **kwargs):
    return dict(type='double', value=value, **kwargs)


def child(name):
    return dict(type='alg', value=dict(name=name, config='Default'))


def node(*layers):
    return {'layers': [dict(name=f'layer-{i}', entries=v) for i, v in enumerate(layers)]}


def test_dimension_lookup_skips_nonlocal_defaults_and_rejects_bool_counts():
    rule={'kind':'vector','name':'coefficient'}
    stored={'Ncoefficients':dict(type='int',value=8,local=False),'Child':child('nested')}
    configs={'owner/Default':node(stored),
             'nested/Default':node({'Ncoefficients':dict(type='int',value=2)})}
    assert expand_resolved_key_rule(rule,stored,'owner/Default',configs)==[
        'Ncoefficients','coefficient-0','coefficient-1']
    configs['nested/Default']=node({})
    assert expand_resolved_key_rule(rule,stored,'owner/Default',configs)==['Ncoefficients']
    for value in (True,2.0,-1):
        with pytest.raises(ValueError,match='vector length'):
            expand_key_rule(rule,{'Ncoefficients':dict(type='int',value=value)})


def test_source_discovers_registry_defaults_without_comment_or_string_calls():
    source = '''// GetParam("comment", x);
void Model::LoadConfig() {
  const char* text = "GetDoubleDef(fake, 1)";
  r.GetDoubleDef("Mass@" + resonance, fallback(1, 2));
  GetParamDef<double>("optional", x, std::max(1., f(2., 3.)));
  LoadAllIsotopesForKey("BindingEnergy", "model", GetOwnedConfig(), &map);
  GetParamVect("weights", weights);
}'''
    rows = read_sites(source, 'source.cxx')
    assert [r['call'] for r in rows] == [
        'GetDoubleDef', 'GetParamDef', 'LoadAllIsotopesForKey', 'GetParamVect']
    assert rows[0]['literal_key'] is None
    assert rows[0]['default_expression'] == 'fallback(1, 2)'
    assert rows[1]['template_type'] == 'double'
    assert rows[1]['default_expression'] == 'std::max(1., f(2., 3.))'
    assert all(r['owner'] == 'Model' and r['method'] == 'LoadConfig' for r in rows)


def test_raw_strings_do_not_invent_reads():
    rows = read_sites('auto s = R"tag(GetParam("false", x);)tag";\nGetParam("true", x);', 'x.cxx')
    assert [r['literal_key'] for r in rows] == ['true']


def test_local_layers_precede_children_and_global_default_items_are_skipped():
    configs = {'A/Default': node({'sub': child('B'), 'x': scalar(99, local=False)},
                                 {'x': scalar(2)}),
               'B/Default': node({'x': scalar(1)})}
    r = resolve_parameter('A/Default', 'x', configs)
    assert r['consumer'] == 'A/Default' and r['value']['value'] == 2
    assert r['layer'] == 'layer-1'


def test_missing_optional_searches_children_before_applying_default():
    configs = {'A/Default': node({'z': child('B'), 'a': child('C')}),
               'B/Default': node({'x': scalar(1)}), 'C/Default': node({'x': scalar(2)})}
    r = resolve_parameter('A/Default', 'x', configs, optional=True, optional_default='9.')
    assert r['consumer'] == 'C/Default' and r['value']['value'] == 2
    absent = resolve_parameter('A/Default', 'absent', configs, optional=True, optional_default='9.')
    assert absent['status'] == 'optional_default' and absent['default_expression'] == '9.'


def test_shadowed_lower_layer_subalgorithm_is_still_searched():
    configs = {'A/Default': node({'child': child('B')}, {'child': child('C')}),
               'B/Default': node({}), 'C/Default': node({'x': scalar(7)})}
    assert resolve_parameter('A/Default', 'x', configs)['consumer'] == 'C/Default'


def test_owned_substructure_order_and_missing_or_recursive_child_fail_closed():
    configs = {'A/Default': node({'child': child('B')}),
               'B/Default': node({'x': scalar(1)}), 'C/Default': node({'x': scalar(2)})}
    owned = {'A/Default': [('z', 'B/Default'), ('a', 'C/Default')]}
    assert resolve_parameter('A/Default', 'x', configs, owned_subalgorithms=owned)['consumer'] == 'C/Default'
    del configs['B/Default']
    assert resolve_parameter('A/Default', 'x', configs, optional=True)['status'] == 'unavailable_dependency'
    configs['B/Default'] = node({'back': child('A')})
    assert resolve_parameter('A/Default', 'x', configs, optional=True)['status'] == 'recursive_configuration'


def test_vector_and_matrix_dimensions_are_discrete_and_missing_elements_visible():
    reg = {'Nxs': dict(type='int', value=2), 'x-0': scalar(1),
           'NrowMs': dict(type='int', value=2), 'NcolMs': dict(type='int', value=1)}
    assert expand_key_rule({'kind':'vector', 'name':'x'}, reg) == ['Nxs', 'x-0', 'x-1']
    assert expand_key_rule({'kind':'matrix', 'name':'M'}, reg) == ['NrowMs','NcolMs','M-0-0','M-1-0']
    assert expand_key_rule({'kind':'symmetric_matrix', 'name':'M'}, reg) == ['NrowMs','NcolMs']
    reg['Nxs']['value'] = -1
    with pytest.raises(ValueError, match='vector length'):
        expand_key_rule({'kind':'vector', 'name':'x'}, reg)


def test_review_gate_rejects_added_reads_and_stale_source_before_promotion():
    with pytest.raises(ValueError, match='Source identity'):
        validate_reviews([], {'x':'new'}, {'source_sha256':{'x':'old'}, 'reads':{}})
    with pytest.raises(ValueError, match='Read coverage'):
        validate_reviews([{'id':'new'}], {}, {'source_sha256':{}, 'reads':{}})
    with pytest.raises(ValueError, match='Incomplete review'):
        validate_reviews([{'id':'x'}], {}, {'source_sha256':{}, 'reads':{'x':{}}})


def test_failed_configuration_is_not_a_missing_optional_default():
    configs={'A/Default':node({'child':child('B')}),'B/Default':dict(node({}),resolution_failure='Missing CommonParamList/example')}
    result=resolve_parameter('A/Default','x',configs,optional=True,optional_default='1.')
    assert result['status']=='native_configuration_resolution_failed'
    assert result['path']==['A/Default','B/Default']


def test_isotope_and_mass_range_helpers_ignore_keys_outside_native_loops():
    rule=dict(kind='regex',pattern=r'E@Pdg=\d+',index_contract='isotope_scan')
    reg={key:scalar(1) for key in ['E@Pdg=1000060120','E@Pdg=1000060180','E@Pdg=1000060121','E@Pdg=1000000010']}
    assert expand_key_rule(rule,reg)==['E@Pdg=1000060120']
    rule=dict(kind='regex',pattern=r'E@LowA=\d+;HighA=\d+',index_contract='A_range_scan')
    reg={key:scalar(1) for key in ['E@LowA=1;HighA=419','E@LowA=0;HighA=12','E@LowA=2;HighA=1','E@LowA=2;HighA=420']}
    assert expand_key_rule(rule,reg)==['E@LowA=1;HighA=419']

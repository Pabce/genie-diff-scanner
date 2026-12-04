import pytest
from genie_diff_scanner.parameters.catalogue import declarations,matches,build,source_reads


def test_xml_lines_vectors_matrices_and_nonregistry_tables(tmp_path):
    path=tmp_path/'params.xml'
    path.write_text('''<root>
<param_set name="Default">
<param name=" Vector " type="vec-double">1;2</param>
<param name="Matrix" type="mat-double">1,2;3,4</param>
</param_set>
<kf_table name="SuSA"><kf nucleus_pdgc="1000060120"><p>0.228</p></kf></kf_table>
<custom source="a" text="b" kind="c">42</custom>
</root>''')
    rows=declarations(path)
    assert rows[0]['line']==3 and rows[0]['name']=='Vector'
    assert matches(rows[0],'Vector-1') and matches(rows[0],'NVectors')
    assert not matches(rows[0],'Vector-1-other')
    assert matches(rows[1],'Matrix-1-0') and matches(rows[1],'NrowMatrixs')
    assert rows[2]['kind']=='xml_leaf' and '1000060120' in rows[2]['location']
    assert rows[3]['kind']=='xml_leaf' and rows[3]['attributes']['source']=='a'


def test_native_precedence_namespaces_and_duplicate_declarations(tmp_path):
    (tmp_path/'master.xml').write_text('<genie_config><config alg="genie::A">A.xml</config><config alg="genie::B">A.xml</config></genie_config>')
    (tmp_path/'A.xml').write_text('''<alg_conf><param_set name="Default"><param name="x" type="double">1</param></param_set>
<param_set name="Special"><param name="x" type="double">2</param><param name="x" type="double">3</param></param_set></alg_conf>''')
    one={'type':'double','value':1};two={'type':'double','value':2}
    raw=dict(tune='test',generator_list='EM',scope='configuration_only',xml_search_path=str(tmp_path),
             pool={'genie::A/Default':{'x':one},'genie::A/Special':{'x':two},'genie::B/Default':{'x':one}},
             resolved={'genie::A/Special':dict(layers=['genie::A/Special','genie::A/Default'],registry={'x':two}),
                       'genie::B/Default':dict(layers=['genie::B/Default'],registry={'x':one}),
                       '@generator_list':dict(layers=[],registry={})},
             resolved_xml={'master_config.xml':str(tmp_path/'master.xml'),'A.xml':str(tmp_path/'A.xml')})
    result=build(raw)
    rows={r['id']:r for r in result['parameters']}
    assert rows['genie::A/Special::x']['origin_status']=='ambiguous'
    assert rows['genie::A/Special::x']['shadowed_registries']==['genie::A/Default']
    assert rows['genie::B/Default::x']['value']==1
    raw['resolved']['genie::A/Special']['registry']['x']=one
    with pytest.raises(ValueError,match='precedence mismatch'):build(raw)


def test_declared_reachability_is_not_runtime_activity(tmp_path):
    raw=dict(tune='test',generator_list='Default',scope='config',xml_search_path='',resolved_xml={},
             pool={'root/Default':{'model':dict(type='alg',value=dict(name='genie::Missing',config='Default'))}},
             resolved={'@generator_list':dict(layers=['root/Default'],registry={'model':dict(type='alg',value=dict(name='genie::Missing',config='Default'))})})
    result=build(raw)
    assert result['unresolved_configured_references']==['genie::Missing/Default']
    assert result['parameters'][0]['activity']=='unreviewed_not_an_execution_trace'


def test_optional_and_computed_xml_reads_are_visible():
    sites=source_reads('''// GetParam("ignored", x);
GetParamDef("Optional", x, 1.2);
GetParamVect("Vector", v);
r.GetDouble(dynamic_key);
GetParamMat("Matrix", m);''','example.cxx')
    assert [s['literal_key'] for s in sites]==['Optional','Vector',None,'Matrix']
    assert sites[0]['line']==2 and '1.2' in sites[0]['expression_preview']

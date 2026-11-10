"""Regression guards for the reviewed native catalogue builder semantics."""
import importlib
from pathlib import Path

import pytest


@pytest.fixture
def builders(monkeypatch):
    path=Path(__file__).resolve().parents[1]/'audit/heading-closure-2-14-18-2026-11-10/heading02-xml-catalogue'
    monkeypatch.syspath_prepend(str(path))
    return importlib.import_module('bind_catalogue'),importlib.import_module('catalogue_semantics')


def test_key_name_helper_reads_required_dimension_but_not_element(builders):
    builder,_=builders
    read=dict(source='example.cxx',call='GetParamVectKeys',literal_key='V',optional=False,
              arguments=['"V"','out'],default_expression=None)
    configs={'owner':{'layers':[dict(name='local',entries={})]}}
    missing=builder.binding_for(read,'NVs','owner','owner',{},configs)
    assert missing['status']=='missing_required'
    generated=builder.binding_for(read,'V-0','owner','owner',{},configs)
    assert generated['status']=='generated_key_name_only' and 'value' not in generated
    read['arguments'].append('false')
    absent=builder.binding_for(read,'NVs','owner','owner',{},configs)
    assert absent['status']=='native_optional_read_absent'


def test_supplied_model_retains_own_fit_identity_and_xml_supplier(builders):
    _,semantics=builders
    value=dict(type='double',value=1.2)
    declaration=dict(source='/source/config.xml',line=12,location='param',param_set='Default')
    index={('parent/Default','Ma'):dict(origin_status='unique_declaration',xml_sources=[declaration])}
    row=dict(tune='test',consumer='integrator/Default',caller='parent/Default',read='read',key='Ma',
             identity=['test','parent/Default','Ma'],binding=dict(status='resolved_summary_registry',
             consumer='parent/Default',layer='parent/Default',value=value))
    semantics.attach_provenance([row],index,{}, {})
    assert row['consumer_fit_identity']==['test','parent/Default','Ma']
    assert row['xml_supplier_identities']==[['/source/config.xml',12,'param','Ma']]


def test_summary_getter_keeps_first_native_winning_layer(builders):
    builder,_=builders
    value=dict(type='double',value=2.)
    configs={'owner':{'layers':[dict(name='override',entries={'x':value}),
                                dict(name='Default',entries={'x':dict(type='double',value=1.)})]}}
    read=dict(source='example.cxx',call='GetDouble',optional=False,arguments=['"x"'],default_expression=None)
    result=builder.binding_for(read,'x','owner','owner',{'x':value},configs)
    assert result['layer']=='override' and result['value']==value

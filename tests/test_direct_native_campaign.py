"""Reference-cache regressions for master XML and namespace changes."""
import importlib.util
import json
from pathlib import Path
import pytest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('direct_native_campaign',ROOT/'scripts/direct_native_campaign.py')
campaign=importlib.util.module_from_spec(spec);spec.loader.exec_module(campaign)


def prepare(tmp_path,monkeypatch,tune='G21_11a_00_000'):
    genie=tmp_path/'genie';base=genie/'config';base.mkdir(parents=True)
    (base/'G21_11a').mkdir()
    for name in ('master_config.xml','ModelConfiguration.xml','CommonParam.xml'):(base/name).write_text('<config/>')
    binary=tmp_path/'binary';binary.write_text('not executed')
    monkeypatch.setenv('GENIE',str(genie))
    for key in ('GXMLPATH','GXMLPATHS','GALGCONF','GENIE_REWEIGHT','GUSERPHYSOPT','GENIE_PDG_TABLE'):
        monkeypatch.delenv(key,raising=False)
    monkeypatch.setattr(campaign.subprocess,'check_output',lambda *a,**k:'b230cbdd6b35bedcd0725cd0962a9ff57d58d695\n')
    return campaign.DirectCampaign(tmp_path/'out',binary,[binary],genie=genie,tune=tune),genie


@pytest.mark.parametrize('name',['master_config.xml','ModelConfiguration.xml'])
def test_changed_master_or_global_xml_prevents_even_cached_call(tmp_path,monkeypatch,name):
    runner,genie=prepare(tmp_path,monkeypatch)
    (genie/'config'/name).write_text('<changed/>')
    with pytest.raises(ValueError,match='namespace changed'):runner('model',[])


def test_added_higher_precedence_file_changes_namespace(tmp_path,monkeypatch):
    runner,genie=prepare(tmp_path,monkeypatch,tune='G21_11a_01_000')
    nested=genie/'config/G21_11a/G21_11a_01_000';nested.mkdir()
    (nested/'CommonParam.xml').write_text('<override/>')
    with pytest.raises(ValueError,match='namespace changed'):runner('model',[])


def test_default_00_does_not_consume_nested_directory(tmp_path,monkeypatch):
    runner,genie=prepare(tmp_path,monkeypatch)
    nested=genie/'config/G21_11a/G21_11a_00_000';nested.mkdir()
    (nested/'CommonParam.xml').write_text('<inactive/>')
    assert campaign.configuration_snapshot(genie,runner.tune)==runner.identity['configuration_namespace']


def test_empty_reweight_environment_still_selects_native_overlay(tmp_path,monkeypatch):
    _,genie=prepare(tmp_path,monkeypatch)
    monkeypatch.setenv('GENIE_REWEIGHT','')
    with pytest.raises(ValueError,match='GENIE_REWEIGHT'):
        campaign.validate_native_environment(genie)


def test_resolved_cmc_xml_is_locked_by_namespace_without_redundant_source_entry(tmp_path,monkeypatch):
    _,genie=prepare(tmp_path,monkeypatch)
    selected=genie/'config/G21_11a/ModelConfiguration.xml'
    selected.write_text('<cmc/>')
    runner=campaign.DirectCampaign(tmp_path/'fresh',tmp_path/'binary',[],genie=genie)
    payload=[{'resolved_xml':{'ModelConfiguration.xml':str(selected)},'loaded_images':[]},{'value':3.}]
    class Child:
        def __init__(self,command,**kwargs):
            Path(command[3]).write_text(''.join(json.dumps(row)+'\n' for row in payload))
        def wait(self,**kwargs):return 0
    monkeypatch.setattr(campaign.subprocess,'Popen',Child)
    assert runner('model',[[1.]])==payload
    assert runner('model',[[1.]])==payload
    assert runner.calls==1 and runner.cached==1
    selected.write_text('<changed/>')
    with pytest.raises(ValueError,match='namespace changed'):runner('model',[[1.]])

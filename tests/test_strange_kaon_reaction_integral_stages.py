"""Actual per-stage identity guard failures, independent of costly operators."""
import importlib.util
from pathlib import Path
import json
import hashlib
import pytest

PATH=Path(__file__).resolve().parents[1]/'scripts/strange_kaon_reaction_integrals_isolated_worker.py'
spec=importlib.util.spec_from_file_location('reaction_stages',PATH);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

@pytest.mark.parametrize('changed',['source','input','artifact'])
def test_bound_stage_rejects_changed_identity_or_payload(tmp_path,changed):
    identity=dict(source='source-a',input='input-a');artifact=tmp_path/'stage.npz';artifact.write_bytes(b'canonical-array-payload')
    stages=module.BoundStages(tmp_path,identity);assert stages.load('value') is None
    stages.record('value',artifact);assert stages.load('value')==artifact
    changed_identity=dict(identity)
    if changed=='artifact':artifact.write_bytes(b'changed-array-payload')
    else:changed_identity[changed]='changed'
    with pytest.raises(ValueError):module.BoundStages(tmp_path,changed_identity).load('value')

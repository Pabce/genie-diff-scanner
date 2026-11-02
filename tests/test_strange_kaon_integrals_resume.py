import importlib.util
from pathlib import Path
import pytest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('kaon_bound_worker',ROOT/'scripts/strange_kaon_integrals_isolated_worker_v2.py')
worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)


def test_saved_stage_is_actually_read_and_reused_without_rewriting(tmp_path):
    artifact=tmp_path/'artifact.npz';artifact.write_bytes(b'completed scientific stage')
    cache=worker.BoundStages(tmp_path,dict(source='source-v1',input='input-v1'))
    assert cache.load('jacobian') is None
    cache.record('jacobian',artifact)
    saved=cache.receipt('jacobian').read_bytes()
    assert cache.load('jacobian')==artifact
    cache.record('jacobian',artifact)
    assert cache.receipt('jacobian').read_bytes()==saved


def test_stage_rejects_changed_source_input_and_artifact(tmp_path):
    artifact=tmp_path/'artifact.npz';artifact.write_bytes(b'completed scientific stage')
    identity=dict(source='source-v1',input='input-v1');cache=worker.BoundStages(tmp_path,identity);cache.record('jacobian',artifact)
    for changed in (dict(identity,source='source-v2'),dict(identity,input='input-v2')):
        with pytest.raises(ValueError,match='source/input identity changed'):
            worker.BoundStages(tmp_path,changed).load('jacobian')
    artifact.write_bytes(b'corrupted scientific stage')
    with pytest.raises(ValueError,match='artifact content changed'):cache.load('jacobian')

"""Point checkpoints, ordered threaded assembly and explicit loss scope."""
import importlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from threading import Lock
import numpy as np
import pytest


def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1]/'scripts'))
    return importlib.import_module('run_all_xml_fit')


@pytest.mark.parametrize('batch_size',[1,3])
def test_point_cache_requires_gradient_and_valid_parameter_identity(tmp_path,monkeypatch,batch_size):
    module=runner(monkeypatch);e=object.__new__(module.Evaluator)
    calls=[];lock=Lock()
    class Fold:
        def evaluate(self,z,point,gradient,shared=None):
            with lock:calls.append((int(point[0]),gradient))
            return np.array([point[0]+z[0],2*point[0]]),np.array([[1.],[0.]]),[]
        def evaluate_many(self,z,points,gradient,shared=None):
            rows=[self.evaluate(z,p,gradient,shared) for p in points]
            return np.array([r[0] for r in rows]),np.array([r[1] for r in rows]),[r[2] for r in rows]
    e.batch_size=batch_size
    e.data=np.zeros(4);e.points=np.c_[np.arange(4),np.zeros((4,2))];e.out=tmp_path
    e.bound=SimpleNamespace(physical=lambda z:z);e.tensors=lambda z:np.zeros((4,2));e.tensor_jac=lambda z:np.zeros((4,2,1))
    e.folds={'coarse':[Fold()]};e.pool=ThreadPoolExecutor(max_workers=3)
    e.prepared_res={};e.adaptive_dis={};e.fit_level='coarse'
    e.shared_factory=SimpleNamespace(prepare=lambda z,gradient:None)
    try:
        z=np.array([.5]);v,_=e.evaluate(z,'coarse',False)
        v2,g=e.evaluate(z,'coarse',True);v3,g3=e.evaluate(z,'coarse',True)
        np.testing.assert_array_equal(v,v2);np.testing.assert_array_equal(v2,v3);np.testing.assert_array_equal(g,g3)
        np.testing.assert_allclose(v[:,2],(np.arange(4)+.5)/(2*np.pi))
        assert len(calls)==8 and sum(gradient for _,gradient in calls)==4
        first=next(tmp_path.rglob('point-000.npz'))
        with np.load(first) as old:record={k:old[k] for k in old.files}
        record['z']=np.array([99.]);np.savez(first,**record)
        with pytest.raises(ValueError,match='cache collision'):e.evaluate(z,'coarse',True)
    finally:
        if e.pool:e.pool.shutdown(wait=True,cancel_futures=True)


def test_runner_rejects_unhandled_priors(tmp_path,monkeypatch):
    module=runner(monkeypatch)
    from genie_diff_scanner.inference.fit_spec import FitSpec
    bound=FitSpec.from_dict({'free':[dict(name='Wcut',prior_mean=1.7,prior_sigma=.1)]}).bind()
    with pytest.raises(ValueError,match='priors'):module.Evaluator(None,None,bound,tmp_path,{})


def test_prepared_cache_requires_qualification_receipt(tmp_path,monkeypatch):
    module=runner(monkeypatch);e=object.__new__(module.Evaluator);calls=[];shared_calls=[]
    class Qualified:
        component='res'
        last_receipt=None
        def evaluate(self,z,point,gradient,shared=None):
            calls.append(gradient)
            self.last_receipt=dict(backend='cumulative',primitive_comparison=dict(passed=True))
            return np.array([1.,0.]),np.zeros((2,1)),[]
    e.batch_size=4
    e.data=np.zeros(1);e.points=np.zeros((1,3));e.out=tmp_path;e.pool=None
    e.bound=SimpleNamespace(physical=lambda z:z);e.tensors=lambda z:np.zeros((1,2));e.tensor_jac=lambda z:np.zeros((1,2,1))
    component=Qualified();e.folds={'coarse':[component]};e.prepared_res={0:component};e.adaptive_dis={};e.fit_level='coarse'
    e.shared_factory=SimpleNamespace(prepare=lambda z,gradient:shared_calls.append(gradient))
    e.evaluate(np.array([0.]),'coarse',False)
    receipt=next(tmp_path.rglob('point-000.json'));receipt.unlink()
    # A crash leaving only the NPZ must recompute and requalify the value.
    e.evaluate(np.array([0.]),'coarse',False)
    assert len(calls)==2 and shared_calls==[True,True] and receipt.exists()
    receipt.write_text('{"res":{"backend":"cumulative","primitive_comparison":{"passed":false}}}')
    with pytest.raises(ValueError,match='Unqualified'):e.evaluate(np.array([0.]),'coarse',False)

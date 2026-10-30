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


def test_point_cache_requires_gradient_and_valid_parameter_identity(tmp_path,monkeypatch):
    module=runner(monkeypatch);e=object.__new__(module.Evaluator)
    calls=[];lock=Lock()
    class Fold:
        def evaluate(self,z,point,gradient,shared=None):
            with lock:calls.append((int(point[0]),gradient))
            return np.array([point[0]+z[0],2*point[0]]),np.array([[1.],[0.]]),[]
    e.data=np.zeros(4);e.points=np.c_[np.arange(4),np.zeros((4,2))];e.out=tmp_path
    e.bound=SimpleNamespace(physical=lambda z:z);e.tensors=lambda z:np.zeros((4,2));e.tensor_jac=lambda z:np.zeros((4,2,1))
    e.folds={'coarse':[Fold()]};e.pool=ThreadPoolExecutor(max_workers=3)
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
    from diff_xsec.inference.fit_spec import FitSpec
    bound=FitSpec.from_dict({'free':[dict(name='Wcut',prior_mean=1.7,prior_sigma=.1)]}).bind()
    with pytest.raises(ValueError,match='priors'):module.Evaluator(None,None,bound,tmp_path,{})

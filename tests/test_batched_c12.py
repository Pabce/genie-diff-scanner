"""Batches preserve point independence, live topology and derivative chaining."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import numpy as np
import pytest
from genie_diff_scanner.observables import c12,inelastic_c12 as f
from genie_diff_scanner.observables.sparse_c12 import SparseFold
from genie_diff_scanner.observables.batched_c12 import BatchedFold
from genie_diff_scanner.inference.fit_spec import FitSpec
from test_res_dis import grid


def build(component):
    spec=FitSpec.from_dict(json.loads((Path(__file__).parents[1]/'config/xml-fit-all-supported.json').read_text()))
    bound=spec.bind(c12.replace(c12.Parameters(),'PDF-Q2min',.80001))
    fold=SparseFold(c12.Model(None,None,grid()),bound,f.rules(2,2,2,32),component=component,join_stride=16,chunk=1024)
    return fold,BatchedFold(fold,2)


@pytest.mark.parametrize('component',['res','dis'])
def test_batch_values_all36_and_changed_boundary_match_scalar(component):
    fold,batch=build(component)
    points=np.array([[1.5,.85,.7933533402912352],[1.5,.8,.7933533402912352],[2.222,2.1,.999]])
    for cut in (1.7,1.4):
        z=np.zeros(36);z[0]=(cut-1.7)/.17;z[-1]=-.2
        shared=fold.shared_factory.prepare(z,True)
        values,jac,counts=batch.evaluate_many(z,points,True,shared=shared)
        reference=[fold.evaluate(z,pt,True,shared=shared) for pt in points]
        np.testing.assert_allclose(values,[r[0] for r in reference],rtol=2e-11,atol=1e-9)
        np.testing.assert_allclose(jac,[r[1] for r in reference],rtol=2e-9,atol=2e-8)
        assert counts==[r[2] for r in reference]
        np.testing.assert_array_equal(values[2],0.)


def test_batch_rejects_invalid_inputs_and_stale_snapshot():
    fold,batch=build('res');z=np.zeros(36);shared=fold.shared_factory.prepare(z,False)
    with pytest.raises(ValueError,match='current parameters'):batch.evaluate_many(z,[[1.5,.8,.8]],True,shared=shared)
    with pytest.raises(ValueError,match='current parameters'):batch.evaluate_many(z+.001,[[1.5,.8,.8]],False,shared=shared)
    with pytest.raises(ValueError,match='Invalid'):batch.evaluate_many(z,[[.5,1.5,.8]])
    with pytest.raises(ValueError,match='finite'):batch.evaluate_many(z,[[1.,.5,np.nan]])

"""Integration-level checks for adaptive rule selection and live snapshots."""
from types import SimpleNamespace
import jax
jax.config.update('jax_enable_x64',True)
import numpy as np
import pytest
from genie_diff_scanner.observables.adaptive_c12 import AdaptiveFold,AdaptiveComponent
from genie_diff_scanner.observables.inelastic_c12 import rules
from genie_diff_scanner.numerics.refinement import Budget,RefinementFailure


def make_folds(factory,calls):
    class Fold:
        component='res'
        shared_factory=factory
        rule=rules(2,2,2,16)
        def __init__(self,level):self.level=level
        def evaluate(self,z,point,gradient,shared=None):
            calls.append((self.level,float(z[0])))
            np.testing.assert_array_equal(z,shared.z)
            # Value agreement alone is misleading at the first pair. The
            # final rule is needed when this active parameter changes enough.
            offset=[.1,.01,0.][self.level]
            jac=np.zeros((2,36));jac[0,17]=1+offset*z[0]
            return np.array([2*z[0],0.]),jac,[10*(self.level+1)]
    return [Fold(i) for i in range(3)]


def test_adaptive_component_rechecks_changed_vector_and_all_columns():
    prepared=[];calls=[]
    def prepare(z,gradient):prepared.append(z.copy());return SimpleNamespace(z=z.copy())
    factory=SimpleNamespace(prepare=prepare)
    adaptive=AdaptiveFold(make_folds(factory,calls),Budget(.02,.02))
    first=adaptive.evaluate(np.r_[.1,np.zeros(35)],[1.5,.8,.8],1.)
    assert first.level==1 and first.selected_nodes==20 and first.evaluated_nodes==30
    second=adaptive.evaluate(np.r_[1.,np.zeros(35)],[1.5,.8,.8],1.)
    assert second.level==2 and second.selected_nodes==30 and second.evaluated_nodes==60
    assert len(prepared)==2 and calls==[(0,.1),(1,.1),(0,1.),(1,1.),(2,1.)]
    assert not second.comparisons[0]['passed'] and second.comparisons[1]['passed']


def test_adaptive_rejects_inconsistent_shared_normalization_and_exhaustion():
    factory=SimpleNamespace(prepare=lambda z,gradient:SimpleNamespace(z=z.copy()));calls=[]
    folds=make_folds(factory,calls)
    with pytest.raises(RefinementFailure):
        AdaptiveFold(folds,Budget(.001,.001)).evaluate(np.ones(36),[1.5,.8,.8],1.)
    folds[1].rule=rules(2,2,2,32)
    with pytest.raises(ValueError,match='normalization'):AdaptiveFold(folds)


def test_adaptive_invalid_error_fails_before_expensive_physics():
    calls=[];factory=SimpleNamespace(prepare=lambda *_:pytest.fail('Unexpected evaluation'))
    adaptive=AdaptiveFold(make_folds(factory,calls))
    with pytest.raises(ValueError,match='same-unit'):adaptive.evaluate(np.zeros(36),[1.5,.8,.8],0.)
    assert calls==[]


def test_value_only_adapter_checks_derivatives_and_upgrades_current_snapshot():
    calls=[];prepared=[]
    def prepare(z,gradient):
        prepared.append(gradient)
        return SimpleNamespace(z=z.copy(),jacobian=np.zeros(36))
    factory=SimpleNamespace(prepare=prepare)
    adapter=AdaptiveComponent(AdaptiveFold(make_folds(factory,calls),Budget(.02,.02)),1.)
    z=np.ones(36);shared=SimpleNamespace(z=z.copy(),jacobian=None)
    value,jac,nodes=adapter.evaluate(z,[1.5,.8,.8],False,shared)
    assert prepared==[True] and adapter.last_receipt['level']==2 and nodes==[60]
    np.testing.assert_array_equal(value,[2.,0.]);np.testing.assert_array_equal(jac,0.)
    with pytest.raises(ValueError,match='current parameters'):
        adapter.evaluate(z+.1,[1.5,.8,.8],False,shared)
    assert prepared==[True] and adapter.last_receipt is None

"""Prepared RES acceptance requires both live values and all derivatives."""
from types import SimpleNamespace
import numpy as np
import pytest
from genie_diff_scanner.numerics.refinement import Budget,RefinementFailure
from genie_diff_scanner.observables.qualified_res import QualifiedRES


class FixedFold:
    def __init__(self,value,jacobian):
        self.value=np.asarray(value,dtype=float)
        self.jacobian=np.asarray(jacobian,dtype=float)
        self.calls=[]

    def evaluate(self,z,point,gradient,shared=None):
        self.calls.append((np.asarray(z).copy(),np.asarray(point).copy(),gradient,shared))
        return self.value.copy(),self.jacobian.copy(),[]


class FixedFallback:
    def __init__(self):
        self.calls=[]
        self.result=SimpleNamespace(value=np.array([8.,0.]),jacobian=np.array([[2.,3.],[0.,0.]]),
                                    level=2,comparisons=({'passed':False},{'passed':True}),evaluated_nodes=91)

    def evaluate(self,z,point,sigma,shared=None):
        self.calls.append((np.asarray(z).copy(),np.asarray(point).copy(),sigma,shared))
        return self.result


@pytest.mark.parametrize('gradient',[False,True])
def test_selects_qualified_upper_and_checks_gradients_for_value_only(gradient):
    lower=FixedFold([10.,0.],[[1.,2.],[0.,0.]])
    upper=FixedFold([10.002,0.],[[1.002,2.],[0.,0.]])
    fallback=FixedFallback();shared=object()
    qualified=QualifiedRES(lower,upper,2.,fallback=fallback,budget=Budget(.002,.002))
    z=np.array([.1,.2]);point=np.array([1.5,.9,.8])
    value,jacobian,nodes=qualified.evaluate(z,point,gradient,shared=shared)
    np.testing.assert_array_equal(value,upper.value)
    np.testing.assert_array_equal(jacobian,upper.jacobian if gradient else np.zeros_like(upper.jacobian))
    assert nodes==[] and not fallback.calls
    for fold in (lower,upper):
        assert len(fold.calls)==1 and fold.calls[0][2] is True and fold.calls[0][3] is shared
        np.testing.assert_array_equal(fold.calls[0][0],z)
        np.testing.assert_array_equal(fold.calls[0][1],point)
    assert qualified.last_receipt['backend']=='cumulative'
    assert qualified.last_receipt['primitive_comparison']['passed']


@pytest.mark.parametrize('gradient',[False,True])
def test_gradient_only_failure_uses_direct_fallback_even_for_value_only(gradient):
    lower=FixedFold([10.,0.],[[1.,2.],[0.,0.]])
    upper=FixedFold([10.,0.],[[1.,2.1],[0.,0.]])
    fallback=FixedFallback();shared=object()
    qualified=QualifiedRES(lower,upper,2.,fallback=fallback,budget=Budget(.002,.002))
    z=np.array([.1,.2]);point=np.array([1.5,.9,.8])
    value,jacobian,nodes=qualified.evaluate(z,point,gradient,shared=shared)
    np.testing.assert_array_equal(value,fallback.result.value)
    np.testing.assert_array_equal(jacobian,fallback.result.jacobian if gradient else np.zeros_like(fallback.result.jacobian))
    assert nodes==[91] and len(fallback.calls)==1
    call=fallback.calls[0]
    np.testing.assert_array_equal(call[0],z);np.testing.assert_array_equal(call[1],point)
    assert call[2]==2. and call[3] is shared
    receipt=qualified.last_receipt
    assert receipt['backend']=='direct_adaptive' and receipt['level']==2
    assert receipt['comparisons']==fallback.result.comparisons
    assert receipt['primitive_comparison']['max_value_sigma']==0
    assert not receipt['primitive_comparison']['passed']


def test_failed_gradient_without_fallback_remains_explicit():
    lower=FixedFold([10.,0.],[[1.,2.],[0.,0.]])
    upper=FixedFold([10.,0.],[[1.,3.],[0.,0.]])
    qualified=QualifiedRES(lower,upper,1.)
    with pytest.raises(RefinementFailure) as error:
        qualified.evaluate(np.zeros(2),np.array([1.5,.9,.8]),False)
    assert len(error.value.records)==1
    assert error.value.records[0]['max_value_sigma']==0
    assert error.value.records[0]['max_gradient_sigma']==1
    assert not error.value.records[0]['passed']


@pytest.mark.parametrize('which',['lower','upper'])
@pytest.mark.parametrize('field',['value','jacobian'])
@pytest.mark.parametrize('nonfinite',[np.nan,np.inf])
def test_nonfinite_is_invalid_not_an_error_estimate_or_fallback(which,field,nonfinite):
    folds={name:FixedFold([10.,0.],[[1.,2.],[0.,0.]]) for name in ('lower','upper')}
    getattr(folds[which],field).flat[0]=nonfinite
    fallback=FixedFallback()
    qualified=QualifiedRES(folds['lower'],folds['upper'],1.,fallback=fallback)
    with pytest.raises(ValueError,match='Nonfinite'):
        qualified.evaluate(np.zeros(2),np.array([1.5,.9,.8]),False)
    assert not fallback.calls


def test_requalifies_after_parameters_change():
    lower=FixedFold([10.,0.],[[1.,2.],[0.,0.]])
    upper=FixedFold([10.,0.],[[1.,2.],[0.,0.]])
    qualified=QualifiedRES(lower,upper,1.)
    point=np.array([1.5,.9,.8])
    qualified.evaluate(np.zeros(2),point)
    upper.jacobian[0,1]+=1.
    with pytest.raises(RefinementFailure):qualified.evaluate(np.ones(2),point)
    assert len(lower.calls)==len(upper.calls)==2
    assert not qualified.last_receipt['primitive_comparison']['passed']


@pytest.mark.parametrize('sigma',[0.,-1.,np.inf,np.nan])
def test_rejects_invalid_data_error(sigma):
    fold=FixedFold([10.,0.],[[1.,2.],[0.,0.]])
    with pytest.raises(ValueError,match='Positive raw-unit data error'):
        QualifiedRES(fold,fold,sigma)

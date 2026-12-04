import numpy as np
import pytest
from genie_diff_scanner.numerics.refinement import Budget,select_rule,RefinementFailure


def test_gradient_and_components_cannot_cancel_a_failed_rule():
    calls=[]
    pairs=[(np.array([1.,-1.]),np.array([[1.],[0.]])),
           (np.array([.99,-.99]),np.array([[.8],[0.]])),
           (np.array([.99001,-.99001]),np.array([[.80001],[0.]]))]
    def evaluate(i):calls.append(i);return pairs[i]
    result,level,records=select_rule([lambda i=i:evaluate(i) for i in range(3)],1.,Budget(.02,.001))
    assert level==2 and calls==[0,1,2]
    assert not records[0]['passed'] and records[1]['passed']
    np.testing.assert_array_equal(result[0],pairs[2][0])


def test_exhaustion_and_invalid_values_remain_explicit():
    with pytest.raises(RefinementFailure) as exc:
        select_rule([lambda:(np.ones(2),np.zeros((2,1))),lambda:(np.zeros(2),np.zeros((2,1)))],1.)
    assert not exc.value.records[-1]['passed']
    with pytest.raises(ValueError,match='Nonfinite'):
        Budget().assess((np.ones(1),np.zeros((1,1))),(np.array([np.nan]),np.zeros((1,1))),1.)

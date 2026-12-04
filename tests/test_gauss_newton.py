import numpy as np
import pytest
from genie_diff_scanner.inference.gauss_newton import direction,solve,sensitivity_metric,predicted_reduction


def test_linear_solution_and_rank_deficiency():
    j=np.array([[1.,1.,0.],[0.,0.,2.]])
    r=np.array([2.,-2.]);d=direction(r,j,10.)
    np.testing.assert_allclose(j@d,-r,atol=1e-14)
    np.testing.assert_allclose(d,[-1.,-1.,1.],atol=1e-14)


def test_damping_obeys_radius_and_descends():
    j=np.diag([1e-4,1.,100.]);r=np.ones(3);d=direction(r,j,.1)
    assert np.linalg.norm(d)<=.1*(1+1e-14) and (j.T@r)@d<0
    assert np.linalg.norm(r+j@d)<np.linalg.norm(r)
    np.testing.assert_array_equal(direction(np.ones(2),np.zeros((2,3))),np.zeros(3))
    with pytest.raises(ValueError):direction(np.ones(2),np.ones((2,3)),0.)


def test_conservative_sensitivity_metric_and_rank_zero():
    j=np.array([[1e-12,1.,100.],[1e-12,-1.,100.]])
    np.testing.assert_allclose(sensitivity_metric(j),[1.,1.,100.])
    np.testing.assert_allclose(sensitivity_metric(j,maximum=10),[1.,1.,10.])
    solved=solve(np.ones(2),j,radius=.2,metric=sensitivity_metric(j))
    assert solved.metric_norm<=.2*(1+1e-14)
    assert abs(solved.step[0])<1e-9
    assert solved.rank==2 and solved.damping>0 and solved.boundary
    zero=solve(np.ones(2),np.zeros((2,3)),metric=np.ones(3))
    assert zero.rank==0 and zero.predicted_reduction==0
    np.testing.assert_array_equal(zero.step,np.zeros(3))


def test_prediction_uses_actual_projected_step_and_mean_square_units():
    r=np.array([3.,1.]);j=np.eye(2);proposed=solve(r,j,10.)
    projected=proposed.step*np.array([.1,1.])
    actual=np.mean(r*r)-np.mean((r+j@projected)**2)
    np.testing.assert_allclose(predicted_reduction(r,j,projected),actual)
    assert predicted_reduction(r,j,projected)<proposed.predicted_reduction


@pytest.mark.parametrize('kwargs',[{'metric':[0.,1.]},{'damping':-1.},{'rcond':-1.}])
def test_invalid_solve_controls(kwargs):
    with pytest.raises(ValueError):solve(np.ones(2),np.eye(2),**kwargs)
    with pytest.raises(ValueError):solve(np.empty(0),np.empty((0,2)))

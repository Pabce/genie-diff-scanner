import numpy as np
import pytest
from diff_xsec.inference.gauss_newton import direction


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

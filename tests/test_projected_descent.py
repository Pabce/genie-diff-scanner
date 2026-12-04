import numpy as np
import pytest
from genie_diff_scanner.inference.projected_descent import projected_step,projected_gradient,feasible_difference,scaled_bounds
from genie_diff_scanner.inference.fit_spec import FitSpec,Coordinate


def test_bound_does_not_stop_other_coordinates():
    # Unconstrained optimum (-1,3), constrained optimum (0,3).
    z=np.array([0.,0.]);lo=np.array([0.,-np.inf]);hi=np.array([np.inf,np.inf])
    for _ in range(100):z=projected_step(z,2*(z-np.array([-1.,3.])),.1,lo,hi)
    np.testing.assert_allclose(z,[0.,3.],atol=1e-8)
    assert np.linalg.norm(projected_gradient(z,2*(z-[-1.,3.]),lo,hi))<1e-8
    assert np.linalg.norm(2*(z-[-1.,3.]))>1


def test_feasible_finite_difference_checks_the_inward_derivative():
    f=lambda x:np.sum((x-np.array([-1.,3.]))**2) if x[0]>=0 else np.nan
    for i,expected in enumerate((2.,-6.)):
        value,kind=feasible_difference(f,np.zeros(2),i,1e-4)
        assert value==pytest.approx(expected,abs=1e-7)
        assert kind==('forward_second_order' if i==0 else 'central')


def test_scaled_bound_roundoff_stays_inside_physical_interval():
    b=FitSpec((Coordinate('Wcut',.17,1.69,2.),)).bind()
    lo,hi=scaled_bounds(b)
    assert b.centers[0]+.17*lo[0]>=1.69
    assert b.centers[0]+.17*hi[0]<=2.

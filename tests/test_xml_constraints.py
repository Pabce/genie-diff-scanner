import numpy as np
from genie_diff_scanner.inference.fit_spec import FitSpec,Coordinate
from genie_diff_scanner.inference.xml_constraints import Constraints


def test_physical_mean_projection_preserves_other_coordinates_and_tangent():
    bound=FitSpec((Coordinate('KNO-Alpha-vn',.02),Coordinate('KNO-Beta-vn',.142,.1),Coordinate('RES-Mv',.084,.1))).bind()
    constraints=Constraints(bound);z=np.array([-20.,-8.,.7]);x=constraints.project(z)
    assert x[2]==z[2]
    assert np.linalg.norm(x-z)>0
    plane=constraints.planes[0]
    assert plane['normal']@x+plane['offset']>=constraints.margin-1e-15
    np.testing.assert_allclose(constraints.project(x),x,atol=1e-14)
    # Both coordinates are free here, so the projection must retain the
    # direction tangent to the physical half-space.
    tangent=np.array([plane['normal'][1],-plane['normal'][0],0.])
    np.testing.assert_allclose((x-z)@tangent,0.,atol=1e-12)
    assert len(constraints.active(x))==1

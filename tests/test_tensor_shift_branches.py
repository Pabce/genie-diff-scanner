import numpy as np
from genie_diff_scanner.inference.fit_spec import FitSpec,Coordinate
from genie_diff_scanner.inference.smooth_branches import TensorShiftBranches
from genie_diff_scanner.inference.projected_descent import feasible_difference


def test_tensor_kink_uses_one_sided_gradient_without_smoothing():
    bound=FitSpec((Coordinate('RFG-NucRemovalE@Pdg=1000060120',.002),)).bind()
    b=TensorShiftBranches(bound,[.1,.2,.3],[.093,.093+1e-16]);z=np.array([(.0035-2e-15-.02)/.002])
    b.select(z);z=b.project(z)
    def f(x):
        if not b.contains(x):return np.nan
        eb=bound.centers[0]+.002*x[0]
        return abs(eb-.0035)
    value,stencil=feasible_difference(f,z,0,1e-5)
    assert stencil=='backward_second_order'
    np.testing.assert_allclose(value,-.002,rtol=1e-7)
    assert b.active(z) and any(b.physical(v)>.0035 for v in b.neighbors(z))
    assert b.interval[1]-b.interval[0]>.01  # roundoff duplicate knots were merged

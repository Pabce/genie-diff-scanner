import numpy as np
from genie_diff_scanner.inference.fit_spec import FitSpec,Coordinate
from genie_diff_scanner.inference.join_branches import JoinBranches


def test_native_multiplicity_knot_event_and_feasible_stencil():
    b=FitSpec((Coordinate('Wcut',.17),)).bind();branches=JoinBranches(b)
    event=1.787552754553398;z=np.array([(event+1e-8-1.7)/.17]);branches.select(z)
    np.testing.assert_allclose(branches.raw[0],event,atol=1e-14)
    boundary=branches.project(z-1.)
    assert branches.physical(boundary)>event
    assert branches.contains(boundary)
    assert not branches.contains(boundary-1e-5)
    assert len(branches.active(boundary))==1
    assert any(branches.physical(x)<event for x in branches.neighbors(boundary))

import json
from pathlib import Path
import numpy as np
import pytest
from genie_diff_scanner.inference.fit_spec import FitSpec, Coordinate
from genie_diff_scanner.inference.native_kno import NativeKNOConstraints, Policy


def test_nominal_passes_and_old_nonfinite_endpoint_is_rejected():
    root=Path(__file__).resolve().parents[1]
    spec=FitSpec.from_dict(json.loads((root/'config/xml-fit-moving-cut.json').read_text()))
    bound=spec.bind(); guard=NativeKNOConstraints(bound)
    assert guard.check(np.zeros(len(spec.free)))['passed']
    old=json.loads((root/'audit/moving-cut-2026-10-30/fit-v3/summary.json').read_text())
    z=np.array([(old['parameters'][c.name]-center)/c.scale for c,center in zip(spec.free,bound.centers)])
    assert not guard.check(z)['passed']
    projected=guard.project(z)
    assert guard.check(projected)['passed']
    np.testing.assert_allclose(guard.project(projected),projected,atol=1e-12)
    assert len(guard.active(projected))>=1
    assert projected[5]==z[5]  # Wcut preserved; all other physics unchanged.
    np.testing.assert_allclose(projected[np.arange(11)!=9],z[np.arange(11)!=9])


def test_coupled_projection_keeps_tangent_and_levy_free():
    bound=FitSpec((Coordinate('KNO-Alpha-vn',.02),Coordinate('KNO-Beta-vn',.142),
                   Coordinate('KNO-LevyC-vn',.5),Coordinate('RES-Mv',.084))).bind()
    guard=NativeKNOConstraints(bound);z=np.array([0.,-6.,0.,.7]);x=guard.project(z)
    assert guard.check(x)['passed'] and x[3]==z[3]
    assert all(x[i]!=z[i] for i in range(3))
    normal=np.array(guard.active(x)[0]['normal'])
    correction=x-z
    np.testing.assert_allclose(correction,normal*(correction@normal)/(normal@normal),atol=1e-9)


def test_whole_domain_and_negative_beta_are_checked():
    bound=FitSpec((Coordinate('KNO-Alpha-vn'),Coordinate('KNO-Beta-vn'),Coordinate('Wcut'))).bind()
    guard=NativeKNOConstraints(bound)
    # Positive mean near the fit support, negative farther into native KNO use.
    z=np.array([1.2,-2.02,0.])
    assert not guard.check(z)['passed']
    assert guard.check(guard.project(z))['passed']
    assert guard.intervals(4.)[-1][-1]==4.1
    assert NativeKNOConstraints(bound,Policy(hadronization_wmax=4.)).intervals(1.7)[-1][-1]==4.


def test_arithmetic_guard_rejects_more_than_positive_mean():
    bound=FitSpec((Coordinate('KNO-LevyC-vn'),Coordinate('KNO-Alpha-vn'))).bind()
    guard=NativeKNOConstraints(bound)
    assert not guard.check(np.array([1e3,1e4]))['passed']  # exp/pow arithmetic
    assert not guard.check(np.array([-5.22+1e-200,1.]))['passed']
    assert not guard.check(np.array([0.,1e300]))['passed']  # normalization underflow


def test_wcut_cannot_expose_uninitialized_legacy_multiplicity_cap():
    bound=FitSpec((Coordinate('Wcut',.17),Coordinate('RES-Mv',.084))).bind()
    guard=NativeKNOConstraints(bound)
    assert guard.legacy_threshold==pytest.approx(2.335267213,abs=1e-12)
    assert guard.maximum_wcut==pytest.approx(guard.legacy_threshold-1e-8,abs=1e-14)
    z=np.array([(2.61-bound.centers[0])/.17,.7])
    assert not guard.check(z)['passed']
    projected=guard.project(z)
    assert guard.check(projected)['passed'] and projected[1]==z[1]
    assert bound.physical(projected)[0]<=guard.maximum_wcut
    assert guard.active(projected)[0]['name']=='GENIE AGKY legacy multiplicity-cap compatibility'
    np.testing.assert_array_equal(guard.project(projected),projected)
    inside=projected.copy();inside[0]-=.01
    assert guard.check(inside)['passed'] and not guard.active(inside)
    assert guard.receipt()['legacy_cap']['maximum_wcut']==guard.maximum_wcut


def test_unsafe_fixed_cut_is_rejected_without_changing_other_physics():
    from genie_diff_scanner.observables import c12
    bound=FitSpec((Coordinate('RES-Mv'),)).bind(c12.replace(c12.Parameters(),'Wcut',2.61))
    guard=NativeKNOConstraints(bound)
    assert not guard.check(np.zeros(1))['passed']
    with pytest.raises(ValueError,match='Fixed Wcut'):
        guard.project(np.zeros(1))

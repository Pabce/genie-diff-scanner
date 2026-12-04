import json
import numpy as np
import pytest
from genie_diff_scanner.inference.gauss_newton import solve
from genie_diff_scanner.inference.trust_region import State,Policy,assess


def test_linear_model_accepts_and_expands_only_actual_boundary_step():
    r=np.array([3.,4.]);j=np.eye(2);state=State(radius=2.)
    proposed=solve(r,j,state.radius)
    result=assess(state,r,j,proposed.step,r+j@proposed.step,step_damping=proposed.damping)
    assert result.accept and result.rho==pytest.approx(1.)
    assert result.state.radius==4 and result.state.accepted==1
    assert result.state.damping==proposed.damping/2
    small=proposed.step*.1
    projected=assess(state,r,j,small,r+j@small,step_damping=proposed.damping)
    assert projected.accept and projected.rho==pytest.approx(1.)
    assert projected.state.radius==2.


def test_bad_model_rejects_and_shrinks_and_serializes_resume_state():
    state=State(radius=2.,damping=.1);r=np.array([2.,3.]);j=np.eye(2);step=np.array([-.5,-.5])
    rejected=assess(state,r,j,step,r+1.)
    assert not rejected.accept and rejected.rho<0
    assert rejected.state.radius==1. and rejected.state.damping==.4
    assert rejected.state.rejected==1
    restored=State.from_dict(json.loads(json.dumps(rejected.state.to_dict())))
    assert restored==rejected.state
    assert json.loads(json.dumps(rejected.to_dict()))['reason']=='insufficient_reduction'


def test_accepted_poor_ratio_shrinks_next_step():
    state=State(radius=2.);r=np.array([2.]);j=np.ones((1,1));step=np.array([-1.])
    # Prediction 3; actual improvement .6 means rho .2 (accepted, then shrink).
    result=assess(state,r,j,step,np.sqrt(np.array([3.4])))
    assert result.accept and result.rho==pytest.approx(.2)
    assert result.state.radius==1.


@pytest.mark.parametrize('trial',[None,np.array([np.nan])])
def test_invalid_trial_is_explicit_rejection_without_nan_history(trial):
    result=assess(State(),np.ones(1),np.ones((1,1)),np.array([-.1]),trial)
    assert not result.accept and result.rho is None and result.actual_reduction is None
    assert result.reason=='invalid_trial'
    json.dumps(result.to_dict(),allow_nan=False)


def test_no_prediction_and_policy_validation():
    result=assess(State(),np.ones(1),np.zeros((1,1)),np.zeros(1),np.ones(1))
    assert not result.accept and result.reason=='nonpositive_prediction'
    with pytest.raises(ValueError):State(radius=0.)
    with pytest.raises(ValueError):State(rejected=1.2)
    with pytest.raises(ValueError):Policy(shrink_ratio=.8)
    with pytest.raises(ValueError):assess(State(),np.ones(1),np.ones((1,1)),np.zeros(1),np.ones(2))


def test_tiny_prediction_does_not_form_spurious_huge_ratio():
    result=assess(State(),np.array([1.]),np.ones((1,1)),np.array([-1e-18]),np.array([1.-1e-15]))
    assert not result.accept and result.rho is None and result.reason=='prediction_below_precision'
    assert result.state.radius==2. and result.state.damping==0.

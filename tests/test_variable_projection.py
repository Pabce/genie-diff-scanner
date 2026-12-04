import numpy as np
import pytest
from genie_diff_scanner.inference.variable_projection import solve


def finite_difference(fn,x,h=1e-6):
    return np.stack([(fn(x+np.eye(len(x))[k]*h)-fn(x-np.eye(len(x))[k]*h))/(2*h)
                     for k in range(len(x))],axis=-1)


def test_synthetic_three_component_closure():
    rng=np.random.default_rng(42);a=rng.uniform(.1,2.,(30,3));scales=np.array([.7,1.3,2.])
    offset=rng.uniform(0.,.1,30)
    result=solve(a,a@scales+offset,offset)
    assert result.status=='interior' and result.differentiable and result.rank==3
    np.testing.assert_allclose(result.scales,scales,rtol=1e-13)
    np.testing.assert_allclose(result.residual,0.,atol=1e-14)


def test_exact_profile_and_scale_derivatives_include_residual_term():
    rng=np.random.default_rng(7);base=rng.uniform(.1,1.,(17,3));aj=rng.normal(0.,.2,(17,3,4))
    oj=rng.normal(0.,.15,(17,4));x=np.array([.1,-.2,.05,.15])
    target=base@np.array([.8,1.2,1.7])+rng.normal(0.,.3,17)
    def solution(xx,derivatives=False):
        return solve(base+np.einsum('nkp,p->nk',aj,xx),target,oj@xx,
                     basis_jacobian=aj if derivatives else None,offset_jacobian=oj if derivatives else None)
    result=solution(x,True)
    assert result.status=='interior' and np.linalg.norm(result.residual)>.1
    fd=finite_difference(lambda xx:solution(xx).residual,x)
    sc=finite_difference(lambda xx:solution(xx).scales,x)
    np.testing.assert_allclose(result.profile_jacobian,fd,rtol=2e-7,atol=2e-9)
    np.testing.assert_allclose(result.scale_jacobian,sc,rtol=2e-7,atol=2e-9)
    # The simpler projected partial derivative is observably incomplete here.
    a=base+np.einsum('nkp,p->nk',aj,x);direct=np.einsum('nkp,k->np',aj,result.scales)+oj
    approximate=direct-a@np.linalg.lstsq(a,direct,rcond=None)[0]
    assert np.linalg.norm(approximate-result.profile_jacobian)>1e-2
    objective_fd=finite_difference(lambda xx:np.array(solution(xx).objective),x)
    np.testing.assert_allclose(2*result.residual@result.profile_jacobian/len(target),objective_fd,rtol=2e-7)


def test_strict_zero_scale_branch_derivative_and_kkt():
    a=np.eye(3);target=np.array([-2.,1.,3.]);aj=np.zeros((3,3,1));aj[1,1,0]=.2
    result=solve(a,target,basis_jacobian=aj)
    assert result.status=='active_bound' and result.differentiable
    np.testing.assert_array_equal(result.active,[True,False,False])
    np.testing.assert_allclose(result.scales,[0.,1.,3.])
    assert result.gradient[0]>0
    fd=finite_difference(lambda xx:solve(a+xx[0]*aj[:,:,0],target).residual,np.zeros(1))
    np.testing.assert_allclose(result.profile_jacobian,fd,atol=1e-9)
    np.testing.assert_allclose(result.scale_jacobian[:,0],[0.,-.2,0.],atol=1e-14)


def test_degenerate_and_active_transition_never_fabricate_jacobians():
    a=np.array([[1.,1.,0.],[0.,0.,1.],[1.,1.,1.]])
    result=solve(a,np.array([2.,3.,5.]),basis_jacobian=np.zeros((3,3,1)))
    assert result.status=='rank_deficient' and not result.differentiable
    assert result.profile_jacobian is None and result.scale_jacobian is None
    np.testing.assert_allclose(result.scales,[1.,1.,3.],atol=1e-14)
    crossing=solve(np.eye(2),np.array([0.,1.]),offset_jacobian=np.ones((2,1)))
    assert crossing.status=='active_transition' and not crossing.differentiable
    assert crossing.profile_jacobian is None


def test_all_zero_strict_branch_and_offset_only_derivative():
    oj=np.arange(6.).reshape(3,2)
    result=solve(np.eye(3),-np.ones(3),offset_jacobian=oj)
    assert result.differentiable and result.rank==0 and result.status=='active_bound'
    np.testing.assert_allclose(result.profile_jacobian,oj)
    np.testing.assert_array_equal(result.scale_jacobian,np.zeros((3,2)))


@pytest.mark.parametrize('change',[{'target':[np.nan,1.]},{'basis_jacobian':np.zeros((2,2))},
                                   {'offset_jacobian':np.zeros((3,1))},{'rcond':-1.}])
def test_invalid_inputs(change):
    kwargs=dict(basis=np.eye(2),target=np.ones(2));kwargs.update(change)
    with pytest.raises(ValueError):solve(**kwargs)

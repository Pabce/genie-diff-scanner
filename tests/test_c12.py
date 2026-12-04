import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import mec_c12
from genie_diff_scanner.observables import c12,inelastic_c12
from test_qe_c12 import constant_model
from test_mec_c12 import synthetic_table
from test_res_dis import grid


def test_shared_parameters_reach_both_tensor_channels():
    model=c12.Model(constant_model(),mec_c12.Model(synthetic_table(linear=True)),grid())
    p=c12.Parameters();point=(.56,.3,.8)
    f=lambda pp:c12._tensors(model,pp,*point)[0]
    a=f(p);b=f(c12.replace(p,'common.alpha',p.inelastic.common.alpha*1.03))
    np.testing.assert_allclose(b,a*1.03**2,rtol=1e-13)
    eb=c12.replace(p,'RFG-NucRemovalE@Pdg=1000060120',.03)
    shifted=f(eb);assert shifted[0]==a[0] and shifted[1]!=a[1]
    for name in c12.INITIAL_FIT:
        pp=c12.replace(p,name,c12.get(p,name)+.001)
        np.testing.assert_allclose(c12.get(pp,name)-c12.get(p,name),.001)
    with pytest.raises(NotImplementedError):c12.get(p,'tensor_internal_parameters')


def test_failed_nuclear_component_blocks_complete_prediction():
    model=c12.Model(constant_model(),mec_c12.Model(synthetic_table()),grid());p=c12.Parameters()
    p=p._replace(inelastic=p.inelastic._replace(nuclear=p.inelastic.nuclear._replace(target_mass=-1)))
    r=inelastic_c12.rules(2,2,2,32)
    result=jax.jit(c12.density)(model,p,.56,.3,.8,r,r)
    assert np.isfinite(result.components[:2]).all()
    assert np.all(np.asarray(result.statuses[2:])==2)
    assert np.isnan(result.total)


def test_nonsmooth_tensor_value_is_valid_but_failed_values_are_not():
    result=c12.Result(jnp.array([2.,3.,4.,5.]),jnp.array([1,1,0,0]),jnp.zeros(4))
    assert result.total==14.
    for bad in [2,3]:
        assert np.isnan(result._replace(statuses=result.statuses.at[2].set(bad)).total)


def test_scale_fit_can_use_a_fixed_tensor_knot():
    model=c12.Model(constant_model(),mec_c12.Model(synthetic_table()),grid());p=c12.Parameters()
    r=inelastic_c12.rules(2,2,2,32);point=(.625,.5,.9)
    assert c12._tensors(model,p,*point)[1][0]==1
    fn=jax.jit(c12.value_and_jacobian,static_argnames=('parameter_names',))
    result=fn(model,p,*point,r,r,parameter_names=('QEL-EM-XSecScale','MEC-EM-XSecScale'))
    assert np.all(np.asarray(result.prediction.statuses)==0)
    expected=np.zeros((4,2));expected[0,0]=result.prediction.components[0];expected[1,1]=result.prediction.components[1]
    np.testing.assert_allclose(result.jacobian,expected,rtol=1e-13,atol=1e-12)

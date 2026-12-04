import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models.mec_controls import cubic_spline, mec_scale, qvalue_shift_key


def parameters():
    return {'MECScaleVsW-Default-Weight':.9,
            'MECScaleVsW-LowerLimitQ3':jnp.array([.1,.4,.8,1.2]),
            'MECScaleVsW-LowerLimitQ0':jnp.array([.01,.03,.15,.5]),
            'MECScaleVsW-WValues':jnp.array([.94,1.1,1.3]),
            'MECScaleVsW-Weights':jnp.array([1.2,.8,1.1])}


@pytest.mark.parametrize('n',[2,3,4,7])
def test_polynomial_spline_including_extrapolation_and_live_knots(n):
    x=jnp.linspace(.1,1.3,n);degree=min(n-1,3)
    function=lambda x:1+sum((i+1)*x**i for i in range(1,degree+1))
    q=jnp.array([-.2,.3,.9,1.7])
    np.testing.assert_allclose(cubic_spline(x,function(x),q),function(q),rtol=2e-13)
    derivative=jax.jacfwd(lambda y:cubic_spline(x,y,q))(function(x))
    np.testing.assert_allclose(derivative.sum(axis=1),1.,atol=2e-13)
    if n>=4:
        # Perturbing abscissae while recomputing polynomial values preserves it.
        gradient=jax.jacfwd(lambda t:cubic_spline(t,function(t),q))(x)
        np.testing.assert_allclose(gradient,0.,atol=3e-12)


def test_defaults_remain_live_and_bad_vectors_are_explicit():
    p=parameters();result=mec_scale(p,.09,.45)
    assert result.valid and np.isfinite(result.value)
    derivative=jax.grad(lambda d:mec_scale(dict(p,**{'MECScaleVsW-Default-Weight':d}),.09,.45).value)(p['MECScaleVsW-Default-Weight'])
    assert derivative>0
    p['MECScleVsW-LowerLimit-Weight']=.7
    derivative=jax.grad(lambda d:mec_scale(dict(p,**{'MECScaleVsW-Default-Weight':d}),.09,.45).value)(p['MECScaleVsW-Default-Weight'])
    assert derivative==0
    bad=dict(p,**{'MECScaleVsW-LowerLimitQ3':jnp.array([.1,.4,.4,1.2])})
    assert not mec_scale(bad,.09,.45).valid
    assert np.isnan(mec_scale(bad,.09,.45).value)
    with pytest.raises(ValueError):mec_scale(dict(p,**{'MECScaleVsW-Weights':jnp.array([1.,2.])}),.1,.5)


def test_duplicate_first_insert_and_exact_target_lookup():
    p=parameters();p['MECScaleVsW-WValues']=jnp.array([.94,.94,1.3]);p['MECScaleVsW-Weights']=jnp.array([1.2,99.,1.1])
    reference=dict(p,**{'MECScaleVsW-WValues':jnp.array([.94,1.3]),'MECScaleVsW-Weights':jnp.array([1.2,1.1])})
    actual=mec_scale(p,.2,.5)
    np.testing.assert_allclose(actual.value,mec_scale(reference,.2,.5).value)
    assert actual.nonsmooth
    p={'QvalueShiftDefault':.1,'QvalueShift@Pdg=1000180400':.2}
    assert qvalue_shift_key(p,1000180400)=='QvalueShift@Pdg=1000180400'
    assert qvalue_shift_key(p,1000060120)=='QvalueShiftDefault'


@pytest.mark.parametrize('q0',[-.1,0.,.01])
def test_native_negative_w_squared_constant_branch_has_zero_derivative(q0):
    p=parameters()
    result=mec_scale(p,q0,1.2)
    assert result.valid and result.value==1 and not result.nonsmooth
    value,derivative=jax.jit(jax.value_and_grad(lambda q:mec_scale(p,q,1.2).value))(q0)
    assert value==1 and derivative==0

import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import cevns as c,cevns_integrals as checked
from genie_diff_scanner.models.nuclear_general import Target
from genie_diff_scanner.core.contracts import Status


def test_underresolved_moments_do_not_get_numerical_acceptance():
    result=checked.assess_integral(c.Parameters(),Target(208,82),193.7,.2,moment_order=16,q_order=32)
    assert int(result.prediction.value_status[0])==Status.NONCONVERGED
    assert np.isnan(result.prediction.total)
    assert np.max(np.asarray(result.moment_relative_changes))>1e-3
    assert float(result.prediction.errors[0])>0


def test_converged_value_has_separate_moment_and_transfer_estimates():
    result=jax.jit(lambda p:checked.assess_integral(p,Target(208,82),193.7,.2))(c.Parameters())
    assert int(result.prediction.value_status[0])==Status.OK
    assert int(result.prediction.gradient_status[0])==Status.UNQUALIFIED
    assert float(result.prediction.total)>0
    assert np.all(np.asarray(result.moment_relative_changes)<1e-8)
    np.testing.assert_allclose(result.prediction.errors,result.density_error+result.transfer_error)


def test_point_axes_and_physical_zero_derivative_status():
    result=checked.checked_differential(c.Parameters(upper_multiplier=.2),Target(40,18),37.2,.03,jnp.array([0.,.0001,100.]),moment_order=64)
    assert result.values.shape==(1,3) and result.total.shape==(3,)
    np.testing.assert_array_equal(result.value_status[0],[Status.PHYSICAL_ZERO,Status.OK,Status.PHYSICAL_ZERO])
    np.testing.assert_array_equal(result.gradient_status[0],[Status.UNDEFINED_DERIVATIVE,Status.UNQUALIFIED,Status.UNQUALIFIED])


def test_active_xml_gradient_has_its_own_refinement_check():
    p=c.Parameters(upper_multiplier=.2);target=Target(40,18)
    result=jax.jit(lambda p:checked.checked_upper_derivative(p,target,37.2,.2,moment_order=64,q_order=32))(p)
    assert result.parameter_name=='nuclear-density-moment-gsl-upper-limit'
    assert int(result.status[0])==Status.OK and result.derivative[0]!=0
    assert int(result.prediction.gradient_status[0])==Status.UNQUALIFIED
    h=1e-6
    fd=(checked.checked_integral(p._replace(upper_multiplier=.2+h),target,37.2,.2,moment_order=64,q_order=32).total-checked.checked_integral(p._replace(upper_multiplier=.2-h),target,37.2,.2,moment_order=64,q_order=32).total)/(2*h)
    assert float(result.derivative[0])==pytest.approx(float(fd),rel=3e-8)
    failed=checked.checked_upper_derivative(p,target,37.2,.2,moment_order=4,q_order=4)
    assert int(failed.status[0])==Status.NONCONVERGED


def test_invalid_controls_and_recoil_bin_status():
    p=c.Parameters(upper_multiplier=.2);target=Target(40,18)
    for kwargs in ({'rtol':0.},{'atol':-1.},{'moment_rtol':jnp.inf}):
        result=checked.checked_integral(p,target,37.2,.03,moment_order=32,q_order=16,**kwargs)
        assert int(result.value_status[0])==Status.INVALID_INPUT and np.isnan(result.total)
    result=checked.checked_recoil_bin(p,target,37.2,.03,.002,.001,moment_order=32,q_order=16)
    assert int(result.value_status[0])==Status.INVALID_INPUT
    result=checked.checked_upper_derivative(p,target,37.2,.03,moment_order=32,q_order=16,gradient_rtol=0.)
    assert int(result.status[0])==Status.INVALID_INPUT


def test_integer_upper_limit_is_a_continuous_coordinate():
    target=Target(12,6)
    result=checked.checked_upper_derivative(c.Parameters(upper_multiplier=1),target,11.2,.03,moment_order=64,q_order=16)
    floating=checked.checked_upper_derivative(c.Parameters(upper_multiplier=1.),target,11.2,.03,moment_order=64,q_order=16)
    np.testing.assert_array_equal(result.derivative,floating.derivative)
    np.testing.assert_array_equal(result.status,floating.status)

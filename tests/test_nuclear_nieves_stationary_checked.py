import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.core.contracts import Prediction, Status
from genie_diff_scanner.models import nuclear_nieves_stationary_checked as c
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre


def prediction(value,status=Status.OK,gradient=Status.UNQUALIFIED):
    value=jnp.atleast_1d(value)
    return Prediction(value,jnp.full(value.shape,status),jnp.full(value.shape,gradient),jnp.full(value.shape,jnp.nan))


def test_moving_endpoint_polynomial_value_and_complete_derivatives():
    # Independent exact integral a*int_0^b x^2 dx = a*b^3/3.
    def evaluate(theta,order):
        rule=gauss_legendre(order);a,b=theta
        x=b*rule.nodes
        return prediction(a*b*jnp.dot(rule.weights,x*x))
    theta=jnp.array([2.,3.])
    result=jax.jit(lambda t:c.assess_coordinates(evaluate,t,coordinate_names=('a','b'),scales=jnp.ones(2),coarse_order=2,fine_order=3,rtol=1e-13,gradient_rtol=1e-13))(theta)
    np.testing.assert_allclose(result.value.prediction.total,18.,rtol=1e-14)
    np.testing.assert_allclose(result.derivatives,[[9.,18.]],rtol=1e-14)
    np.testing.assert_array_equal(result.coordinate_status,[[Status.OK,Status.OK]])
    assert result.value.prediction.gradient_status[0]==Status.UNQUALIFIED


def test_zero_value_does_not_establish_gradient_convergence():
    def evaluate(theta,order):
        rule=gauss_legendre(order)
        value=theta[0]*jnp.dot(rule.weights,jnp.exp(8*rule.nodes))
        return prediction(value,Status.PHYSICAL_ZERO)
    result=c.assess_coordinates(evaluate,jnp.array([0.]),coordinate_names=('amplitude',),scales=jnp.ones(1),coarse_order=2,fine_order=4,gradient_rtol=1e-8)
    assert result.value.prediction.value_status[0]==Status.PHYSICAL_ZERO
    assert result.value.prediction.gradient_status[0]==Status.UNQUALIFIED
    assert result.coordinate_status[0,0]==Status.NONCONVERGED
    assert result.derivatives[0,0]>0 and result.derivative_errors[0,0]>0


def test_mixed_failed_rules_keep_invalid_precedence_and_component_axis():
    a=prediction(jnp.array([[1.,2.]]),Status.INVALID_INPUT)
    b=prediction(jnp.array([[1.,2.]]),Status.UNQUALIFIED)
    result=c._compare(a,b,1e-4,0.).prediction
    np.testing.assert_array_equal(result.value_status,[[Status.INVALID_INPUT]*2])
    assert result.total.shape==(2,) and np.isnan(result.total).all()
    bad=prediction(1.,Status.PHYSICAL_ZERO)
    assert c._compare(bad,prediction(1.),1e-4,0.).prediction.value_status[0]==Status.INVALID_INPUT
    missing=prediction(jnp.nan,Status.MISSING_ASSET)
    assert c._compare(missing,prediction(1.),1e-4,0.).prediction.value_status[0]==Status.MISSING_ASSET


def test_undefined_derivative_remains_undefined_after_both_checks():
    evaluate=lambda t,order:prediction(t[0]**2,gradient=Status.UNDEFINED_DERIVATIVE)
    result=c.assess_coordinates(evaluate,jnp.array([2.]),coordinate_names=('a',),scales=jnp.ones(1),coarse_order=2,fine_order=4)
    assert result.value.prediction.value_status[0]==Status.OK
    assert result.value.prediction.gradient_status[0]==Status.UNDEFINED_DERIVATIVE
    assert result.coordinate_status[0,0]==Status.UNDEFINED_DERIVATIVE


def test_nonfinite_coordinate_and_tolerance_controls_are_invalid():
    evaluate=lambda t,order:prediction(t[0]**2)
    options=dict(coordinate_names=('a',),scales=jnp.ones(1),coarse_order=2,fine_order=4)
    for changes in ({'scales':jnp.array([0.])},{'gradient_rtol':0.},{'gradient_atol':jnp.inf}):
        result=c.assess_coordinates(evaluate,jnp.array([2.]),**(options|changes))
        assert result.coordinate_status[0,0]==Status.INVALID_INPUT
    assert c._compare(prediction(1.),prediction(1.),jnp.inf,0.).prediction.value_status[0]==Status.INVALID_INPUT
    result=c.assess_coordinates(evaluate,jnp.array([jnp.nan]),**options)
    assert result.value.prediction.value_status[0]==Status.INVALID_INPUT
    assert result.coordinate_status[0,0]==Status.INVALID_INPUT


def test_static_contract_rejects_bad_orders_and_coordinate_schema():
    with pytest.raises(ValueError):c._rules(4,4)
    with pytest.raises(TypeError):c._rules(True,4)
    with pytest.raises(ValueError):c.assess_coordinates(lambda t,o:prediction(t[0]),jnp.ones(2),coordinate_names=('a','a'),scales=jnp.ones(2))
    with pytest.raises(ValueError):c.assess_coordinates(lambda t,o:prediction(t[0]),jnp.ones(2),coordinate_names=('a',),scales=jnp.ones(2))

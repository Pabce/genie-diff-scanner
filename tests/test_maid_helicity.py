import jax
import jax.numpy as jnp
import numpy as np
import pytest

from genie_diff_scanner.core.contracts import Status
from genie_diff_scanner.models import maid_helicity as m


def test_polynomial_degree_and_independent_derivative():
    c = jnp.asarray([2., 3., 5., 7., .2])
    q = .7
    expected = 2*(1+3*q+5*q*q+7*q**4)*np.exp(-.2*q)
    derivative = 2*np.exp(-.2*q)*(3+10*q+28*q**3-.2*(1+3*q+5*q*q+7*q**4))
    np.testing.assert_allclose(m.polynomial(c, q), expected, rtol=1e-14)
    np.testing.assert_allclose(jax.grad(lambda x:m.polynomial(c, x))(q), derivative, rtol=1e-14)


def test_native_real_photon_availability_and_p11_exception():
    coeff = jnp.asarray([[1., 0., 0., 0., 0.], [2., 0., 0., 0., 0.], [0., 0., 0., 0., 0.]])
    fn = lambda q:m.compute({}, 1.9, q, .94, resonance='F35(1905)', coefficients=coeff, alpha=.0073)
    assert bool(fn(1e-12).native_valid)
    missing = fn(2e-12)
    assert not bool(missing.native_valid) and int(missing.value_status) == Status.UNQUALIFIED
    np.testing.assert_array_equal(missing.values, np.zeros(9))
    roper = m.compute({}, 1.44, .2, .94, resonance='P11(1440)', coefficients=coeff, has=(False, False, False), alpha=.0073)
    assert bool(roper.native_valid)
    np.testing.assert_array_equal(roper.values, [.001, 0., 0., 0., 0., 0., 0., 0., 0.])


def test_missing_input_and_static_selectors_remain_distinct():
    absent = m.compute({}, 1.91, .2, .94, resonance='P31(1910)', alpha=.0073)
    invalid = m.compute({}, 1.91, jnp.nan, .94, resonance='P31(1910)', alpha=.0073)
    assert int(absent.value_status) == Status.UNQUALIFIED and not bool(absent.native_valid)
    assert int(invalid.value_status) == Status.INVALID_INPUT and np.isnan(invalid.values).all()
    with pytest.raises(TypeError):
        m.compute({}, 1.91, .2, .94, resonance='P31(1910)', alpha=.0073, apply_width_scale=1)

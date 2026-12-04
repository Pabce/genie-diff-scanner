import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import apfel_zm_coefficients as c


def test_distribution_relations_and_local_boundary_derivative():
    x = jnp.array([1e-5, .1, .7, .99])
    value = c.coefficients(x)
    np.testing.assert_allclose(value[:, 0]-value[:, 6], 2*c.Constants().cf*(1+x), rtol=4e-15)
    np.testing.assert_array_equal(value[:, 1], value[:, 7])
    np.testing.assert_array_equal(value[:, 2], value[:, 8])
    derivative = jax.vmap(jax.grad(lambda z: c.coefficients(z)[2]))(x)
    np.testing.assert_allclose(derivative, -value[:, 1], rtol=3e-15)


def test_domain_and_literal_zeta_are_explicit():
    assert np.isnan(c.coefficients(jnp.array([0., 1., -1., np.nan]))).all()
    assert c.Constants().zeta2 != np.pi**2/6
    f = lambda zeta: c.coefficients(.2, constants=c.Constants(zeta2=zeta))[2]
    np.testing.assert_allclose(jax.grad(f)(c.Constants().zeta2), -4*c.Constants().cf)

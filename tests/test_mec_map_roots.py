import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models.mec_map_roots import real_roots


def test_all_six_moving_roots_and_implicit_jacobian():
    positions=np.array([.07,.18,.34,.51,.68,.91]);coefficients=jnp.array(np.poly(positions)[::-1])
    def roots(c):return jnp.sort(real_roots(c,0.,1.).roots)
    result=real_roots(coefficients,0.,1.);assert result.regular
    np.testing.assert_allclose(roots(coefficients),positions,rtol=2e-10,atol=1e-12)
    direction=jnp.array([.00001,-.00002,.00003,.00002,.00001,-.00002,.00001])
    _,actual=jax.jvp(roots,(coefficients,),(direction,))
    for step in (1e-4,5e-5):
        fd=(roots(coefficients+step*direction)-roots(coefficients-step*direction))/(2*step)
        np.testing.assert_allclose(actual,fd,rtol=2e-5,atol=2e-7)


def test_lower_degree_and_moving_interval_placeholders_stay_finite():
    coefficients=jnp.array([-.3,1.,0.,0.,0.,0.,0.])
    result=jax.jit(real_roots)(coefficients,0.,1.);assert result.regular
    np.testing.assert_allclose(jnp.sort(result.roots),[0.,0.,0.,0.,0.,.3],atol=1e-14)
    derivative=jax.jacfwd(lambda c:real_roots(c,0.,1.).roots)(coefficients)
    assert np.isfinite(derivative).all()
    np.testing.assert_allclose(derivative[-1] if result.roots[-1] else derivative[0],-jnp.array([.3**i for i in range(7)]),atol=1e-12)


def test_endpoint_and_identically_zero_polynomials_reject_smooth_claim():
    assert not real_roots(jnp.array([0.,1.]),0.,1.).regular
    assert not real_roots(jnp.array([0.,0.,0.]),0.,1.).regular


def test_interior_multiple_root_cannot_disappear_as_complex_noise():
    for positions in ([.4,.4],[.2,.4,.4,.7],[.4,.4,.4]):
        assert not real_roots(jnp.array(np.poly(positions)[::-1]),0.,1.).regular


def test_nearly_lower_degree_polynomial_keeps_its_finite_root():
    c=jnp.array([-.3,1.,0.,0.,0.,0.,1e-40])
    result=real_roots(c,0.,1.);assert result.regular
    np.testing.assert_allclose(jnp.max(result.roots),.3,atol=1e-14)
    jac=jax.jacfwd(lambda c:jnp.max(real_roots(c,0.,1.).roots))(c)
    np.testing.assert_allclose(jac,-jnp.array([.3**i for i in range(7)]),atol=1e-12)

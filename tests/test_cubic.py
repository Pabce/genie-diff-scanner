import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.numerics.cubic import not_a_knot,evaluate


def test_nonuniform_cubic_polynomial_with_live_knots():
    x=jnp.array([-.3,0.,.15,.9,1.5,2.]);q=jnp.linspace(-.5,2.3,19)
    f=lambda t:2-3*t+4*t*t-2*t**3
    fn=jax.jit(lambda knots:evaluate(not_a_knot(knots,f(knots)),q))
    np.testing.assert_allclose(fn(x),f(q),rtol=2e-13,atol=1e-13)
    np.testing.assert_allclose(jax.jacfwd(fn)(x),0.,atol=2e-12)


def test_linear_values_and_bad_knots():
    x=jnp.array([0.,.2,.6,1.]);y=jnp.array([1.,3.,2.,4.]);q=.5
    fn=lambda v:evaluate(not_a_knot(x,v),q)
    v=jnp.array([.1,.2,-.3,.4])
    np.testing.assert_allclose(jax.jvp(fn,(y,),(v,))[1],fn(v),rtol=2e-13)
    assert jnp.isnan(evaluate(not_a_knot(jnp.array([0.,.2,.2,1.]),y),q))


def test_integer_knots_values_promote_without_truncating_system():
    x=jnp.array([0,1,3,6]);y=jnp.array([2,1,4,2]);q=jnp.array([.2,1.5,2.5,5.5])
    expected=evaluate(not_a_knot(x.astype(float),y.astype(float)),q)
    np.testing.assert_allclose(jax.jit(lambda xx,yy:evaluate(not_a_knot(xx,yy),q))(x,y),expected,rtol=2e-14)

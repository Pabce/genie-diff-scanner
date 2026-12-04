"""Independent analytic and status checks for explicit PDF continuation."""
import jax
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.assets import lhagrid as lh, lhapdf_continuation as continuation

jax.config.update('jax_enable_x64',True)


def constant_grid(values, positivity=0):
    x=jnp.array([.01,.03,.1,1.]); q=jnp.array([1.,2.,5.,10.])
    grid=lh.Grid(x,q,jnp.arange(1,len(values)+1),jnp.broadcast_to(jnp.array(values),(4,4,len(values))),jnp.array(positivity))
    return lh.prepare(grid)


def test_constant_pdf_continuation_and_q_zero_tangent():
    grid=constant_grid([2.,-.5,1e-6])
    np.testing.assert_allclose(continuation.evaluate(grid,1e-6,100.),[2.,-.5,1e-6],rtol=1e-14)
    r=.4
    expected=np.array([2.,-.5,1e-6])*r**np.array([1-r,1-r,1.])
    np.testing.assert_allclose(continuation.evaluate(grid,.1,r),expected,rtol=1e-14)
    value,tangent=jax.jvp(lambda q:continuation.evaluate(grid,.1,q),(jnp.array(0.),),(jnp.array(1.),))
    np.testing.assert_array_equal(value,0.)
    np.testing.assert_allclose(tangent,[2.,-.5,1e-6],rtol=1e-14)


def test_positivity_follows_raw_continuation_and_invalidity():
    grid=constant_grid([-2.,.2],positivity=2)
    np.testing.assert_allclose(continuation.evaluate(grid,1e-6,100.),[1e-10,.2],rtol=1e-14)
    for x,q in [(-.1,1.),(.1,-1.),(1.1,1.),(np.nan,1.)]:
        assert np.isnan(np.asarray(continuation.evaluate(grid,x,q))).all()
        assert np.isnan(continuation.xfx_q2(grid,999,x,q))
    assert continuation.xfx_q2(grid,999,0.,0.)==0.
    assert np.isnan(continuation.xfx_q2(grid,1,0.,1.))


def test_extrapolation_threshold_is_not_smoothed():
    # Construct exactly linear log-x data below the native 1e-3 switch;
    # logarithmic-positive continuation would have a different answer.
    grid=constant_grid([1.])
    values=jnp.broadcast_to((.0005+.0001*jnp.log(grid.x/.01))[:,None,None],(4,4,1))
    grid=lh.prepare(lh.Grid(grid.x,grid.q2,grid.flavors,values,jnp.array(0)))
    x=.003
    expected=.0005+.0001*np.log(x/.01)
    np.testing.assert_allclose(continuation.evaluate(grid,x,3.),[expected],rtol=2e-14)
    derivative=jax.grad(lambda logx:continuation.evaluate(grid,jnp.exp(logx),3.)[0])(jnp.log(x))
    np.testing.assert_allclose(derivative,.0001,rtol=2e-14)


def test_native_vector_bypasses_scalar_positivity():
    grid=constant_grid([-2.,.2],positivity=2)
    raw=continuation.evaluate_raw(grid,1e-6,100.)
    np.testing.assert_allclose(raw,[-2.,.2],rtol=1e-14)
    vector=continuation.all_pdfs(grid,1e-6,100.)
    expected=np.zeros(13);expected[7:9]=[-2.,.2]
    np.testing.assert_allclose(vector,expected,rtol=1e-14)
    assert continuation.xfx_q2(grid,1,1e-6,100.)==1e-10
    assert np.isnan(continuation.all_pdfs(grid,0.,1.)).all()

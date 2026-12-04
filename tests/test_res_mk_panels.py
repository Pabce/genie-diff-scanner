"""Analytic integrals independent of MK dynamics at artificial-knot crossings."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models.res_mk_panels import continuous_panels


def integrate(fn,edges):
    nodes,weights=np.polynomial.legendre.leggauss(3)
    def panel(pair):
        a,b=pair
        return jax.lax.cond(b>a,lambda:(b-a)/2*jnp.dot(jnp.asarray(weights),fn(a+(b-a)*jnp.asarray((nodes+1)/2))),lambda:jnp.asarray(0.))
    return jnp.sum(jax.lax.map(panel,(edges[:-1],edges[1:])))


def check(fn,point,value,derivative):
    x=jnp.asarray(point);observed,jvp=jax.jit(lambda z:jax.jvp(fn,(z,),(jnp.asarray(1.),)))(x)
    _,pull=jax.vjp(fn,x);vjp=pull(jnp.asarray(1.))[0]
    np.testing.assert_allclose([observed,jvp,vjp],[value,derivative,derivative],rtol=2e-13,atol=2e-14)


def test_moving_endpoint_crosses_fixed_artificial_knot_exactly():
    fn=lambda upper:integrate(lambda x:x*x,continuous_panels(.2,upper,jnp.array([]),jnp.array([1.3])))
    for upper in (1.2,1.3,1.4):check(fn,upper,(upper**3-.2**3)/3,upper**2)


def test_live_continuous_piecewise_boundary_crosses_fixed_artificial_knot():
    def fn(cut):
        edges=continuous_panels(.2,2.,jnp.array([cut]),jnp.array([1.3]))
        return integrate(lambda x:1+jnp.maximum(x-cut,0.)**2,edges)
    for cut in (1.2,1.3,1.4):check(fn,cut,1.8+(2-cut)**3/3,-(2-cut)**2)


def test_unique_live_jump_keeps_flux_when_an_artificial_knot_coincides():
    def fn(cut):
        edges=continuous_panels(.2,2.,jnp.array([cut]),jnp.array([1.3]))
        return integrate(lambda x:jnp.where(x<cut,x*x,2*x*x),edges)
    for cut in (1.2,1.3,1.4):check(fn,cut,(2*2**3-cut**3-.2**3)/3,-cut**2)

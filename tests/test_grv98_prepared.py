"""Prepared native triangles retain cells, tie rules and live derivatives."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.assets.grv98 import evaluate,prepare
from test_res_dis import grid


def test_native_planes_match_values_coordinate_and_vertex_derivatives():
    g=grid();a=jnp.asarray(np.random.default_rng(91).uniform(.1,3.,g.coefficients.shape))
    g=g._replace(coefficients=a);prepared=prepare(g)
    pts=[]
    for i in range(len(g.x)-1):
        for j in range(len(g.q2)-1):
            for u,v in ((.2,.7),(.8,.4),(.4,.4),(.25,.75),(0.,0.),(1.,1.)):
                pts.append([float(g.x[i])**(1-u)*float(g.x[i+1])**u,
                            float(g.q2[j])**(1-v)*float(g.q2[j+1])**v])
    pts+= [[1e-6,.1],[.23,.8],[.23,.80001],[.23,5.],[1.,1.2],[1.1,1.2]]
    pts=jnp.asarray(pts)
    fn=lambda gg:jax.jit(jax.vmap(jax.value_and_grad(lambda pt:jnp.dot(evaluate(gg,*pt),jnp.arange(1.,7.)))))(pts)
    for actual,expected in zip(fn(prepared),fn(g)):
        np.testing.assert_allclose(actual,expected,rtol=5e-13,atol=5e-12)
    # Preparing is pure algebra, not an implicit stop-gradient of grid data.
    def objective(a,prepared):
        gg=g._replace(coefficients=a);gg=prepare(gg) if prepared else gg
        return jnp.sum(jax.vmap(lambda pt:evaluate(gg,*pt))(pts))
    np.testing.assert_allclose(jax.grad(objective)(a,True),jax.grad(objective)(a,False),rtol=3e-13,atol=1e-13)

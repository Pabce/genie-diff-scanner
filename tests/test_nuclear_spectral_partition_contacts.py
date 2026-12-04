"""Response-independent marginal moments remain smooth at artificial splits."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import nuclear_spectral as spectral


def grid():
    return spectral.Grid(jnp.array([.01,.2,.47,.8]),jnp.array([.003,.11,.3]),
        jnp.array([[1.,2.,.5],[4.,2.,1.],[.6,1.7,2.],[.2,.5,.7]]),
        jnp.array([[True,False],[False,True],[True,True]]))


@pytest.mark.parametrize('point',[.2,.47,.257])
def test_grid_knot_and_coalesced_split_tangents_cancel(point):
    def moments(boundaries):
        result=spectral.marginal_rule(grid(),order=4,boundaries=boundaries)
        return jnp.stack([jnp.dot(result.weights,result.nodes**k) for k in range(4)])
    # The middle interval vanishes, with independently moving endpoints.
    x=jnp.array([point,point])
    value=jax.jit(moments)(x)
    forward=jax.jit(jax.jacfwd(moments))(x)
    reverse=jax.jit(jax.jacrev(moments))(x)
    assert bool(jnp.all(jnp.isfinite(value)))
    np.testing.assert_allclose(forward,0.,atol=5e-14)
    np.testing.assert_allclose(reverse,0.,atol=5e-14)
    for direction in (jnp.array([1.,0.]),jnp.array([0.,1.]),jnp.array([1.,-1.])):
        h=1e-5
        finite=(moments(x+h*direction)-moments(x-h*direction))/(2*h)
        np.testing.assert_allclose(finite,0.,atol=5e-10)

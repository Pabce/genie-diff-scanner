"""Exact marginal pieces preserve mass, moments and moving-contact tangents."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import nuclear_spectral as spectral
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre


def grid():
    return spectral.Grid(jnp.array([.01,.2,.47,.8]),jnp.array([.003,.11,.3]),
        jnp.array([[1.,2.,.5],[4.,2.,1.],[.6,1.7,2.],[.2,.5,.7]]),
        jnp.array([[True,False],[False,True],[True,True]]))


@pytest.mark.parametrize('coordinate',['momentum','removal'])
def test_piece_moments_equal_exact_joint_including_empty_pieces(coordinate):
    data=grid()
    joints=spectral.joint_rule(data,gauss_legendre(5))
    values=joints.momentum if coordinate=='momentum' else joints.removal
    expected=jnp.stack([jnp.dot(joints.weights,values**k) for k in range(6)])
    boundaries=jnp.array([-.1,.031,.031,.193,.211,.399,1.2])
    result=jax.jit(lambda:spectral.marginal_rule(data,coordinate=coordinate,order=3,
        boundaries=boundaries))()
    assert bool(result.valid)
    assert bool(jnp.all(result.weights>=0))
    actual=jnp.stack([jnp.dot(result.weights,result.nodes**k) for k in range(6)])
    np.testing.assert_allclose(actual,expected,rtol=3e-13,atol=3e-15)
    np.testing.assert_allclose(result.normalization,joints.normalization,rtol=3e-14)


def test_moving_partition_cancels_for_smooth_moments_and_tracks_contact():
    def evaluate(boundary):
        result=spectral.marginal_rule(grid(),order=4,boundaries=jnp.array([boundary]))
        smooth=jnp.dot(result.weights,result.nodes**3)
        contact=jnp.dot(result.weights,jnp.maximum(result.nodes-boundary,0.)**2)
        return jnp.stack((smooth,contact))
    point=.257
    forward=jax.jit(jax.jacfwd(evaluate))(point)
    reverse=jax.jit(jax.jacrev(evaluate))(point)
    np.testing.assert_allclose(forward,reverse,rtol=2e-12,atol=5e-15)
    np.testing.assert_allclose(forward[0],0.,atol=2e-14)
    for step in (1e-4,3e-5):
        finite=(evaluate(point+step)-evaluate(point-step))/(2*step)
        np.testing.assert_allclose(forward[1],finite[1],rtol=5e-8,atol=1e-12)


def test_invalid_source_is_not_rescued_by_empty_pieces():
    data=grid()._replace(density=jnp.zeros((4,3)))
    result=spectral.marginal_rule(data,order=3,boundaries=jnp.array([.01,.01,.8]))
    assert not bool(result.valid)
    assert bool(jnp.all(jnp.isnan(result.weights)))

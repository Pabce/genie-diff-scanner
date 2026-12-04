import jax
import jax.numpy as jnp
import numpy as np

from genie_diff_scanner.models.elastic_quadratic_binding_contacts import momentum_joins, pauli_momentum_join


def test_quadratic_binding_two_contacts_and_implicit_derivatives():
    def contacts(controls):
        initial, floor = controls
        return momentum_joins(1.,.9,0.,.938,initial,10.,.9,floor)[0]

    point = jnp.array([.87,.15])
    roots = jax.jit(contacts)(point)
    a,b = roots[:2]
    assert 0.<a<.4<b<.9
    np.testing.assert_allclose(.97-roots[:2]**2/20.,jnp.hypot(.938,roots[:2]-.4),rtol=2e-15)
    assert jnp.all(roots[2:8]==0.)
    forward = jax.jacfwd(contacts)(point)
    reverse = jax.jacrev(contacts)(point)
    np.testing.assert_allclose(forward,reverse,rtol=1e-14,atol=1e-14)
    fprime = -roots[:2]/10. - (roots[:2]-.4)/jnp.hypot(.938,roots[:2]-.4)
    np.testing.assert_allclose(forward[:2,0],-1./fprime,rtol=5e-15)
    for step in (1e-5,2e-6):
        direction = jnp.array([.3,-.2])
        finite = (contacts(point+step*direction)-contacts(point-step*direction))/(2*step)
        np.testing.assert_allclose(forward@direction,finite,rtol=3e-8,atol=1e-10)


def test_quadratic_binding_pauli_opening():
    p = pauli_momentum_join(1.,.85,.938,.87,10.,.25)
    assert p>0.
    np.testing.assert_allclose(1.+.87-.85-p*p/20.,jnp.hypot(.938,.25),rtol=1e-15)
    assert pauli_momentum_join(1.,.99,.938,.87,10.,.25)==0.

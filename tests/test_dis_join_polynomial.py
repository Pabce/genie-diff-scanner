"""Preserve native spline values, live derivatives and right-sided knot ties."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import dis_join,dis_em,inelastic_common


@pytest.mark.parametrize('cut',[1.080135593,1.3,1.7,2.335267203,2.9])
def test_arithmetic_lookup_matches_search_at_all_knots_and_neighbors(cut):
    x=jnp.linspace(1.080135593,cut+.1,300)
    w=jnp.asarray(np.r_[np.asarray(x),np.nextafter(x,-np.inf),np.nextafter(x,np.inf),
                         np.linspace(float(x[0])-.1,float(x[-1])+.1,2003)])
    actual=jax.jit(jax.vmap(lambda w:dis_join.uniform_interval(x,w)))(w)
    expected=jnp.clip(jnp.searchsorted(x,w,side='right')-1,0,298)
    np.testing.assert_array_equal(actual,expected)


@pytest.mark.parametrize('neutron',[False,True])
def test_polynomial_preserves_values_and_all_live_join_derivatives(neutron):
    # Vary the cut, both species' multiplicity physics and normalization.
    def model(t,prepared):
        p=dis_em.Parameters(kno_alpha=(t[1],t[2]),kno_beta=(t[3],t[4]),
                            levy_c=(t[5],t[6]),mult2=(t[7],t[8]),mult3=(t[9],t[10]))
        c=inelastic_common.Common(wcut=t[0])
        s=(dis_join.build_polynomial if prepared else dis_join.build)(p,c,neutron)
        # Fixed query points exercise moving stored knot positions as well as
        # coefficients. Out-of-support and zero-neighbor linear cells included.
        w=jnp.linspace(1.06,2.44,113)
        return jax.vmap(lambda w:dis_join.evaluate(s,w))(w)
    t=jnp.array([2.31,.59,-.21,2.26,.92,.4,5.68,.015,.79,.95,.938])
    for derivative in (False,True):
        fn=(lambda prepared:jax.jit(jax.jacfwd(lambda t:model(t,prepared)))) if derivative else (lambda prepared:jax.jit(lambda t:model(t,prepared)))
        np.testing.assert_allclose(fn(True)(t),fn(False)(t),rtol=2e-11,atol=5e-12)


def test_query_derivative_at_native_knots_preserves_right_side():
    p=dis_em.Parameters();c=inelastic_common.Common()
    a=dis_join.build(p,c,False);b=dis_join.build_polynomial(p,c,False)
    points=a.x
    old=jax.jit(jax.vmap(jax.value_and_grad(lambda w:dis_join.evaluate(a,w))))(points)
    new=jax.jit(jax.vmap(jax.value_and_grad(lambda w:dis_join.evaluate(b,w))))(points)
    np.testing.assert_allclose(new,old,rtol=3e-11,atol=2e-12)

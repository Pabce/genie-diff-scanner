import math
import numpy as np
import pytest
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
from genie_diff_scanner.models import apfel_grid as g


def test_live_knots_and_derivatives():
    x=1.07e-6;t=g.prepare(x);r=g.construct(x,t)
    assert bool(r.valid) and bool(r.gradient_defined)
    values=np.asarray(r.subgrids[0]);n=t.intervals[0]
    expected=x**(1-np.arange(len(values))/n);expected[n]=1
    np.testing.assert_allclose(values,expected,rtol=3e-14)
    ad=np.asarray(jax.jacfwd(lambda z:g.construct(z,t).subgrids[0])(x))
    derivative=expected*(1-np.arange(len(values))/n)/x;derivative[n]=0
    np.testing.assert_allclose(ad,derivative,rtol=1e-12,atol=1e-10)


def test_topology_transition_rejected_and_tie_uncertified():
    x=1e-6;t=g.prepare(x*(1+5e-5));changed=g.construct(x*(1-5e-5),t)
    assert not bool(changed.valid)
    assert np.isnan(np.asarray(changed.joined)).all()
    nominal=g.construct(x,g.prepare(x))
    assert not bool(nominal.gradient_defined)
    for bad in (0,-1,.1,math.nan,math.inf):
        with pytest.raises(ValueError):g.prepare(bad)
        assert not bool(g.construct(bad,t).valid)


def test_partition_and_cardinal_interpolation():
    r=g.construct(1.07e-6,g.prepare(1.07e-6));t=g.prepare(1.07e-6)
    for grid,step,n,degree in zip(r.subgrids,r.steps,t.intervals,(3,5,5)):
        x=jnp.sqrt(grid[:n]*grid[1:n+1])
        weights=jax.vmap(lambda beta:g.weight(grid,step,degree,beta,x))(jnp.arange(n+1))
        # log-ratio rounding is amplified by the small logarithmic step.
        roundoff=16*np.finfo(float).eps*(degree+1)/float(step)
        np.testing.assert_allclose(np.sum(weights,axis=0)[:n-degree+1],1,rtol=0,atol=roundoff)
        card=jax.vmap(lambda beta:g.weight(grid,step,degree,beta,grid[:n+1]))(jnp.arange(n+1))
        np.testing.assert_allclose(card[:-1],np.eye(n+1)[:-1],rtol=0,atol=roundoff)
    n=len(r.joined)-6;x=jnp.sqrt(r.joined[:n]*r.joined[1:n+1])
    weights=jax.vmap(lambda beta:g.joined_weight(r.joined,5,beta,x))(jnp.arange(n+1))
    # Irregular transition stencils can contain large cancelling weights.
    condition=np.sum(abs(np.asarray(weights)),axis=0)
    min_log_spacing=float(jnp.min(jnp.diff(jnp.log(r.joined))))
    allowance=16*np.finfo(float).eps*6*condition/min_log_spacing
    assert np.all(abs(np.sum(weights,axis=0)[:n-4]-1)<=allowance[:n-4])


def test_invalid_interpolation_queries_and_literal_endpoint_deficit():
    t=g.prepare(1.07e-6);r=g.construct(1.07e-6,t);grid=r.subgrids[0];n=t.intervals[0]
    x=jnp.sqrt(grid[n-2:n]*grid[n-1:n+1])
    weights=jax.vmap(lambda beta:g.weight(grid,r.steps[0],3,beta,x))(jnp.arange(n+1))
    # The native sum omits extrapolated coefficients above x=1; no renormalization.
    np.testing.assert_allclose(np.sum(weights,axis=0),(.9375,1.25),rtol=0,atol=5e-13)
    assert np.isnan(g.weight(grid,r.steps[0],3,0,jnp.nan))
    assert np.isnan(g.weight(grid,r.steps[0],3,-1,.1))
    assert np.isnan(g.joined_weight(r.joined,5,999,.1))


def test_invalid_topology_cannot_become_zero_weight():
    t=g.prepare(1.07e-6);r=g.construct(0.,t)
    assert np.isnan(g.weight(r.subgrids[0],r.steps[0],3,0,.5))
    assert np.isnan(g.joined_weight(r.joined,5,0,.5))
    good=g.construct(1.07e-6,t)
    assert np.isnan(g.weight(good.subgrids[0],jnp.nan,3,0,2.))
    assert np.isnan(g.weight(good.subgrids[0],-1.,3,0,2.))


def test_forced_endpoint_anchor_matches_native_residuals():
    r=g.construct(1.07e-6,g.prepare(1.07e-6));grid=r.subgrids[1]
    actual=g.weight(grid,r.steps[1],5,45,grid[jnp.array([43,44,45])])
    # Unchanged APFEL observer; the forced unit endpoint and retained step
    # produce tiny nonzero native weights at the two preceding knots.
    np.testing.assert_allclose(actual,(-2.2537527399888863e-13,2.275957200481438e-13,1.),rtol=0,atol=1e-15)

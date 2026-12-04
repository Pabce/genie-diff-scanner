"""Analytic moving-boundary cancellation at duplicate quadrature cuts."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models.dis_integrals import _ordered_edges


def quadrature(c,*,kind):
    # Physical/control edges precede auxiliary fixed resolution cuts.
    edges=_ordered_edges(jnp.array([0.,2.,c,.8,.8,-1.,3.]).clip(0.,2.))
    lo,hi=edges[:-1,None],edges[1:,None]
    nodes,weights=np.polynomial.legendre.leggauss(4)
    x=lo+(hi-lo)*jnp.asarray((nodes+1)/2);w=(hi-lo)*jnp.asarray(weights/2)
    if kind=='constant':value=jnp.ones_like(x)
    elif kind=='continuous_kink':value=jnp.maximum(x,c)
    elif kind=='physical_jump':value=jnp.where(x<c,1.,2.)
    else:raise ValueError(kind)
    # Production discards zero panels; common tangents must make this safe.
    return jnp.sum(jnp.where(w!=0,w*value,0.))


@pytest.mark.parametrize('kind,expected,derivative',[
    ('constant',2.,0.),('continuous_kink',2.+.8**2/2,.8),('physical_jump',4.-.8,-1.)])
def test_exact_duplicate_cuts_preserve_value_and_shape_derivative(kind,expected,derivative):
    fn=lambda c:quadrature(c,kind=kind)
    assert float(jax.jit(fn)(.8))==pytest.approx(expected,abs=1e-14)
    assert float(jax.jit(jax.grad(fn))(.8))==pytest.approx(derivative,abs=1e-14)
    _,tangent=jax.jvp(fn,(.8,),(1.,))
    assert float(tangent)==pytest.approx(derivative,abs=1e-14)


def test_clipped_duplicate_edges_follow_live_real_bounds():
    def width(q):
        lo,hi=q
        cuts=jnp.concatenate((q,jnp.array([0.,.8,2.,3.])))
        edges=_ordered_edges(jnp.clip(cuts,lo,hi));width=edges[1:]-edges[:-1]
        return jnp.sum(jnp.where(width!=0,width,0.))
    q=jnp.array([.8,2.])
    assert float(width(q))==pytest.approx(1.2,abs=1e-15)
    np.testing.assert_allclose(jax.jit(jax.jacfwd(width))(q),[-1.,1.],rtol=0,atol=1e-15)

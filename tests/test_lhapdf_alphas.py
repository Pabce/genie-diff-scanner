import hashlib
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.assets import lhapdf_alphas as alpha


def table():
    return alpha.Table((alpha.Block(jnp.array([1., 2., 4.]), jnp.array([.8, .6, .4])),
                        alpha.Block(jnp.array([4., 8., 16.]), jnp.array([.5, .3, .1]))))


def test_threshold_and_native_extrapolation():
    g = table()
    q = jnp.array([np.nextafter(4., 0.), 4., np.nextafter(4., np.inf), 32.])
    np.testing.assert_allclose(alpha.evaluate(g, q), [.4, .5, .5, .1], rtol=2e-15)
    np.testing.assert_allclose(alpha.evaluate(g, .5), .8*(.5**(np.log(.6/.8)/np.log(2))))
    assert np.isnan(alpha.evaluate(g, 0.))
    assert np.isnan(alpha.evaluate(g, np.inf))


def test_coordinate_and_table_derivatives():
    g = table()
    fn = lambda z: alpha.evaluate(g, jnp.exp(z))
    np.testing.assert_allclose(jax.jit(jax.grad(fn))(jnp.log(6.)), -.2/np.log(2), rtol=3e-15)
    shifted = lambda offset: alpha.evaluate(alpha.Table(tuple(b._replace(values=b.values+offset) for b in g.blocks)), 6.)
    np.testing.assert_allclose(jax.grad(shifted)(0.), 1., rtol=2e-15)
    large = alpha.Table(tuple(b._replace(values=b.values*10) for b in g.blocks))
    assert alpha.evaluate(large, 1.) == np.finfo(float).max
    assert alpha.evaluate(large, 32.) == 1.


def test_hash_locked_loader_and_malformed_blocks(tmp_path):
    p = tmp_path/'set.info'
    p.write_text('AlphaS_Type: ipol\nAlphaS_Qs: [1,2,3,3,4,5]\nAlphaS_Vals: [.8,.7,.6,.5,.4,.3]\n')
    args = [(p, hashlib.sha256(p.read_bytes()).hexdigest())]
    assert len(alpha.load(args).blocks) == 2
    with pytest.raises(ValueError, match='hash'):
        alpha.load([(p, '0'*64)])
    p.write_text('AlphaS_Type: ipol\nAlphaS_Qs: [1,2,2,3,4]\nAlphaS_Vals: [.8,.7,.6,.5,.4]\n')
    with pytest.raises(ValueError, match='three'):
        alpha.load([(p, hashlib.sha256(p.read_bytes()).hexdigest())])

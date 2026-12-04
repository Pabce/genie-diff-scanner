import hashlib
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.assets import lhagrid as lh


def affine_grid(nq=4):
    x = jnp.array([.001, .01, .1, .3, 1.])
    q = jnp.array([1., 3., 20., 100.])[:nq]
    value = (4+2*jnp.log(x[:, None])-3*jnp.log(q[None, :]))[..., None]
    return lh.Grid(x, q, jnp.array([21]), value, jnp.array(0))


@pytest.mark.parametrize('nq', [2, 4])
def test_log_affine_value_and_coordinate_derivatives(nq):
    g = lh.prepare(affine_grid(nq))
    fn = lambda x, q: lh.xfx_q2(g, 21, x, q)
    x, q = .023, 2.3
    np.testing.assert_allclose(fn(x, q), 4+2*np.log(x)-3*np.log(q), atol=2e-14)
    np.testing.assert_allclose(jax.grad(fn, (0, 1))(x, q), [2/x, -3/q], rtol=2e-14)
    # Retain full one-sided derivative at exact supported outer endpoints.
    np.testing.assert_allclose(jax.grad(fn, (0, 1))(.001, 1.), [2000., -3.], rtol=2e-14)


def test_missing_flavor_alias_and_explicit_unsupported_domain():
    g = lh.prepare(affine_grid())
    assert lh.xfx_q2(g, 6, .1, 3.) == 0
    assert lh.xfx_q2(g, 0, .1, 3.) == lh.xfx_q2(g, 21, .1, 3.)
    assert np.isnan(lh.xfx_q2(g, 6, .0001, 3.))
    assert np.isnan(lh.xfx_q2(g, 21, .1, jnp.inf))
    positive = g._replace(force_positive=jnp.array(1))
    assert lh.xfx_q2(positive, 21, .001, 100.) == 0


def test_table_preparation_remains_live():
    grid = affine_grid()
    fn = lambda scale: lh.xfx_q2(lh.prepare(grid._replace(values=scale*grid.values)), 21, .037, 4.)
    np.testing.assert_allclose(jax.grad(fn)(1.), fn(1.), rtol=2e-14)


def test_reader_rejects_malformed_and_wrong_hash(tmp_path):
    path = tmp_path/'member.dat'
    content = 'PdfType: central\nFormat: lhagrid1\n---\n.001 .01 .1 1\n1 2\n21\n'+'1\n'*8+'---\n'
    path.write_text(content)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert lh.load(path, expected_sha256=digest, force_positive=0, interpolator='logcubic').values.shape == (4, 2, 1)
    with pytest.raises(ValueError, match='hash mismatch'):
        lh.load(path, expected_sha256='wrong', force_positive=0, interpolator='logcubic')
    path.write_text(content.replace('.001 .01 .1 1', '.001 .01 BAD 1'))
    with pytest.raises(ValueError):
        lh.load(path, expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), force_positive=0, interpolator='logcubic')
    path.write_text(content+'---\n')
    with pytest.raises(ValueError, match='single-subgrid'):
        lh.load(path, expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), force_positive=0, interpolator='logcubic')


@pytest.mark.parametrize('q_knots', ['1e200 2e200', '1e-200 2e-200'])
def test_reader_rejects_invalid_squared_q_knots(tmp_path, q_knots):
    path = tmp_path/'member.dat'
    path.write_text('Format: lhagrid1\n---\n.001 .01 .1 1\n'+q_knots+'\n21\n'+'1\n'*8+'---\n')
    with pytest.raises(ValueError, match='Squared Q knots'):
        lh.load(path, expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                force_positive=0, interpolator='logcubic')


def test_reader_requires_consistent_interpolation_metadata(tmp_path):
    path = tmp_path/'member.dat'
    path.write_text('Format: lhagrid1\nInterpolator: linear\n---\n.001 .01 .1 1\n1 2\n21\n'+'1\n'*8+'---\n')
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match='conflicts'):
        lh.load(path, expected_sha256=digest, force_positive=0, interpolator='logcubic')
    with pytest.raises(ValueError, match='resolved logcubic'):
        lh.load(path, expected_sha256=digest, force_positive=0, interpolator='linear')

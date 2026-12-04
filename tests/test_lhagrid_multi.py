import hashlib
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.assets import lhagrid, lhagrid_multi as multi


def fixture(tmp_path, qaxes=((1, 2, 3), (3, 5)), xaxes=None):
    xaxes = xaxes or [(0.1, 0.2, 0.5, 1)]*len(qaxes)
    sections = ['PdfType: central\nFormat: lhagrid1\n']
    for n, (xs, qs) in enumerate(zip(xaxes, qaxes)):
        rows = [' '.join(map(str, xs)), ' '.join(map(str, qs)), '1 21']
        for x in xs:
            for q in qs:
                value = 1+n*10+2*np.log(x)+3*np.log(q*q)
                rows.append(f'{value:.17g} {2*value:.17g}')
        sections.append('\n'.join(rows)+'\n')
    p = tmp_path/'grid.dat'
    p.write_text('---\n'.join(sections)+'---\n')
    return p, hashlib.sha256(p.read_bytes()).hexdigest()


def load(p, h, **kw):
    return multi.load(p, expected_sha256=h, force_positive=kw.get('force_positive', 0), interpolator='logcubic')


def test_threshold_selects_upper_with_independent_slopes(tmp_path):
    p, h = fixture(tmp_path)
    grid = multi.prepare(load(p, h))
    qs = np.array([np.nextafter(9., 0.), 9., np.nextafter(9., np.inf)])
    value = np.asarray(multi.xfx_q2(grid, 1, .3, qs))
    expected = 1+np.array([0, 10, 10])+2*np.log(.3)+3*np.log(qs)
    np.testing.assert_allclose(value, expected, rtol=2e-15, atol=2e-15)
    for q in (2., 7., 12.):
        fn = lambda v: multi.xfx_q2(grid, 1, jnp.exp(v[0]), jnp.exp(v[1]))
        np.testing.assert_allclose(jax.jit(jax.grad(fn))(jnp.log(jnp.array([.3, q]))), [2, 3], atol=2e-14)


def test_single_subgrid_is_identical(tmp_path):
    p, h = fixture(tmp_path, qaxes=((1, 2, 3),))
    grid = load(p, h)
    x, q2 = jnp.array([.1, .31, 1]), jnp.array([1., 3., 9.])
    np.testing.assert_array_equal(multi.evaluate(multi.prepare(grid), x, q2),
                                  lhagrid.evaluate(lhagrid.prepare(grid.blocks[0]), x, q2))


def test_invalid_domain_absent_flavor_and_live_table_ad(tmp_path):
    p, h = fixture(tmp_path)
    raw = load(p, h)
    grid = multi.prepare(raw)
    assert float(multi.xfx_q2(grid, 999, .3, 10.)) == 0
    assert float(multi.xfx_q2(grid, 0, .3, 10.)) == float(multi.xfx_q2(grid, 21, .3, 10.))
    assert np.isnan(multi.xfx_q2(grid, 999, .3, 26.))
    assert np.isnan(multi.xfx_q2(grid, 1, np.nan, 10.))
    def f(scale):
        changed = multi.Grid(tuple(b._replace(values=b.values*scale) for b in raw.blocks))
        return multi.xfx_q2(multi.prepare(changed), 1, .3, 10.)
    np.testing.assert_allclose(jax.grad(f)(1.), f(1.), rtol=2e-15)


@pytest.mark.parametrize('qaxes', [((1, 2, 3), (4, 5)), ((1, 2, 3), (2, 5)), ((1, 2, 3), (3, 3)), ((1, 2, 3), (3, 1e200))])
def test_bad_q_blocks_rejected(tmp_path, qaxes):
    p, h = fixture(tmp_path, qaxes=qaxes)
    with pytest.raises(ValueError):
        load(p, h)


def test_incompatible_x_and_hash_rejected(tmp_path):
    p, h = fixture(tmp_path, xaxes=[(.1, .2, .5, 1), (.1, .21, .5, 1)])
    with pytest.raises(ValueError):
        load(p, h)
    with pytest.raises(ValueError, match='hash'):
        load(p, '0'*64)

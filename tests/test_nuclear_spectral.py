import json
from pathlib import Path
from genie_diff_scanner.genie_paths import genie_data_root
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import nuclear_general as n,nuclear_spectral as s
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
ROOT=Path(__file__).resolve().parents[1]
EVIDENCE=ROOT/'audit/full-port-execution-2026-10-31/nuclear-spectral/qualification-v1'
ASSETS=genie_data_root()/'evgen/nucl/spectral_functions'


def test_triangle_rule_is_positive_normalized_and_keeps_correlation():
 grid=s.Grid(jnp.array([0.,1.]),jnp.array([0.,1.]),jnp.array([[1.,2.],[3.,9.]]),jnp.array([[True]]))
 rule=s.joint_rule(grid,gauss_legendre(3));m=s.moments(grid,gauss_legendre(3))
 assert bool(rule.valid) and float(jnp.min(rule.weights))>0
 assert float(jnp.sum(rule.weights))==pytest.approx(1,abs=1e-14)
 assert abs(float(m[5]-m[1]*m[2]))>1e-4
 np.testing.assert_allclose(m,s.moments(grid,gauss_legendre(5)),rtol=1e-14)
 assert float(s.probability(grid,-.1,.5))==0
 assert np.isnan(s.probability(grid,np.nan,.5))


def test_native_triangular_profile_does_not_become_bilinear():
 grid=s.Grid(jnp.array([0.,1.]),jnp.array([0.,1.]),jnp.array([[1.,2.],[3.,9.]]),jnp.array([[True]]))
 alternate=grid._replace(diagonals=jnp.array([[False]]))
 assert float(s.probability(grid,.5,.5))==5.
 assert float(s.probability(alternate,.5,.5))==2.5


@pytest.mark.parametrize('a,z,name',[(12,6,'12c'),(56,26,'56fe')])
def test_strict_external_native_asset_and_complete_cell_fixture(a,z,name):
 path=ASSETS/f'benhar-sf-{name}.data'
 if not path.exists():pytest.skip('Native external spectral asset unavailable')
 grid=s.load(path,EVIDENCE/f'topology-{a}.json',n.Target(a,z))
 native=json.loads((EVIDENCE/f'{a}.json').read_text());points=np.array(native['points'])
 np.testing.assert_allclose(jax.jit(s.probability)(grid,points[:,0],points[:,1]),points[:,2],rtol=5e-12,atol=1e-22)
 m=np.array(s.moments(grid,gauss_legendre(3)));raw=np.array(native['raw_moments'])
 np.testing.assert_allclose(m,raw/raw[0],rtol=2e-12,atol=1e-14)
 assert float(jnp.max(grid.density))<native['envelope_ceiling']
 with pytest.raises(NotImplementedError):s.load(path,EVIDENCE/f'topology-{a}.json',n.Target(16,8))


def test_wrong_external_asset_fails_closed(tmp_path):
 bogus=tmp_path/'shape.data';bogus.write_text('1 2 3\n')
 with pytest.raises(ValueError,match='asset hash'):
  s.load(bogus,bogus,n.Target(12,6))


def test_coordinate_gradient_inside_native_triangle():
 grid=s.Grid(jnp.array([0.,1.]),jnp.array([0.,1.]),jnp.array([[1.,2.],[3.,9.]]),jnp.array([[True]]))
 gradient=jax.grad(lambda x:s.probability(grid,x[0],x[1]))(jnp.array([.7,.2]))
 np.testing.assert_allclose(gradient,[2.,6.],rtol=1e-15)

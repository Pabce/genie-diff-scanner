from pathlib import Path
from genie_diff_scanner.genie_paths import genie_data_root
import json
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import nuclear_general as n,nuclear_spectral1d as s
from genie_diff_scanner.numerics import cubic
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
ROOT=Path(__file__).resolve().parents[1]
DATA=genie_data_root()/'evgen/nucl/spectral_functions'
PROFILE='native_public_probability'

def synthetic():
 x=jnp.array([.01,.03,.05,.07]);y=jnp.array([1.,2.,1.,0.]);a=s.NativeSpline(cubic.not_a_knot(x,y),y)
 return s.Assets(a,s.NativeSpline(cubic.not_a_knot(x,jnp.array([.01,.02,.03,.04])),jnp.array([.01,.02,.03,.04])) )

def test_native_wrapper_right_zero_ramp_and_exact_knot_contract():
 a=synthetic().momentum
 # Native wrapper's right-zero branch is discontinuous at the left endpoint.
 assert float(s.spline_value(a,.05))==pytest.approx(1.)
 assert float(s.spline_value(a,.055))==pytest.approx(.25)
 assert float(s.spline_value(a,.07))==0.
 assert float(s.spline_value(a,.071))==0.
 assert float(s.spline_value(a,0.))==0.
 assert np.isnan(s.spline_value(a,np.nan))
 np.testing.assert_allclose(jax.jit(s.spline_value)(a,jnp.array([.05,.055,.07])),[1.,.25,0.],atol=1e-15)

def test_explicit_measure_profile_and_live_moving_normalization():
 a=synthetic();p=s.Parameters(.045,.0317);spec=s.Spec(True,False)
 with pytest.raises(NotImplementedError,match='envelope'):
  s.public_shape_rule(a,p,spec,gauss_legendre(5),measure_profile='native_generated_state')
 state=s.public_shape_rule(a,p,spec,gauss_legendre(5),measure_profile=PROFILE)
 assert bool(state.valid) and float(jnp.sum(state.weights))==pytest.approx(1.,abs=1e-14)
 f=lambda cutoff:s.public_shape_moments(a,p._replace(cutoff=cutoff),spec,gauss_legendre(5),measure_profile=PROFILE)
 jac=jax.jacfwd(f)(p.cutoff);fd=(f(p.cutoff+1e-6)-f(p.cutoff-1e-6))/2e-6
 np.testing.assert_allclose(jac,fd,rtol=2e-7,atol=1e-10)
 assert abs(float(jac[1]))>.1

@pytest.mark.parametrize('cut,rem',[(False,False),(False,True),(True,False),(True,True)])
def test_active_invalid_and_inactive_controls(cut,rem):
 a=synthetic();spec=s.Spec(cut,rem);p=s.Parameters(.045,.0317)
 badcut=p._replace(cutoff=np.inf);badrem=p._replace(removal=np.inf)
 assert bool(np.isnan(s.probability(a,badcut,.04,spec)))==cut
 assert bool(np.isnan(s.removal_energy(a,badrem,.04,spec)))==rem
 assert np.isnan(s.probability(a,p,np.nan,spec))
 assert np.isnan(s.removal_energy(a,p,np.nan,spec))
 assert not bool(s.public_shape_rule(a,p._replace(cutoff=.001),s.Spec(True,rem),gauss_legendre(5),measure_profile=PROFILE).valid)

def test_resolved_first_isotope_by_z_and_derivative_boundaries():
 cfg={'RFG-MomentumCutOff':.045,'UseRFGMomentumCutoff':True,'UseRFGRemovalE':True,'RFG-NucRemovalE@Pdg=1000060120':.03,'RFG-NucRemovalE@Pdg=1000060130':.04,'RFG-NucRemovalE@Pdg=1000060050':.09}
 p,spec,keys=s.resolve(cfg,n.Target(13,6));assert float(p.removal)==.03 and keys['removal'].endswith('1000060120')
 with pytest.raises(ValueError,match='boundary'):s.derivative_domain(synthetic(),p._replace(cutoff=.05),spec,('cutoff',))
 with pytest.raises(ValueError,match='clamp'):s.derivative_domain(synthetic(),p._replace(removal=0.),spec,('removal',))
 with pytest.raises(NotImplementedError):s.derivative_domain(synthetic(),p,spec,('unknown',))

@pytest.mark.parametrize('a,z,name',[(12,6,'12c'),(56,26,'56fe')])
def test_native_public_shape_and_sampler_disposition(a,z,name):
 paths=[DATA/f'benhar-sf1d{v}-{name}.data' for v in ('k','w')]
 if not all(p.exists() for p in paths):pytest.skip('External native assets unavailable')
 assets=s.load(*paths,n.Target(a,z));fixture=ROOT/f'audit/full-port-execution-2026-10-31/nuclear-spectral1d/qualification-v1/{a}-c0-r0.json';raw=json.loads(fixture.read_text());points=np.array(raw['points']);p=s.Parameters(.6537,.0317);spec=s.Spec(False,False)
 np.testing.assert_allclose(s.probability(assets,p,points[:,0],spec),points[:,1],atol=2e-12)
 native=np.array(raw['raw_moments'][:6]);np.testing.assert_allclose(s.public_shape_moments(assets,p,spec,gauss_legendre(5),measure_profile=PROFILE),native/native[0],rtol=2e-10,atol=2e-13)
 assert raw['dense_max']>raw['ceiling']
 assert raw['raw_moments'][6]<raw['raw_moments'][0]
 assert np.array_equal(np.array(s.load(*paths,n.Target(a+1,z)).momentum.values),np.array(assets.momentum.values))

def test_strict_external_hash_and_unsupported_target(tmp_path):
 p=tmp_path/'bad.data';p.write_text('0 1\n')
 with pytest.raises(ValueError,match='hash'):s.load(p,p,n.Target(12,6))
 with pytest.raises(NotImplementedError,match='Z=6'):s.load(p,p,n.Target(16,8))

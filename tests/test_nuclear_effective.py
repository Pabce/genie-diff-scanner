import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import nuclear_general as n,nuclear_effective as e

P=e.Parameters(1.0005,.65037,2.12,.7366,12.94,10.62,197.,9.94,4.36e-5,.0125,.808,1.18)
SPEC=e.Spec(n.HistogramSpec.at(P.pmax),True,True)


def test_native_finite_histogram_normalization_and_scaling_null_direction():
 h=jax.jit(lambda p:e.histogram(p,SPEC))(P)
 assert bool(h.valid);assert float(jnp.sum(h.masses))==pytest.approx(1.,abs=1e-14)
 f=lambda scale:e.histogram(P._replace(c1=P.c1*scale,c2=P.c2*scale,c3=P.c3*scale),SPEC).masses
 np.testing.assert_allclose(f(1.7),h.masses,rtol=3e-15,atol=1e-18)
 assert float(jnp.max(jnp.abs(jax.jacfwd(f)(1.))))<1e-15


def test_zero_momentum_beta_derivative_is_finite():
 derivative=jax.jacfwd(lambda beta:e.histogram(P._replace(beta=beta),SPEC).masses)(P.beta)
 assert np.all(np.isfinite(derivative));assert derivative[0]==0


def test_channel_native_fallbacks_and_te_activity():
 np.testing.assert_allclose(e.channel_weights(P,SPEC),[.808/1.18,1-.808/1.18])
 no_te=e.Spec(SPEC.histogram,False)
 assert float(jax.grad(lambda m:e.channel_weights(P._replace(transverse_modifier=m),no_te)[0])(1.18))==0
 np.testing.assert_allclose(e.channel_weights(P._replace(fraction_1p1h=-.1),SPEC),[1/1.18,1-1/1.18])
 np.testing.assert_allclose(e.channel_weights(P._replace(transverse_modifier=.5),SPEC),[1,0])
 assert float(e.binding_energy(P._replace(binding=-.01)))==0
 assert np.all(np.isnan(e.channel_weights(P._replace(fraction_1p1h=np.inf),SPEC)))


def test_exact_isotope_complete_shape_and_ordered_range_precedence():
 target=n.Target(12,6);reg={k+'@LowA=8;HighA=16':getattr(P,k) for k in e.SHAPE_KEYS}
 reg.update({'bs@Pdg=1000060120':3.,'BindingEnergy@LowA=5;HighA=20':.04,'BindingEnergy@LowA=8;HighA=16':.02})
 p,keys=e.resolve(reg,target);assert p.bs==P.bs and p.binding==.04
 assert keys['bs']=='bs@LowA=8;HighA=16'
 reg.update({k+'@Pdg=1000060120':getattr(P,k)*1.1 for k in e.SHAPE_KEYS})
 p,keys=e.resolve(reg,target);assert p.bs==pytest.approx(P.bs*1.1)
 assert keys['bs']=='bs@Pdg=1000060120'
 with pytest.raises(NotImplementedError):e.resolve({},target)


def test_derivative_boundaries_explicit():
 assert e.derivative_domain(P,SPEC,P._fields)
 with pytest.raises(ValueError,match='integer'):
  e.derivative_domain(P._replace(pmax=1.),SPEC,['pmax'])
 with pytest.raises(ValueError,match='fallback'):
  e.derivative_domain(P._replace(binding=0),SPEC,['binding'])
 with pytest.raises(ValueError,match='Saturated'):
  e.derivative_domain(P._replace(transverse_modifier=P.fraction_1p1h),SPEC,['transverse_modifier'])


def test_native_qualified_bin_and_channel_fixture():
 import json
 from pathlib import Path
 path=Path(__file__).resolve().parents[1]/'audit/full-port-execution-2026-10-31/nuclear-effective/qualification-v3/derivative-base.json'
 raw=json.loads(path.read_text());reg={k:v['value'] for k,v in raw['registry'].items()}
 p,_=e.resolve(reg,n.Target(12,6));spec=e.Spec(n.HistogramSpec.at(p.pmax),True)
 np.testing.assert_allclose(e.histogram(p,spec).masses,raw['probabilities'],rtol=2e-13,atol=1e-16)
 assert float(e.binding_energy(p))==raw['binding']


def test_binding_energy_component_axis_and_differentiation():
 momentum=jnp.array([.1,.2,.3]);masses=(.939,.938,11.17,1.876)
 value=e.initial_energies(P,momentum,*masses)
 assert value.shape==(3,2)
 derivative=jax.jacfwd(lambda w:e.initial_energies(P._replace(binding=w),momentum,*masses))(P.binding)
 np.testing.assert_allclose(derivative,np.tile([-1.,-2.],(3,1)))
 forced=e.initial_energies(P,momentum,*masses,force_momentum_dependent=True)
 np.testing.assert_array_equal(forced[:,0],forced[:,1])


def test_native_rounded_endpoint_under_jit():
 import json
 from pathlib import Path
 path=Path(__file__).resolve().parents[1]/'audit/full-port-execution-2026-10-31/nuclear-effective/qualification-v3/rounded-endpoint.json'
 raw=json.loads(path.read_text());p,_=e.resolve({k:v['value'] for k,v in raw['registry'].items()},n.Target(12,6));spec=e.Spec(n.HistogramSpec.at(p.pmax),True)
 actual=jax.jit(lambda p:e.histogram(p,spec).masses)(p)
 assert raw['probabilities'][-1]>0
 np.testing.assert_allclose(actual,raw['probabilities'],rtol=2e-13,atol=2e-17)


def test_invalid_histograms_and_native_binding_fixture():
 import json
 from pathlib import Path
 for p in (P._replace(beta=-1.),P._replace(c1=0.,c2=0.,c3=0.),P._replace(alpha=np.inf)):
  h=e.histogram(p,SPEC);assert not bool(h.valid) and np.all(np.isnan(h.masses))
 path=Path(__file__).resolve().parents[1]/'audit/full-port-execution-2026-10-31/nuclear-effective/binding-v3/0-1-0-0.0125.json'
 raw=json.loads(path.read_text());samples=np.array(raw['samples'])
 np.testing.assert_allclose(e.initial_energies(P,samples[:,0],*raw['masses'])[:,1],samples[:,1],rtol=2e-15)

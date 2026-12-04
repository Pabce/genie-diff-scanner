"""Focused point-domain and native-formula checks for current-state diffraction."""
from pathlib import Path
import json
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.core.contracts import Status
from genie_diff_scanner.models import diffractive_rein as m
from genie_diff_scanner.models.inelastic_phase_space import Constants as PhaseConstants
ROOT=Path(__file__).resolve().parents[1]

@pytest.fixture
def fixture():
 h=json.loads((ROOT/'audit/full-port-execution-2026-10-31/diffractive/points-v1/fixture.json').read_text())['header']
 p={k:jnp.asarray(h['registry'][k]['value'],dtype=jnp.float64) for k in m.PARAMETER_KEYS[:2]};p['phase::DFR-t-max']=jnp.asarray(h['phase_registry']['DFR-t-max']['value'],dtype=jnp.float64)
 table=m.PionTable(**{k:jnp.asarray(v,dtype=jnp.float64) for k,v in h['table'].items()});c=m.Constants(**h['constants']);pc=PhaseConstants(**h['phase_constants'])
 return p,dict(mass=c.proton_mass,lepton_mass=.1056583745,current='CC',table=table,constants=c,phase_constants=pc)


def test_native_interior_and_exact_beta_partial(fixture):
 p,o=fixture
 fn=jax.jit(lambda pp:m.density(pp,3.,.05,.5,.1,**o).value)
 value=fn(p)
 np.testing.assert_allclose(value,2.2371004633884796e-11,rtol=3e-12)
 d=jax.grad(fn)(p)
 np.testing.assert_allclose(d['DFR-Beta'],-.1*value,rtol=3e-14)
 assert d['phase::DFR-t-max']==0


def test_missing_and_malformed_inputs_are_not_threshold_zeros(fixture):
 p,o=fixture
 assert m.density(p,0.,.1,.4,.1,**(o|{'table':None})).value_status==Status.MISSING_ASSET
 for key in p:
  result=m.density(p|{key:jnp.nan},0.,.1,.4,.1,**o)
  assert result.value_status==Status.INVALID_INPUT and jnp.isnan(result.value)
 with pytest.raises(ValueError):m.density({},3.,.1,.4,.1,**o)
 with pytest.raises(NotImplementedError):m.density(p,3.,.1,.4,.1,**(o|{'current':'EM'}))


def test_open_zero_has_finite_zero_jvp_even_for_unused_large_slope(fixture):
 p,o=fixture;p=p|{'DFR-Beta':jnp.asarray(-1e12)}
 fn=jax.jit(lambda pp:m.density(pp,0.,.1,.4,.1,**o).value)
 assert fn(p)==0
 assert all(float(v)==0 for v in jax.grad(fn)(p).values())


def test_pion_squared_energy_compatibility_is_explicit(fixture):
 _,o=fixture;c=o['constants'];table=o['table']
 for current in ('CC','NC'):
  np.testing.assert_allclose(m.pion_total(.5,table,c,current=current),m.pion_total(-.5,table,c,current=current),rtol=0,atol=0)
  assert m.pion_total(0.,table,c,current=current)==0


def test_phase_cap_endpoint_status_and_open_zero(fixture):
 p,o=fixture
 result=m.density(p,3.,.05,.5,p['phase::DFR-t-max'],**o)
 assert result.value_status==Status.OK and result.gradient_status==Status.UNDEFINED_DERIVATIVE
 assert m.density(p,3.,.05,.5,1.,**o).value_status==Status.PHYSICAL_ZERO


def test_offshell_context_is_rejected(fixture):
 p,o=fixture
 assert m.density(p,3.,.05,.5,.1,**(o|{'mass':.83})).value_status==Status.INVALID_INPUT

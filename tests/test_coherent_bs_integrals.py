"""Live outer BS support/measure; native physics comparisons are separate."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.core.contracts import Status
from genie_diff_scanner.models import coherent_bs as point,coherent_bs_integrals as m

ROOT=Path(__file__).resolve().parents[1]
def fixture():
 data=json.loads((ROOT/'src/genie_diff_scanner/assets/coherent_bs_pion_inputs.json').read_text())
 raw=json.loads((ROOT/'audit/full-port-execution-2026-10-31/coherent-bs/points-v1/response-0.json').read_text());h=raw['header']
 p={k:jnp.asarray(h['registry'][k]['value'],dtype=jnp.float64) for k in point.PARAMETER_KEYS};p['integrator::COH-Q2-max']=jnp.asarray(h['integrator_registry']['COH-Q2-max']['value'],dtype=jnp.float64)
 c=point.Constants(**h['constants']);fit=point.PionNucleonFit(**{k:jnp.asarray(v,dtype=jnp.float64) for k,v in data['fit'].items()});table=point.PionNucleusTable(**{k:jnp.asarray(v,dtype=jnp.float64) for k,v in data['nucleus_table'].items()})
 return p,dict(mass_number=12,target_mass=raw['metadata'][0]['target_mass'],lepton_mass=.1056583755,current='CC',use_rs_pion_xsec=False,fit=fit,nucleus_table=table,constants=c)

def test_constant_q_measure_and_cap_tangent_at_response_cut():
 p,o=fixture();nu=.9;e=3.;mass=o['target_mass'];mpi=o['constants'].pion_mass
 cap=2*mass*(nu-mpi-.662)-mpi*mpi;p['integrator::COH-Q2-max']=cap
 kw={k:o[k] for k in ('target_mass','lepton_mass','current','nucleus_table','constants','use_rs_pion_xsec')}
 def measure(cap):
  changed=dict(p);changed['integrator::COH-Q2-max']=cap
  return jnp.sum(m.q_nodes(changed,nu,e,q_order=16,**kw)[1])
 low=max(float(o['constants'].epsilon),2*mass*nu*o['constants'].epsilon,o['lepton_mass']**2*nu/(e-nu))
 for fn in (measure,jax.jit(measure)):
  assert float(fn(cap))==pytest.approx(cap-low,rel=3e-13)
  assert float(jax.grad(fn)(cap))==pytest.approx(1.,abs=4e-13)

def test_nu_weights_have_y_measure_and_zero_duplicate_weights():
 p,o=fixture();kw={k:v for k,v in o.items() if k!='mass_number'};nd=m.geometry(p,3.,y_order=4,**kw)
 expected=1-o['lepton_mass']/3.-2*o['constants'].epsilon-o['constants'].pion_mass/3.
 assert np.min(nd.weights)>=0
 assert float(jnp.sum(nd.weights))==pytest.approx(expected,rel=2e-15)
 assert float(jax.grad(lambda cap:jnp.sum(m.geometry(dict(p,**{'integrator::COH-Q2-max':cap}),3.,y_order=4,**kw).weights))(p['integrator::COH-Q2-max']))==pytest.approx(0.,abs=1e-14)

def test_closed_support_and_invalid_control_are_distinct():
 p,o=fixture();kw=dict(o,y_order=2,q_order=2,y_panels=2,q_panels=2)
 result=m.integral(p,0.,**kw);assert result.value==0 and result.value_status==Status.PHYSICAL_ZERO
 assert jax.grad(lambda en:m.integral(p,en,**kw).value)(0.)==0
 p['integrator::COH-Q2-max']=jnp.nan;result=m.integral(p,0.,**kw)
 assert result.value_status==Status.INVALID_INPUT and jnp.isnan(result.value)

def test_missing_inputs_and_numerical_qualification():
 p,o=fixture();result=m.integral(p,3.,**dict(o,fit=None));assert result.value_status==Status.MISSING_ASSET
 with pytest.raises(ValueError):m.integral({k:v for k,v in p.items() if k!='integrator::COH-Q2-max'},3.,**o)

from dataclasses import replace
from pathlib import Path
import json
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import nuclear_qel_angles as a,nuclear_qel_com as q,nuclear_general as n,free_weak as w
from genie_diff_scanner.core.contracts import Status
ROOT=Path(__file__).resolve().parents[1]
def fixture():
 rows=[json.loads(s) for s in (ROOT/'audit/full-port-execution-2026-10-31/nuclear-qel-com/pilot-v1/pauli-1.jsonl').read_text().splitlines()];meta=rows[0]
 p={k:float(v['value']) for name in ('elastic_registry','axial_registry','registry') for k,v in meta[name].items() if k in w.cc_parameter_keys()}
 row=next(r for r in rows[1:] if r['probe']==14 and r['binding_mode']=='UseNuclearModel' and r['cosine']==.2 and r['momentum'][0]>.1)
 state=q.State(*(jnp.asarray(row[k]) for k in ('momentum','removal_input','nucleus_mass','remnant_mass','isobar_mass','kf_initial','kf_final','pauli_kf')))
 return p,state,row,q.Spec(n.Target(12,6,True),14)

def test_rotated_coordinate_jacobian_and_native_fourvector():
 p,state,row,spec=fixture();f=a.frame(state,spec,row['energy']);native_l=jnp.array(row['lepton']);star=q._boost(native_l[:3],native_l[3],-f.beta)
 phi=jnp.arctan2(jnp.dot(star[:3],f.y_axis),jnp.dot(star[:3],f.x_axis));point=a.point(f,row['energy'],row['q2'],phi,w.PROTON_MASS)
 np.testing.assert_allclose(point.lepton,row['lepton'],atol=4e-15);np.testing.assert_allclose(point.recoil,row['recoil'],atol=4e-15)
 value=a.differential(p,state,spec,row['energy'],row['q2'],phi).total
 assert float(value)==pytest.approx(row['value']/float(f.q2_slope),rel=3e-13)
 def rotate(v):
  out=a.point(f,row['energy'],v[0],v[1],w.PROTON_MASS);return jnp.array([out.native_cosine,out.native_phi])
 for fraction in (.1,.4,.8):
  v=jnp.array([f.q2_low+fraction*(f.q2_high-f.q2_low),.7]);jac=jax.jacfwd(rotate)(v)
  assert float(jnp.abs(jnp.linalg.det(jac)))==pytest.approx(1/float(f.q2_slope),rel=3e-13)

@pytest.mark.parametrize('mode',q.BINDING_MODES)
def test_exact_azimuth_support_and_reflection(mode):
 p,state,row,spec=fixture();spec=replace(spec,binding_mode=mode);f=a.frame(state,spec,.8);phis=jnp.linspace(.001,jnp.pi-.001,55)
 for fraction in (.001,.01,.03,.1,.5,.9):
  transfer=f.q2_low+fraction*(f.q2_high-f.q2_low);interval=a.azimuth_interval(f,state,spec,.8,transfer)
  fn=jax.jit(jax.vmap(lambda ph:a.differential(p,state,spec,.8,transfer,ph).total))
  values=np.array(fn(phis));expected=np.array((phis>interval.low)&(phis<interval.high)&interval.nonempty)
  np.testing.assert_array_equal(values>0,expected)
  np.testing.assert_allclose(fn(-phis),values,rtol=2e-12,atol=1e-23)

def test_collinear_frame_and_invalid_interval_are_explicit():
 p,state,row,spec=fixture()
 for momentum in ((0.,0.,0.),(0.,0.,-.8),(0.,0.,-.9)):
  f=a.frame(state._replace(momentum=jnp.array(momentum)),replace(spec,binding_mode='OnShell'),.8)
  basis=np.array([f.x_axis,f.y_axis,f.beam_axis]);np.testing.assert_allclose(basis@basis.T,np.eye(3),atol=1e-15)
  assert float(f.beta_perpendicular)==0.
 invalid=state._replace(pauli_kf=jnp.inf);f=a.frame(invalid,spec,.8);interval=a.azimuth_interval(f,invalid,spec,.8,.1)
 assert not bool(interval.valid);assert np.isnan(interval.low)
 result=a.differential(p,state,spec,.8,-.1,.2);assert int(result.value_status[0])==Status.INVALID_INPUT


def test_absent_azimuth_limits_have_finite_zero_derivatives():
 p,state,row,spec=fixture();spec=replace(spec,binding_mode='OnShell')
 def width(energy):
  f=a.frame(state,spec,energy);interval=a.azimuth_interval(f,state,spec,energy,.3);return interval.high-interval.low
 assert float(width(.8))==pytest.approx(np.pi);assert float(jax.grad(width)(.8))==0.

from dataclasses import replace
from pathlib import Path
import json
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import nuclear_qel_com as q,nuclear_general as n,free_weak as w,free_weak_com as free
from genie_diff_scanner.core.contracts import Status
ROOT=Path(__file__).resolve().parents[1]

def fixture():
 rows=[json.loads(s) for s in (ROOT/'audit/full-port-execution-2026-10-31/nuclear-qel-com/pilot-v1/pauli-1.jsonl').read_text().splitlines()]
 meta=rows[0];p={k:float(v['value']) for r in ('elastic_registry','axial_registry','registry') for k,v in meta[r].items() if k in w.cc_parameter_keys()}
 row=next(r for r in rows[1:] if r['probe']==14 and r['binding_mode']=='UseNuclearModel' and r['cosine']==.2 and r['momentum'][0]>.1)
 state=q.State(*(jnp.asarray(row[k]) for k in ('momentum','removal_input','nucleus_mass','remnant_mass','isobar_mass','kf_initial','kf_final','pauli_kf')))
 return p,state,row

def test_native_fixed_state_and_component_axis():
 p,state,row=fixture();spec=q.Spec(n.Target(12,6,True),14);result=q.differential(p,state,spec,row['energy'],row['cosine'],row['phi'])
 assert result.values.shape==(1,);assert float(result.total)==pytest.approx(row['value'],rel=2e-12);assert int(result.value_status[0])==Status.OK
 assert np.isnan(result.errors[0])

def test_stationary_on_shell_nucleus_is_count_times_free_com():
 p,state,row=fixture();state=state._replace(momentum=jnp.zeros(3));spec=q.Spec(n.Target(12,6,True),14,'OnShell')
 value=q.differential(p,state,spec,.8,.2,2.1).total
 native_free=free.com_differential(p,.8,.2,probe_pdg=14,hit_pdg=2112)
 assert float(value)==pytest.approx(6*float(native_free),rel=2e-12)

@pytest.mark.parametrize('mode',q.BINDING_MODES)
def test_open_subthreshold_domains_have_zero_values_and_gradients(mode):
 p,state,row=fixture();spec=q.Spec(n.Target(12,6,True),16,mode)
 f=lambda energy:q.differential(p,state,spec,energy,.2,2.1).total
 for energy in (.1,.5,2.):
  assert float(f(energy))==0.;assert float(jax.grad(f)(energy))==0.

@pytest.mark.parametrize('mode',q.BINDING_MODES)
def test_binding_and_momentum_derivatives_inside_supported_domain(mode):
 p,state,row=fixture();spec=q.Spec(n.Target(12,6,True),14,mode)
 f=lambda v:q.differential(p,state._replace(momentum=v[:3],removal=v[3]),spec,.8,.2,2.1).total
 vector=jnp.concatenate((state.momentum,jnp.atleast_1d(state.removal)));ad=jax.grad(f)(vector);step=1e-6
 fd=np.array([(float(f(vector+jnp.eye(4)[i]*step))-float(f(vector-jnp.eye(4)[i]*step)))/(2*step) for i in range(4)])
 np.testing.assert_allclose(ad,fd,rtol=3e-6,atol=1e-18)
 if mode!='UseNuclearModel':assert float(ad[3])==0.

def test_invalid_state_and_inactive_binding_inputs():
 p,state,row=fixture();spec=q.Spec(n.Target(12,6,True),14)
 for bad in (state._replace(momentum=jnp.array([jnp.nan,0.,0.])),state._replace(nucleus_mass=-1.),state._replace(pauli_kf=jnp.inf)):
  result=q.differential(p,bad,spec,.8,.2,2.1);assert int(result.value_status[0])==Status.INVALID_INPUT;assert np.isnan(result.total)
 bad=state._replace(removal=jnp.nan,nucleus_mass=jnp.nan,remnant_mass=jnp.nan,isobar_mass=jnp.nan,kf_initial=jnp.nan,kf_final=jnp.nan,pauli_kf=jnp.nan)
 assert np.isfinite(q.differential(p,bad,replace(spec,binding_mode='OnShell'),.8,.2,2.1).total)
 with pytest.raises(ValueError):q.Spec(n.Target(12,6,False),14)
 with pytest.raises(NotImplementedError):q.Spec(n.Target(12,6,True),14,'invented')

def test_pauli_boundary_is_undefined_and_unit_rate_not_substituted():
 p,state,row=fixture();spec=q.Spec(n.Target(12,6,True),14);k=q.kinematics(state,spec,.8,.2,2.1);kf=jnp.linalg.norm(k.recoil[:3]);edge=state._replace(pauli_kf=kf)
 result=q.differential(p,edge,spec,.8,.2,2.1);assert int(result.gradient_status[0])==Status.UNDEFINED_DERIVATIVE
 blocked=q.differential(p,edge._replace(pauli_kf=kf+1e-7),spec,.8,.2,2.1);assert float(blocked.total)==0.
 assert float(q.differential(p,edge._replace(pauli_kf=kf+1e-7),replace(spec,do_pauli=False),.8,.2,2.1).total)>0.

def test_rotation_axis_singularities_do_not_claim_smooth_gradients():
 p,state,row=fixture();spec=q.Spec(n.Target(12,6,True),12,'OnShell')
 for pz in (-.1,-.2):
  result=q.differential(p,state._replace(momentum=jnp.array([0.,0.,pz])),spec,.1,.2,2.1)
  assert np.isfinite(result.total)
  assert int(result.gradient_status[0])==Status.UNDEFINED_DERIVATIVE

def test_zero_axial_mass_preserves_smooth_nuclear_derivative():
 p,state,row=fixture();spec=q.Spec(n.Target(12,6,True),14)
 f=lambda mass:q.differential(dict(p,**{'QEL-Ma':mass}),state,spec,.8,.2,2.1).total
 assert np.isfinite(f(0.));assert float(jax.grad(f)(0.))==0.

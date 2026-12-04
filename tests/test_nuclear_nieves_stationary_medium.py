import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import nuclear_nieves_stationary_medium as s,nuclear_nieves_stationary as base
from genie_diff_scanner.models import nuclear_qel_com as com,nuclear_general as n,nuclear_nieves_fermi as fermi
from genie_diff_scanner.core.contracts import Prediction,Status

def fixture():return s.State(.025,11.17,10.25,11.18,.22,.22,.23),com.Spec(n.Target(12,6,True),14,do_pauli=False)
def child(*args,**kwargs):return Prediction(jnp.array([1.]),jnp.array([Status.OK]),jnp.array([Status.UNQUALIFIED]),jnp.array([jnp.nan]))

def test_constant_angular_measure_and_live_local_radius(monkeypatch):
 monkeypatch.setattr(s.point,'differential_at_potential',child);state,spec=fixture()
 fn=lambda r:s.integral({},state,spec,2.,radius=r,local_branch=True,order=8,coordinate='linear_q2').total
 radius=1.3;inputs=fermi.resolve(spec.target,radius,local_branch=True,hbarc=.19732698040000002)
 region=base.support(state,spec,2.,lindhard_kf_initial=inputs.kf_initial,lindhard_kf_final=inputs.kf_final)
 expected=4*jnp.pi*region.bound_energy*(region.high-region.low)/region.q2_slope
 value,ad=jax.value_and_grad(fn)(radius);np.testing.assert_allclose(value,expected,rtol=3e-14)
 h=1e-5;np.testing.assert_allclose(ad,(fn(radius+h)-fn(radius-h))/(2*h),rtol=2e-7,atol=1e-10)
 result=s.integral({},state,spec,2.,radius=radius,local_branch=True,order=8)
 assert result.gradient_status[0]==Status.UNQUALIFIED and np.isnan(result.errors[0])

def test_provider_inputs_remain_invalid_when_child_returns_zero(monkeypatch):
 monkeypatch.setattr(s.point,'differential_at_potential',child);state,spec=fixture()
 result=s.integral({},state,spec,.001,radius=jnp.inf,local_branch=True,order=4)
 assert result.value_status[0]==Status.INVALID_INPUT and np.isnan(result.total)
 with pytest.raises(ValueError,match='table'):s.integral({},state,spec,2.,radius=1.3,local_branch=False,order=4)
 with pytest.raises(NotImplementedError):s.integral({},state,com.Spec(spec.target,14,'OnShell',False),2.,radius=1.3,local_branch=True,order=4)

def test_signed_and_invalid_children_are_not_certified(monkeypatch):
 state,spec=fixture()
 def mixed(parameters,state,spec,e,c,phi,**kwargs):
  status=jnp.where(c==.23,Status.OK,jnp.where(c<0,Status.INVALID_INPUT,Status.UNQUALIFIED))
  return Prediction(jnp.array([1.]),jnp.atleast_1d(status),jnp.atleast_1d(status),jnp.array([jnp.nan]))
 monkeypatch.setattr(s.point,'differential_at_potential',mixed)
 result=s.integral({},state,spec,2.,radius=1.3,local_branch=True,order=8,coordinate='linear_q2')
 assert result.value_status[0]==Status.INVALID_INPUT and np.isnan(result.total)
 def signed(*args,**kwargs):return Prediction(jnp.array([-.1]),jnp.array([Status.UNQUALIFIED]),jnp.array([Status.UNQUALIFIED]),jnp.array([jnp.nan]))
 monkeypatch.setattr(s.point,'differential_at_potential',signed)
 result=s.integral({},state,spec,2.,radius=1.3,local_branch=True,order=4)
 assert result.value_status[0]==Status.UNQUALIFIED and np.isnan(result.total)

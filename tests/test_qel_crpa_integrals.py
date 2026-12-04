"""Independent measure and discontinuity tests for developing CRPA bins."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import pytest
from genie_diff_scanner.assets.tensors import Tensor
from genie_diff_scanner.models import qel_crpa_integrals as m,qel_crpa_hybrid as point
from genie_diff_scanner.models.nuclear_general import Target
from genie_diff_scanner.models.tensor_weak import kinematics
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
from genie_diff_scanner.core.contracts import Status


def fixture(monkeypatch):
 profile=point.Profile(Target(12,6),14,2112,'CRPA');p={'CKM-Vud':.97,'QEL-CC-XSecScale':1.,point.susa.removal_key(12):.02}
 t=Tensor(jnp.asarray([0.,.06,.15,.23,1.]),jnp.asarray([0.,.3,.5,2.]),jnp.ones((5,4,5)));bank=point.Tensors(t,t,t)
 def density(tensors,profile,p,e,tl,c,*,incident_mass,final_mass,**kw):
  k=kinematics(e,tl,c,incident_mass,final_mass);f=jnp.where(k.q0<.06,1.,jnp.where(k.q0<.15,2.,3.))
  return point.susa._prediction(f*e*k.final_momentum/k.guard_q3,Status.OK)
 monkeypatch.setattr(point,'differential',density);return profile,p,bank


def test_native_routing_measure_and_endpoint_tangent(monkeypatch):
 profile,p,bank=fixture(monkeypatch);rule=gauss_legendre(3)
 fn=lambda upper:m.integral(bank,profile,p,1.,(.03,upper,.3,.5),rule,final_mass=.105).total
 # Separate source jumps at .06/.15; redundant upper=.23 table knot.
 want=.2*(.03+2*.09+3*.08)
 value,gradient=jax.jit(lambda u:(fn(u),jax.grad(fn)(u)))(.23)
 assert float(value)==pytest.approx(want,rel=3e-13)
 assert float(gradient)==pytest.approx(.6,rel=3e-13)


def test_empty_invalid_and_missing_statuses(monkeypatch):
 profile,p,bank=fixture(monkeypatch);rule=gauss_legendre(2)
 fn=lambda pp:m.integral(bank,profile,pp,1.,(.1,.1,.3,.5),rule,final_mass=.105)
 r=jax.jit(fn)(p);assert float(r.total)==0 and int(r.value_status[0])==Status.PHYSICAL_ZERO
 r=jax.jit(fn)(p|{'CKM-Vud':jnp.nan});assert jnp.isnan(r.total) and int(r.value_status[0])==Status.INVALID_INPUT
 r=m.integral(point.Tensors(),profile,p,1.,(.03,.23,.3,.5),rule,final_mass=.105);assert int(r.value_status[0])==Status.MISSING_ASSET
 assert r.values.shape==(1,) and jnp.isnan(r.errors[0])

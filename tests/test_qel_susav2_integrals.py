"""Independent measure/boundary checks for the raw SuSAv2 QE projection."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import pytest
from genie_diff_scanner.assets.tensors import Tensor
from genie_diff_scanner.core.contracts import Status
from genie_diff_scanner.models import qel_susav2_general as point,qel_susav2_integrals as model
from genie_diff_scanner.models.nuclear_general import Target
from genie_diff_scanner.models.tensor_weak import kinematics
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre


def setup(monkeypatch):
 profile=point.Profile(Target(12,6),11,2212)
 p={profile.scale_key:1.,point.CARBON:.025,'EM-Q2-min':.09}
 tensor=Tensor(jnp.array([0.,.27,.4,1.]),jnp.array([0.,.3,.4,.7,2.]),jnp.ones((4,5,5)))
 def constant_guard_measure(t,profile,p,energy,kinetic,cosine,*,incident_mass,final_mass,**kwargs):
  k=kinematics(energy,kinetic,cosine,incident_mass,final_mass)
  return point._prediction(energy*k.final_momentum/k.guard_q3,Status.OK)
 monkeypatch.setattr(point,'differential',constant_guard_measure)
 return profile,p,tensor


def test_rectangle_measure_with_redundant_live_ties(monkeypatch):
 profile,p,tensor=setup(monkeypatch);rule=gauss_legendre(4)
 fn=lambda hi:model.integral(tensor,profile,p,1.,(.2,hi,.6,.9),rule,incident_mass=0.,final_mass=0.).total
 assert fn(.4)==pytest.approx(.06,rel=2e-14)
 # Endpoint .4 equals a table grid knot; common edge tangent must preserve area.
 assert jax.jit(jax.grad(fn))(.4)==pytest.approx(.3,rel=2e-13)


def test_live_q2_cut_measure_and_gradient(monkeypatch):
 profile,p,tensor=setup(monkeypatch);rule=gauss_legendre(8)
 fn=lambda cut:model.integral(tensor,profile,p|{'EM-Q2-min':cut},1.,(.2,.4,0.,.9),rule,incident_mass=0.,final_mass=0.).total
 def primitive(x,s):return .5*(x*jnp.sqrt(x*x+s)+s*jnp.log(x+jnp.sqrt(x*x+s)))
 want=.9*.2-primitive(.4,.09)+primitive(.2,.09)
 grad=-.5*jnp.log((.4+jnp.sqrt(.4**2+.09))/(.2+jnp.sqrt(.2**2+.09)))
 value,derivative=jax.jit(lambda s:(fn(s),jax.grad(fn)(s)))(.09)
 assert value==pytest.approx(float(want),rel=2e-13)
 assert derivative==pytest.approx(float(grad),rel=2e-12)


def test_invalid_controls_cannot_hide_in_empty_box(monkeypatch):
 profile,p,tensor=setup(monkeypatch);rule=gauss_legendre(2)
 fn=lambda pp:model.integral(tensor,profile,pp,1.,(.2,.2,.3,.4),rule,incident_mass=0.,final_mass=0.)
 result=jax.jit(fn)(p|{point.CARBON:jnp.nan})
 assert int(result.value_status[0])==Status.INVALID_INPUT and jnp.isnan(result.total)
 zero=jax.jit(fn)(p);assert zero.total==0 and int(zero.value_status[0])==Status.PHYSICAL_ZERO
 assert int(zero.gradient_status[0])==Status.UNQUALIFIED and jnp.isnan(zero.errors[0])

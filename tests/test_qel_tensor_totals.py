"""Independent total-domain measure and input/threshold tests."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import pytest
from genie_diff_scanner.assets.tensors import Tensor
from genie_diff_scanner.core.contracts import Status
from genie_diff_scanner.models import qel_tensor_totals as model,qel_susav2_general as point
from genie_diff_scanner.models.nuclear_general import Target
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre


def setup(monkeypatch):
 profile=point.Profile(Target(12,6),14,2112)
 p={'CKM-Vud':.97,'QEL-CC-XSecScale':1.,point.CARBON:.02,'NSV-Q3Max':.4}
 tensor=Tensor(jnp.asarray([0.,.4,1.]),jnp.asarray([0.,.3,1.,3.]),jnp.ones((3,4,5)))
 monkeypatch.setattr(point,'differential',lambda *a,**k:point._prediction(jnp.asarray(1.),Status.OK))
 return profile,p,tensor


def test_literal_rectangle_branch_and_qe_threshold():
 d=model.domain(1.,.1,1.,hit_mass=.94,recoil_mass=.95)
 assert float(d.cosine_lower)==0. and bool(d.boundary)
 assert float(d.q0_upper)==pytest.approx(.9)
 assert float(d.threshold)==pytest.approx(((.95+.1)**2-.94**2)/(2*.94))
 below=model.domain(1.,.1,1.01,hit_mass=.94,recoil_mass=.95)
 assert float(below.cosine_lower)==-1.
 invalid=model.domain(1.,.1,jnp.nan,hit_mass=.94,recoil_mass=.95)
 assert not bool(invalid.valid) and not bool(invalid.supported)


def test_constant_density_measure_and_live_q3max(monkeypatch):
 profile,p,tensor=setup(monkeypatch);rule=gauss_legendre(12)
 fn=lambda qmax:model.integral(tensor,profile,p|{'NSV-Q3Max':qmax},1.,rule,incident_mass=0.,final_mass=0.,hit_mass=.94,recoil_mass=.94).total
 # In the massless rectangle integrate 1 dTl dcos with Q²>=1e-4.
 # At every Tl in [1-qmax,1], its removed forward sliver is cut/(2Tl).
 def exact(qmax):return qmax*(1-jnp.sqrt(1-qmax*qmax))-5e-5*jnp.log(1/(1-qmax))
 value,gradient=jax.jit(lambda q:(fn(q),jax.grad(fn)(q)))(.4)
 assert float(value)==pytest.approx(float(exact(.4)),rel=3e-12)
 assert float(gradient)==pytest.approx(float(jax.grad(exact)(.4)),rel=3e-11)


def test_threshold_zero_checks_all_inputs_and_assets(monkeypatch):
 profile,p,tensor=setup(monkeypatch);rule=gauss_legendre(2)
 fn=lambda pp:model.integral(tensor,profile,pp,.05,rule,incident_mass=0.,final_mass=.1,hit_mass=.94,recoil_mass=.94)
 zero=jax.jit(fn)(p);assert zero.total==0 and int(zero.value_status[0])==Status.PHYSICAL_ZERO
 invalid=jax.jit(fn)(p|{'CKM-Vud':jnp.nan});assert jnp.isnan(invalid.total) and int(invalid.value_status[0])==Status.INVALID_INPUT
 missing=model.integral(None,profile,p,.05,rule,incident_mass=0.,final_mass=.1,hit_mass=.94,recoil_mass=.94)
 assert int(missing.value_status[0])==Status.MISSING_ASSET
 invalid_missing=model.integral(None,profile,p|{'NSV-Q3Max':jnp.nan},.05,rule,incident_mass=0.,final_mass=.1,hit_mass=.94,recoil_mass=.94)
 assert int(invalid_missing.value_status[0])==Status.INVALID_INPUT
 assert zero.values.shape==(1,) and jnp.isnan(zero.errors[0]) and int(zero.gradient_status[0])==Status.UNQUALIFIED

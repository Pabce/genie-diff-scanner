"""Independent hit-unset threshold, outgoing rectangle and moving-cut contracts."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import pytest
from genie_diff_scanner.assets.tensors import Tensor
from genie_diff_scanner.core.contracts import Status
from genie_diff_scanner.models import mec_tensor_totals as model,mec_general as point
from genie_diff_scanner.models.nuclear_general import Target
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre

def setup(monkeypatch):
    profile=point.Profile(Target(12,6),11)
    p={'EM-Q2-min':.02,'MEC-EM-XSecScale':1.,point.CARBON_REMOVAL:0.,'NSV-Q3Max':.4}
    tensor=Tensor(jnp.asarray([0.,.4,1.]),jnp.asarray([0.,.3,1.,3.]),jnp.ones((3,4,5)))
    monkeypatch.setattr(point,'differential',lambda *a,**k:point._prediction(jnp.asarray(1.),Status.OK,Status.OK))
    return profile,p,tensor

def test_hit_unset_mec_threshold_and_literal_rectangle():
    d=model.domain(1.,.1,1.)
    assert float(d.threshold)==.1 and float(d.cosine_lower)==0. and bool(d.boundary)
    assert float(d.q0_upper)==pytest.approx(.9)
    assert float(model.domain(1.,.1,1.001).cosine_lower)==-1.
    assert not bool(model.domain(1.,.1,jnp.nan).valid)

def test_independent_constant_density_rectangle_and_cut_gradients(monkeypatch):
    profile,p,tensor=setup(monkeypatch)
    def fn(x):return model.integral(tensor,profile,p|{'NSV-Q3Max':x[0],'EM-Q2-min':x[1]},1.,gauss_legendre(12),incident_mass=0.,final_mass=0.).total
    # Independent analytic integral dTl dcos of one over massless outgoing
    # rectangle, removing the Q² forward sliver. No tensor cell formula reused.
    def exact(x):
        qm,cut=x
        return qm*(1-jnp.sqrt(1-qm*qm))-cut/2*jnp.log(1/(1-qm))
    x=jnp.asarray([.4,.02]);v,g=jax.jit(lambda x:(fn(x),jax.jacfwd(fn)(x)))(x)
    assert float(v)==pytest.approx(float(exact(x)),rel=3e-12)
    assert jnp.allclose(g,jax.jacfwd(exact)(x),rtol=3e-11,atol=1e-12)

def test_validation_before_threshold_and_raw_unqualified(monkeypatch):
    profile,p,tensor=setup(monkeypatch)
    def fn(pp,asset=tensor):return model.integral(asset,profile,pp,.05,gauss_legendre(2),incident_mass=0.,final_mass=.1)
    z=jax.jit(fn)(p)
    assert float(z.total)==0 and int(z.value_status[0])==Status.PHYSICAL_ZERO
    assert z.values.shape==(1,) and jnp.isnan(z.errors[0]) and int(z.gradient_status[0])==Status.UNQUALIFIED
    for pp in [p|{'MEC-EM-XSecScale':-1.},p|{'NSV-Q3Max':jnp.nan},p|{'EM-Q2-min':0.}]:
        bad=jax.jit(fn)(pp);assert jnp.isnan(bad.total) and int(bad.value_status[0])==Status.INVALID_INPUT
    assert int(fn(p,None).value_status[0])==Status.MISSING_ASSET
    assert int(fn(p,None).gradient_status[0])==Status.MISSING_ASSET
    assert int(fn(p|{'NSV-Q3Max':jnp.nan},None).value_status[0])==Status.INVALID_INPUT
    assert int(fn(p|{'NSV-Q3Max':jnp.nan},None).gradient_status[0])==Status.INVALID_INPUT

def test_reject_unresolved_or_optional_profile(monkeypatch):
    profile,p,tensor=setup(monkeypatch)
    args=(tensor,profile,p,1.,gauss_legendre(2))
    with pytest.raises(ValueError):model.integral(*args[:2],p|{'unused':1.},*args[3:],incident_mass=0.,final_mass=0.)
    with pytest.raises(NotImplementedError):model.integral(tensor,point.Profile(Target(12,6),14),p,1.,gauss_legendre(2),incident_mass=0.,final_mass=0.)

import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from scipy.integrate import quad
from diff_xsec.core.contracts import Prediction,Status
from diff_xsec.models import nuclear_smith_moniz_total as model,nuclear_smith_moniz as sm
from diff_xsec.models.nuclear_general import Target
from test_nuclear_smith_moniz_q2 import independent
from test_nuclear_smith_moniz_total_geometry import independent_roots

M=sm.Medium(.939565413,.938272081,11.1748631,.1056583745,.221,.025)
MR=10.2540193;SPEC=sm.Spec(Target(12,6,True),14)


def child(p,m,s,e,q,nu,**kwargs):
    q,nu=jnp.broadcast_arrays(q,nu);value=jnp.ones_like(q)
    return Prediction(value[None],jnp.zeros_like(value,dtype=jnp.int32)[None],jnp.full_like(value,Status.UNQUALIFIED,dtype=jnp.int32)[None],jnp.full_like(value,jnp.nan)[None])


def independent_area(energy):
    x=np.array([*M,MR,energy]);limits,surfaces=independent(x)
    cuts=np.r_[limits[0],independent_roots(x,'low'),independent_roots(x,'high'),limits[1]]
    cuts=np.unique(cuts[(cuts>=limits[0])&(cuts<=limits[1])])
    def height(q):
        a,b,c,d=surfaces(q);return max(0.,min(c,d)-max(a,b))
    return sum(quad(height,a,b,epsabs=1e-12,epsrel=1e-12)[0] for a,b in zip(cuts[:-1],cuts[1:]))


def test_independent_whole_transfer_volume_and_energy_derivative(monkeypatch):
    monkeypatch.setattr(model.projection,'density',child)
    fn=jax.jit(lambda e:model.integral({},M,SPEC,e,MR,q_order=32,nu_order=3,momentum_order=2).total)
    e=.8;expected=independent_area(e);value=float(fn(e))
    np.testing.assert_allclose(value,expected,rtol=3e-11,atol=2e-13)
    derivative=float(jax.jit(jax.grad(fn))(e))
    for h in (1e-5,3e-6):
        fd=(independent_area(e+h)-independent_area(e-h))/(2*h)
        np.testing.assert_allclose(derivative,fd,rtol=2e-7,atol=2e-9)


def test_invalid_and_below_threshold_zero(monkeypatch):
    monkeypatch.setattr(model.projection,'density',child)
    fn=lambda e:model.integral({},M,SPEC,e,MR,q_order=2,nu_order=2,momentum_order=2)
    bad=fn(jnp.inf);assert bad.value_status[0]==Status.INVALID_INPUT and jnp.isnan(bad.values[0])
    zero=fn(.01);assert zero.value_status[0]==Status.PHYSICAL_ZERO and zero.total==0
    assert jax.grad(lambda e:fn(e).total)(.01)==0


def test_invalid_and_signed_child_status_cannot_disappear(monkeypatch):
    def invalid(p,m,s,e,q,nu,**kwargs):
        r=child(p,m,s,e,q,nu);return r._replace(value_status=jnp.full_like(r.value_status,Status.INVALID_INPUT))
    monkeypatch.setattr(model.projection,'density',invalid)
    bad=model.integral({},M,SPEC,.01,MR,q_order=2,nu_order=2,momentum_order=2)
    assert bad.value_status[0]==Status.INVALID_INPUT and jnp.isnan(bad.values[0])
    def signed(p,m,s,e,q,nu,**kwargs):
        r=child(p,m,s,e,q,nu);return r._replace(value_status=jnp.full_like(r.value_status,Status.UNQUALIFIED))
    monkeypatch.setattr(model.projection,'density',signed)
    rejected=model.integral({},M,SPEC,.8,MR,q_order=2,nu_order=2,momentum_order=2)
    assert rejected.value_status[0]==Status.UNQUALIFIED and jnp.isnan(rejected.values[0])

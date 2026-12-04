import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.core.contracts import Prediction, Status
from genie_diff_scanner.models import nuclear_smith_moniz as sm, nuclear_smith_moniz_integrals as m

from genie_diff_scanner.models.nuclear_general import Target

SPEC = sm.Spec(Target(12, 6, True), 14)
MEDIUM=sm.Medium(.939565413,.938272081,11.1748631,.1056583745,.221,.02)
MR=10.2540193

def area(q):
    mi,mf,_,_,kf,er=MEDIUM
    u=jnp.sqrt(mi*mi+kf*kf)-er;b=u*u-kf*kf
    def primitive(q):
        t=q+mf*mf+b;d=4*mf*mf*b;r=jnp.sqrt(t*t-d)
        return .25*(t*r-d*jnp.log(t+r))
    return 2*kf/b*(primitive(q[1])-primitive(q[0]))

def child(status):
    def call(parameters,medium,spec,energy,q,nu,**kwargs):
        values=jnp.ones_like(nu)
        return Prediction(values[None],jnp.full_like(values[None],status,dtype=jnp.int32),jnp.full_like(values[None],Status.UNQUALIFIED,dtype=jnp.int32),jnp.full_like(values[None],jnp.nan))
    return call


def test_full_bin_guard_is_sufficient_and_rejects_other_surfaces():
    assert m.geometry(MEDIUM,MR,8.,.3,.6).supported
    assert not m.geometry(MEDIUM,MR,.2,.3,.6).supported
    assert not m.geometry(MEDIUM,MR,8.,.001,.6).supported
    bad=m.geometry(MEDIUM,MR,jnp.inf,.3,.6)
    assert not bad.valid


def test_closed_form_area_and_live_boundary_derivatives(monkeypatch):
    monkeypatch.setattr(m.projection,'density',child(Status.OK))
    def f(q):return m.integral({},MEDIUM,SPEC,8.,MR,q[0],q[1],q_order=16,nu_order=6).values[0]
    q=jnp.array([.3,.6])
    np.testing.assert_allclose(f(q),area(q),rtol=3e-14)
    np.testing.assert_allclose(jax.grad(f)(q),jax.grad(area)(q),rtol=3e-13)
    direction=jnp.array([.1,-.2]);_,tangent=jax.jvp(f,(q,),(direction,));_,pullback=jax.vjp(f,q)
    np.testing.assert_allclose(tangent,jnp.vdot(pullback(1.)[0],direction),rtol=3e-13)


def test_child_and_empty_domain_statuses(monkeypatch):
    monkeypatch.setattr(m.projection,'density',child(Status.UNQUALIFIED))
    r=m.integral({},MEDIUM,SPEC,8.,MR,.3,.6,q_order=2,nu_order=2)
    assert r.value_status[0]==Status.UNQUALIFIED and jnp.isnan(r.values[0])
    empty=m.integral({},MEDIUM,SPEC,8.,MR,.3,.3,q_order=2,nu_order=2)
    assert empty.value_status[0]==Status.PHYSICAL_ZERO and empty.values[0]==0
    monkeypatch.setattr(m.projection,'density',child(Status.INVALID_INPUT))
    invalid=m.integral({},MEDIUM,SPEC,8.,MR,.3,.3,q_order=2,nu_order=2)
    assert invalid.value_status[0]==Status.INVALID_INPUT and jnp.isnan(invalid.values[0])

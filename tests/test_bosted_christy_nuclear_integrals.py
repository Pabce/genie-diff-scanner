"""Regular-box geometry, live-cut area derivatives and status composition."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.core.contracts import Status
from genie_diff_scanner.models import bosted_christy as r,bosted_christy_nuclear_integrals as m
from genie_diff_scanner.models.bosted_christy_xsec import Result
from test_bosted_christy_nuclear_xsec import fixture


def options(c,t,a=12):
    return dict(mass_number=a,charge=1 if a==2 else 6,probe=11,use_mec=True,constants=c,tables=t,w_lower=2.18,w_upper=2.42,q2_lower=.08,q2_upper=.24,w_order=6,q2_order=12)


def parameters():
    p,c,t=fixture();p=p|{r.PREFIX+'Wmin':2.2,r.PREFIX+'Wmax':2.4,r.PREFIX+'Q2min':.1,r.PREFIX+'Q2max':.2};return p,c,t


def test_regular_box_bound_and_rejection():
    p,c,t=parameters()
    for a in (2,12,40):assert bool(m.regular_box(p,2.2,2.4,.1,.2,mass_number=a,tables=t))
    assert not bool(m.regular_box(p,1.08,1.3,.1,.2,mass_number=12,tables=t))
    assert not bool(m.regular_box(p,2.2,2.4,.1,.4,mass_number=12,tables=t))


def test_live_cut_area_and_all_four_boundary_partials(monkeypatch):
    p,c,t=parameters()
    monkeypatch.setattr(m.point,'density',lambda *a,**kw:Result(jnp.ones_like(jnp.asarray(a[3]))*3.,Status.OK,Status.UNQUALIFIED,jnp.nan))
    keys=tuple(r.PREFIX+k for k in ('Wmin','Wmax','Q2min','Q2max'));v=jnp.asarray([p[k] for k in keys])
    def f(x):return m.integral(p|dict(zip(keys,x)),10.,**options(c,t)).value
    np.testing.assert_allclose(f(v),3*.2*.1,rtol=3e-15)
    np.testing.assert_allclose(jax.grad(f)(v),[-.3,.3,-.6,.6],rtol=3e-14,atol=1e-15)
    direction=jnp.asarray([.2,-.4,.1,-.3]);_,tangent=jax.jvp(f,(v,),(direction,));_,pull=jax.vjp(f,v)
    np.testing.assert_allclose(tangent,jnp.dot(pull(1.)[0],direction),rtol=2e-14)


def test_child_unqualified_and_invalid_never_promoted(monkeypatch):
    p,c,t=parameters();kw=options(c,t)
    monkeypatch.setattr(m.point,'density',lambda *a,**kw:Result(jnp.ones_like(jnp.asarray(a[3])),Status.UNQUALIFIED,Status.UNQUALIFIED,jnp.nan))
    result=m.integral(p,10.,**kw);assert result.value>0 and result.value_status==Status.UNQUALIFIED
    invalid=m.integral(p,np.inf,**kw);assert np.isnan(invalid.value) and invalid.value_status==Status.INVALID_INPUT
    empty=m.integral(p,10.,**(kw|{'w_upper':2.19}));assert empty.value==0 and empty.value_status==Status.PHYSICAL_ZERO
    unsupported=m.integral(p,1.,**kw);assert np.isnan(unsupported.value) and unsupported.value_status==Status.UNQUALIFIED

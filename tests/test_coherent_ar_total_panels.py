"""Independent full-domain measure checks for the versioned AR panel chart."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from test_coherent_ar_integrals import options
from genie_diff_scanner.models import coherent_ar_total_panels as model,coherent_ar_projection as child
from genie_diff_scanner.core.contracts import Status
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre


def test_reciprocal_map_jacobian_and_full_endpoints():
    lo,hi=.000001,1.7
    assert float(model.transfer_point(lo,hi,0.)[0])==lo
    np.testing.assert_allclose(model.transfer_point(lo,hi,1.)[0],hi,rtol=2e-14)
    for u in (.1,.7,.99):
        q,jac=model.transfer_point(lo,hi,u)
        assert lo<q<hi and jac>0
        np.testing.assert_allclose(jax.grad(lambda x:model.transfer_point(lo,hi,x)[0])(u),jac,rtol=2e-14)
    n,w=gauss_legendre(96)
    values,jac=jax.vmap(lambda x:model.transfer_point(lo,hi,x))(n)
    np.testing.assert_allclose(jnp.sum(jac*w),hi-lo,rtol=1e-13)
    np.testing.assert_allclose(jnp.sum(values*jac*w),(hi*hi-lo*lo)/2,rtol=3e-13)


def test_native_distinct_optical_and_direct_energy_joins():
    opts=options();e=1.;edges,status=model.energy_edges(e,**opts)
    hb=opts['constants'].optical.hbar;mpi=opts['pion_mass'];charged=opts['constants'].optical.charged_pion_mass
    expected=np.r_[e-hb*mpi-np.array([.085,.315]),e-hb*(2*mpi-charged)-np.array([.085,.315])]
    assert status==Status.OK
    for x in expected:assert np.any(np.asarray(edges)==x)
    # A supplied direct pion mass remains a live model input in both joins.
    derivative=jax.jacfwd(lambda mass:model.energy_edges(e,**(opts|{'pion_mass':mass}))[0])(mpi)
    for x in expected:
        i=np.where(np.asarray(edges)==x)[0][0]
        np.testing.assert_allclose(derivative[i],-hb if x in expected[:2] else -2*hb,rtol=1e-13)


def test_full_nc_weighted_area_and_live_energy_derivative(monkeypatch):
    monkeypatch.setattr(model.projection,'outgoing_density',lambda e,el,*a,**k:child.Result(el,jnp.asarray(Status.OK),jnp.asarray(Status.UNQUALIFIED),jnp.nan))
    opts=options();er,qr=gauss_legendre(3),gauss_legendre(96)
    def exact(e):
        m=opts['wrapper_constants'].nucleon_mass;eps=opts['wrapper_constants'].epsilon
        lo=eps*e;hi=(1-eps)*e-opts['wrapper_constants'].pion_mass
        split=m*(1-eps)*e/(2*e+m*(1-eps))
        first=lambda x:x*x-eps*m*(x-x*x/(2*e))
        second=lambda x:m*(1-2*eps)*(x-x*x/(2*e))
        return first(split)-first(lo)+second(hi)-second(split)
    fn=lambda e:model.integral(e,er,qr,**opts).total
    r=model.integral(1.,er,qr,**opts)
    assert r.value_status[0]==Status.OK and r.gradient_status[0]==Status.UNQUALIFIED and np.isnan(r.errors[0])
    np.testing.assert_allclose(fn(1.),exact(1.),rtol=2e-13)
    np.testing.assert_allclose(jax.jacfwd(fn)(1.),jax.grad(exact)(1.),rtol=2e-12,atol=1e-14)


def test_bad_mapping_scale_and_physical_zero_remain_distinct(monkeypatch):
    monkeypatch.setattr(model.projection,'outgoing_density',lambda *a,**k:child.Result(jnp.asarray(1.),jnp.asarray(Status.OK),jnp.asarray(Status.UNQUALIFIED),jnp.nan))
    opts=options();rule=gauss_legendre(2)
    for scale in (0.,-1.,float('nan')):
        r=model.integral(.01,rule,rule,transfer_scale=scale,**opts)
        assert r.value_status[0]==Status.INVALID_INPUT and np.isnan(r.total)
    r=model.integral(.01,rule,rule,**opts)
    assert r.value_status[0]==Status.PHYSICAL_ZERO and r.total==0

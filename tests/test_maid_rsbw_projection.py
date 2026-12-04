"""Independent measure and status checks; owning native evidence is separate."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.core.contracts import Status
from genie_diff_scanner.models import maid_rsbw_projection as projection, maid_rsbw, maid_xsec


def arguments():
    return dict(resonance='P33(1232)',orbital=1,hit=2212,probe=13,
                incident_mass=.105,final_mass=.105,constants=maid_xsec.Constants(alpha=1/137.,proton_mass=.938,neutron_mass=.939),
                line_constants=None,count=3)


def response(value,status=Status.OK,gradient=Status.UNQUALIFIED):
    v=jnp.asarray(value)
    return maid_xsec.Result(v,v,v,jnp.asarray(status),jnp.asarray(gradient))


def test_exact_physical_measure_and_live_child_partial(monkeypatch):
    args=arguments();m=args['constants'].proton_mass;e=4.;ep=2.;c=.8
    monkeypatch.setattr(maid_rsbw,'density',lambda p,*a,**k:response(p['scale']))
    pi=np.sqrt(e*e-.105**2);pf=np.sqrt(ep*ep-.105**2)
    q=2*(e*ep-pi*pf*c)-2*.105**2;w=np.sqrt(m*m+2*m*(e-ep)-q)
    jac=2*m*pi*pf/w
    fn=lambda scale:projection.outgoing_density({'scale':scale},None,{}, {},e,ep,c,**args).value
    np.testing.assert_allclose(jax.jit(fn)(2.),2*jac,rtol=1e-14)
    np.testing.assert_allclose(jax.grad(fn)(2.),jac,rtol=1e-14)


def test_native_child_failure_and_boundary_gradient_survive(monkeypatch):
    args=arguments()
    for status in (Status.INVALID_INPUT,Status.UNQUALIFIED):
        monkeypatch.setattr(maid_rsbw,'density',lambda *a,**k:response(jnp.nan,status,status))
        r=projection.outgoing_density({},None,{}, {},4.,2.,.8,**args)
        assert r.value_status==status and np.isnan(r.value)
    monkeypatch.setattr(maid_rsbw,'density',lambda *a,**k:response(1.,Status.OK,Status.UNDEFINED_DERIVATIVE))
    r=projection.outgoing_density({},None,{}, {},4.,2.,.8,**args)
    assert r.value_status==Status.OK and r.gradient_status==Status.UNDEFINED_DERIVATIVE


def test_invalid_geometry_and_physical_child_zero(monkeypatch):
    args=arguments();monkeypatch.setattr(maid_rsbw,'density',lambda *a,**k:response(0.,Status.PHYSICAL_ZERO))
    for e,ep,c in ((jnp.inf,2.,.8),(4.,.105,.8),(4.,2.,1.1)):
        r=projection.outgoing_density({},None,{}, {},e,ep,c,**args)
        assert r.value_status==Status.INVALID_INPUT and np.isnan(r.value)
    r=projection.outgoing_density({},None,{}, {},4.,2.,.8,**args)
    assert r.value_status==Status.PHYSICAL_ZERO and r.value==0


def test_finite_map_overflow_is_not_physical_zero(monkeypatch):
    args=arguments()
    monkeypatch.setattr(maid_rsbw,'density',lambda *a,**k:response(1.))
    for e,ep,c in ((1e200,5e199,.8),(1e155,5e154,.8)):
        r=projection.outgoing_density({},None,{}, {},e,ep,c,**args)
        assert r.value_status==Status.UNQUALIFIED and np.isnan(r.value)
    # Finite derived W² below zero is still an ordinary absent physical point.
    r=projection.outgoing_density({},None,{}, {},4.,5.,.8,**args)
    assert r.value_status==Status.PHYSICAL_ZERO and r.value==0

from types import SimpleNamespace
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import maid_rsbw_integrals as m,maid_xsec as point
from genie_diff_scanner.core.contracts import Status

P={'RES-EM-XSecScale':1.,'Wcut':1.7,'PionMass':.14,'EtaNMass':.547}
WP=dict(zip(m.maid_rsbw.WIDTH_KEYS,(3.,2.,4.)))
RES=point.ResonanceParameters(1.232,.12,1.,0.,0.,.3)
C=point.Constants(1/137.,.938,.940)
LC=SimpleNamespace(masses=(1.232,)*18,widths=(.12,)*18,proton_mass=.938,neutron_mass=.940,neutral_pion_mass=.135)
ARGS=dict(resonance='P33(1232)',orbital=1,hit=2212,probe=11,lepton_mass=0.,constants=C,line_constants=LC,count=16001,w_order=10,q_order=32)


def constant_child(p,res,provider,wp,e,w,q,**kwargs):
    v=jnp.ones_like(w+q);z=jnp.zeros_like(v,dtype=jnp.int32)
    return point.Result(v,v,v,z,jnp.full_like(z,Status.UNQUALIFIED))


def area(high):
    mass=C.proton_mass;e=4.;s=mass*mass+2*mass*e;a=2*mass*e/s
    low=C.neutron_mass+C.photon_test+C.small_number
    return (a*s-C.q2_min)*(high-low)-a*(high**3-low**3)/3


def test_native_lower_limit_and_live_width_cap_with_independent_area(monkeypatch):
    monkeypatch.setattr(m.maid_rsbw,'density',constant_child)
    fn=lambda x:m.regular_total(P,RES,{},WP|{m.maid_rsbw.WIDTH_KEYS[0]:x},4.,**ARGS).value
    x=jnp.asarray(3.);high=1.232+.12*x
    np.testing.assert_allclose(fn(x),area(high),rtol=3e-13)
    expected=.12*(2*C.proton_mass*4./(C.proton_mass**2+2*C.proton_mass*4.)*(C.proton_mass**2+2*C.proton_mass*4.-high*high)-C.q2_min)
    _,jvp=jax.jvp(fn,(x,),(jnp.asarray(1.),));_,pull=jax.vjp(fn,x)
    np.testing.assert_allclose([jvp,pull(jnp.asarray(1.))[0]],expected,rtol=3e-12)
    # A pion-trimmed integral would omit this strictly positive interval.
    assert C.neutron_mass+C.photon_test+C.small_number<C.proton_mass+P['PionMass']


def test_join_bound_derivative_and_tie_status(monkeypatch):
    monkeypatch.setattr(m.maid_rsbw,'density',constant_child)
    fn=lambda x:m.regular_total(P|{'Wcut':x},RES,{},WP,4.,**ARGS)
    for high in (1.35,1.4,1.45):
        np.testing.assert_allclose(fn(high).value,area(high),rtol=3e-13)
        np.testing.assert_allclose(jax.grad(lambda x:fn(x).value)(high),jax.grad(area)(high),rtol=3e-12)
    tie=fn(1.232+.12*WP[m.maid_rsbw.WIDTH_KEYS[0]])
    assert tie.value_status==Status.OK and tie.gradient_status==Status.UNDEFINED_DERIVATIVE


def test_invalid_empty_and_unsupported_chart(monkeypatch):
    monkeypatch.setattr(m.maid_rsbw,'density',constant_child)
    bad=m.regular_total(P,RES,{},WP,jnp.inf,**ARGS)
    assert bad.value_status==Status.INVALID_INPUT and jnp.isnan(bad.value)
    empty=m.regular_total(P|{'Wcut':.9},RES,{},WP,4.,**ARGS)
    assert empty.value_status==Status.PHYSICAL_ZERO and empty.value==0.
    outside=m.regular_total(P|{'Wcut':4.},RES,{},WP,4.,apply_cap=False,**ARGS)
    assert outside.value_status==Status.UNQUALIFIED and jnp.isnan(outside.value)


def test_invalid_child_precedes_unqualified(monkeypatch):
    def child(p,res,provider,wp,e,w,q,**kwargs):
        v=jnp.ones_like(w+q)
        status=jnp.where(q<.1,Status.INVALID_INPUT,jnp.where(q>.4,Status.UNQUALIFIED,Status.OK))
        return point.Result(v,v,v,status,jnp.full_like(status,Status.UNQUALIFIED))
    monkeypatch.setattr(m.maid_rsbw,'density',child)
    result=m.regular_total(P,RES,{},WP,4.,**ARGS)
    assert result.value_status==Status.INVALID_INPUT and jnp.isnan(result.value)

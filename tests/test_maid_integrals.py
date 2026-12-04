import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import maid_integrals as m,maid_xsec as point
from genie_diff_scanner.core.contracts import Status

P={'RES-EM-XSecScale':1.,'Wcut':1.6,'PionMass':.14,'EtaNMass':.547}
RES=point.ResonanceParameters(1.4,.12,1.,0.,0.,.3)
C=point.Constants(1/137.,.938,.940)
ARGS=dict(resonance='S11(1535)',orbital=0,hit=2212,probe=11,lepton_mass=0.,constants=C,w_order=8,q_order=32)


def constant_child(p,res,provider,e,w,q,**kwargs):
    value=jnp.ones_like(w+q)
    return point.Result(value,value,value,jnp.zeros_like(value,dtype=jnp.int32),jnp.full_like(value,Status.UNQUALIFIED,dtype=jnp.int32))


def area(pion,wcut):
    mass=C.proton_mass;e=4.;s=mass*mass+2*mass*e;a=2*mass*e/s;lo=mass+pion
    return (a*s-C.q2_min)*(wcut-lo)-a*(wcut**3-lo**3)/3


def test_independent_massless_area_and_moving_boundaries(monkeypatch):
    monkeypatch.setattr(point,'density',constant_child)
    fn=lambda x:m.regular_total(P|{'PionMass':x[0],'Wcut':x[1]},RES,{},4.,**ARGS).value
    x=jnp.array([.14,1.6]);actual=fn(x)
    np.testing.assert_allclose(actual,area(*x),rtol=2e-13)
    np.testing.assert_allclose(jax.grad(fn)(x),jax.grad(lambda z:area(*z))(x),rtol=2e-12)


def test_artificial_mass_cut_crossing_does_not_add_integral_derivative(monkeypatch):
    monkeypatch.setattr(point,'density',constant_child)
    fn=lambda mass:m.regular_total(P|{'Wcut':1.4},RES._replace(mass=mass),{},4.,**ARGS).value
    for mass in (1.39999,1.4,1.40001):
        value,tangent=jax.jvp(fn,(jnp.asarray(mass),),(jnp.asarray(1.),))
        _,pull=jax.vjp(fn,jnp.asarray(mass))
        np.testing.assert_allclose(value,area(.14,1.4),rtol=2e-13)
        np.testing.assert_allclose([tangent,pull(jnp.asarray(1.))[0]],0.,atol=2e-12)


def test_invalid_empty_and_unsupported_geometry(monkeypatch):
    monkeypatch.setattr(point,'density',constant_child)
    bad=m.regular_total(P,RES,{},jnp.inf,**ARGS)
    assert bad.value_status==Status.INVALID_INPUT and jnp.isnan(bad.value)
    empty=m.regular_total(P|{'Wcut':1.},RES,{},4.,**ARGS)
    assert empty.value_status==Status.PHYSICAL_ZERO and empty.value==0.
    unsupported=m.regular_total(P|{'Wcut':4.},RES,{},4.,**ARGS)
    assert unsupported.value_status==Status.UNQUALIFIED and jnp.isnan(unsupported.value)


def test_literal_pion_pseudothreshold_cannot_be_trimmed_even_with_empty_high_branch(monkeypatch):
    monkeypatch.setattr(point,'density',constant_child)
    # The native literal Kallen momentum is real below |M-mpi| as well as
    # above M+mpi. Both a nonempty and empty high branch must reject this
    # unsupported overlap instead of trimming it or calling it physical zero.
    pion=2.;w=1.;mass=C.proton_mass
    kallen=(w*w-(mass+pion)**2)*(w*w-(mass-pion)**2)
    assert kallen>0 and C.neutron_mass+C.photon_test+C.small_number<w<abs(mass-pion)
    for high in (3.2,1.):
        result=m.regular_total(P|{'PionMass':pion,'Wcut':high},RES._replace(mass=3.1),{},100.,**ARGS)
        assert result.value_status==Status.UNQUALIFIED and jnp.isnan(result.value)

"""Independent map/measure identities for restricted P33 observables."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import res_p33 as p33,res_p33_observables as obs
from genie_diff_scanner.core.contracts import Status

P={'FermiConstant':1.16639e-5,'RES-Ma':1.12,'RES-Mv':.84,'CabibboAngle':.22853207}


@pytest.mark.parametrize('mass',[0.,.1056583745,1.77686])
def test_inverse_and_independent_map_determinant(mass):
    m=.939565413;e=8.;w=1.4;q=.6
    ep,cosine=obs.from_wq2(e,w,q,nucleon_mass=m,final_mass=mass)
    mapped=obs.to_wq2(e,ep,cosine,nucleon_mass=m,final_mass=mass)
    np.testing.assert_allclose(mapped[:2],[w,q],rtol=2e-13)
    def invariants(v):
        energy,cos=v;p=jnp.sqrt(energy**2-mass**2)
        q2=2*e*(energy-p*cos)-mass**2
        return jnp.array([jnp.sqrt((e+m-energy)**2-(e**2+p**2-2*e*p*cos)),q2])
    determinant=jnp.linalg.det(jax.jacfwd(invariants)(jnp.array([ep,cosine])))
    np.testing.assert_allclose(abs(determinant),mapped[2],rtol=3e-14)


def test_constant_box_measure_and_live_bound_tangent(monkeypatch):
    monkeypatch.setattr(p33,'raw',lambda parameters,energy,w,q2,**kwargs:jnp.ones_like(q2))
    def fn(upper):return obs.supported_box(P,5.,w_bounds=(1.1,upper),q2_bounds=(.1,.3),
        current='CC',probe=14,hit=2212,w_order=6,q_order=16).value
    # The box is strictly within native phase space. Its measure is dW dQ2.
    value,tangent=jax.jvp(fn,(1.5,),(1.,));_,pullback=jax.vjp(fn,1.5)
    np.testing.assert_allclose(value,.4*.2,rtol=2e-14)
    np.testing.assert_allclose(tangent,.2,rtol=2e-14)
    np.testing.assert_allclose(pullback(1.)[0],.2,rtol=2e-14)
    jax.clear_caches()


def test_box_domain_and_zero_are_distinct():
    kw=dict(w_bounds=(1.1,1.5),q2_bounds=(.1,.3),current='CC',probe=16,hit=2212,w_order=4,q_order=4)
    result=obs.supported_box(P,.1,**kw)
    assert result.value==0 and result.value_status==Status.PHYSICAL_ZERO
    assert result.gradient_status==Status.UNQUALIFIED
    assert np.isnan(obs.supported_box(P|{'RES-Ma':jnp.nan},.1,**kw).value)
    assert np.isnan(obs.supported_box(P,5.,**(kw|{'w_bounds':(1.,1.5)})).value)
    with pytest.raises(NotImplementedError):obs.native_total(P,5.)


def test_projection_singular_endpoint_and_native_nan_remain_visible():
    kw=dict(current='CC',probe=14,hit=2212);m=p33.Constants().proton_mass
    assert np.isnan(obs.outgoing_density(P,2.,.1056583745,.3,**kw).value)
    ep,cos=obs.from_wq2(2.,1.,.2,nucleon_mass=m,final_mass=.1056583745)
    assert np.isnan(obs.outgoing_density(P,2.,ep,cos,**kw).value)
    assert obs.outgoing_density(P,2.,.01,.3,**kw).value==0


def test_fixed_q_crossing_and_tau_box_volume(monkeypatch):
    import math
    from scipy.integrate import quad
    e=5.;m=p33.Constants().proton_mass;ml=1.77686;q=1.2
    cut=float(obs.q2_boundary_w(e,q,nucleon_mass=m,final_mass=ml))
    ep=e-(cut*cut-m*m+q)/(2*m)
    cosine=(2*e*ep-q-ml*ml)/(2*e*math.sqrt(ep*ep-ml*ml))
    np.testing.assert_allclose(abs(cosine),1.,atol=4e-15)
    # Independent CM two-body kinematics determine the supported Q² width.
    root=math.sqrt(m*m+2*m*e);kin=(root*root-m*m)/(2*root)
    def width(w):
        el=(root*root+ml*ml-w*w)/(2*root)
        if el<=ml:return 0.
        pl=math.sqrt(el*el-ml*ml)
        low=2*kin*(el-pl)-ml*ml;high=2*kin*(el+pl)-ml*ml
        return max(0.,min(high,1.2)-max(low,.01))
    expected,error=quad(width,1.1,1.6,points=[cut,root-ml],epsabs=1e-13,epsrel=1e-12)
    assert error<1e-12
    monkeypatch.setattr(p33,'raw',lambda parameters,energy,w,q2,**kwargs:jnp.ones_like(q2))
    value=obs.supported_box(P,e,w_bounds=(1.1,1.6),q2_bounds=(.01,1.2),
        current='CC',probe=16,hit=2212,w_order=24,q_order=32).value
    np.testing.assert_allclose(value,expected,rtol=2e-11)
    jax.clear_caches()

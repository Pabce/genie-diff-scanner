from dataclasses import replace
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import nuclear_nieves_stationary as s,nuclear_qel_com as com
from genie_diff_scanner.models import nuclear_general as nuclear,nuclear_nieves_tensor as tensor
from genie_diff_scanner.core.contracts import Prediction,Status


def fixture():
    return s.State(.025,11.17,10.25,11.18,.22,.22,.23),com.Spec(nuclear.Target(12,6,True),14)


def test_lindhard_residual_identity_and_monotonicity():
    for mi,mf in ((.94,.939),(.939,.94),(.94,.94)):
        x=jnp.array((mi,mf,.01,.4));m=(mi+mf)/2
        u=np.geomspace(max(.001,(1e-5-mi*mi+mf*mf)/(2*mi)),3.,101)
        transfer=2*mi*u+mi*mi-mf*mf;dq=np.sqrt(u*u+transfer)
        g=(-u+dq*np.sqrt(1+4*m*m/transfer))/2
        expected=np.stack((np.sqrt(m*m+.4**2)-np.sqrt(m*m+.01**2)-u-2*np.pi*1e-6/m**2*dq,
                           g-np.sqrt(m*m+.01**2)-2*np.pi*1e-6/m**2*dq),axis=-1)
        got=np.asarray(jax.vmap(lambda z:s._residuals(x,z))(jnp.asarray(u)))
        np.testing.assert_allclose(got,expected,rtol=2e-11,atol=6e-16)
        assert np.all(np.diff(got,axis=0)<0)


@pytest.mark.parametrize('which,x',[(0,(.94,.939,.22,.4)),(1,(.94,.939,0.,0.))])
def test_unique_unsquared_root_and_implicit_derivative(which,x):
    x=jnp.asarray(x);fn=s._root1 if which==0 else s._root2
    f=lambda z:fn(z,jnp.asarray(.001),jnp.asarray(3.))
    value=float(f(x));assert .001<value<3.
    assert abs(float(s._residuals(x,value)[which]))<3e-16
    ad=np.asarray(jax.jacfwd(f)(x));assert np.isfinite(ad).all()
    for i in range(4):
        h=2e-6 if i<2 else 2e-5;d=np.eye(4)[i]*h
        fd=(float(f(x-2*d))-8*float(f(x-d))+8*float(f(x+d))-float(f(x+2*d)))/(12*h)
        np.testing.assert_allclose(ad[i],fd,rtol=3e-6,atol=2e-9)
    _,jvp=jax.jvp(f,(x,),(jnp.array((.1,-.2,.3,-.4)),));_,pull=jax.vjp(f,x)
    np.testing.assert_allclose(jvp,jnp.dot(pull(1.)[0],jnp.array((.1,-.2,.3,-.4))),rtol=2e-13,atol=1e-14)


def test_stationary_physical_map_and_support_match_independent_native_predicates():
    state,spec=fixture();spec=replace(spec,do_pauli=False)
    for probe in (14,-14):
        spec=replace(spec,probe_pdg=probe,target=nuclear.Target(12,6,probe>0))
        for first,second in ((.22,.4),(0.,0.),(.01,.01)):
            region=s.support(state,spec,2.,lindhard_kf_initial=first,lindhard_kf_final=second)
            assert region.valid
            cs=jnp.linspace(-.997,.997,101)
            k=jax.vmap(lambda c:com.kinematics(state.fixed(),spec,2.,c,.71))(cs)
            mi=.939565413 if probe>0 else .938272081;mf=.938272081 if probe>0 else .939565413
            u=np.asarray(k.recoil[:,3])-mi;dq=np.linalg.norm(np.asarray(k.recoil[:,:3]),axis=1)
            np.testing.assert_allclose(k.q2,2*region.bound_energy*u+region.q2_offset,rtol=3e-13,atol=1e-14)
            qt=dq*dq-u*u;mask=(u>0)&(qt>1e-6)&(np.asarray(k.q2)>=np.asarray(k.q2_low))&(np.asarray(k.q2)<=np.asarray(k.q2_high))
            pol=jax.vmap(lambda a,b:tensor.imaginary_lindhard(a,b,first,second,(mi+mf)/2,is_neutrino=probe>0))(jnp.asarray(u),jnp.asarray(dq))
            mask &= np.asarray(pol.imaginary)<=1e-6
            expected=bool(region.nonempty)&(u>float(region.low))&(u<float(region.high))
            np.testing.assert_array_equal(mask,expected)


def test_constant_measure_and_active_lower_boundary_derivative(monkeypatch):
    def constant(*args,**kwargs):
        return Prediction(jnp.array([1.]),jnp.array([Status.OK]),jnp.array([Status.OK]),jnp.array([jnp.nan]))
    monkeypatch.setattr(s.point,'differential',constant)
    state,spec=fixture();spec=replace(spec,do_pauli=False)
    fn=lambda k:s.integral({},state,spec,2.,lindhard_kf_initial=.22,lindhard_kf_final=k,order=8,coordinate='linear_q2').total
    k=.4;value,ad=jax.value_and_grad(fn)(k);region=s.support(state,spec,2.,lindhard_kf_initial=.22,lindhard_kf_final=k)
    assert region.active_roots[0]
    expected=4*np.pi*region.bound_energy*(region.high-region.low)/region.q2_slope
    np.testing.assert_allclose(value,expected,rtol=2e-14)
    h=1e-5;fd=(fn(k+h)-fn(k-h))/(2*h);np.testing.assert_allclose(ad,fd,rtol=2e-8)
    result=s.integral({},state,spec,2.,lindhard_kf_initial=.22,lindhard_kf_final=k,order=8)
    assert int(result.gradient_status[0])==Status.UNQUALIFIED and np.isnan(result.errors[0])


def test_static_scope_invalid_inputs_and_subthreshold_zero(monkeypatch):
    state,spec=fixture()
    with pytest.raises(NotImplementedError):s.support(state,replace(spec,binding_mode='OnShell'),2.,lindhard_kf_initial=.2,lindhard_kf_final=.2)
    with pytest.raises(TypeError):s.support(state.fixed(),spec,2.,lindhard_kf_initial=.2,lindhard_kf_final=.2)
    bad=s.support(state,spec,2.,lindhard_kf_initial=jnp.inf,lindhard_kf_final=.2)
    assert not bad.valid and jnp.isnan(bad.low)
    def constant(*args,**kwargs):return Prediction(jnp.array([1.]),jnp.array([Status.OK]),jnp.array([Status.OK]),jnp.array([jnp.nan]))
    monkeypatch.setattr(s.point,'differential',constant)
    fn=lambda e:s.integral({},state,replace(spec,probe_pdg=16),e,lindhard_kf_initial=.2,lindhard_kf_final=.2,order=4).total
    value,grad=jax.value_and_grad(fn)(.2);assert value==grad==0.
    result=s.integral({},state,spec,2.,lindhard_kf_initial=jnp.inf,lindhard_kf_final=.2,order=4)
    assert result.value_status[0]==Status.INVALID_INPUT and jnp.isnan(result.total)


def test_active_child_failure_is_not_hidden_by_quadrature(monkeypatch):
    state,spec=fixture()
    def child(*args,**kwargs):return Prediction(jnp.array([1.]),jnp.array([Status.UNQUALIFIED]),jnp.array([Status.UNQUALIFIED]),jnp.array([jnp.nan]))
    monkeypatch.setattr(s.point,'differential',child)
    result=s.integral({},state,spec,2.,lindhard_kf_initial=.2,lindhard_kf_final=.2,order=4)
    assert result.value_status[0]==Status.UNQUALIFIED and jnp.isnan(result.total)


def test_mixed_invalid_and_unqualified_children_preserve_invalid_precedence(monkeypatch):
    state,spec=fixture()
    def child(parameters,state,spec,energy,cosine,phi,**kwargs):
        status=jnp.where(cosine==.23,Status.OK,
            jnp.where(cosine<0,Status.INVALID_INPUT,Status.UNQUALIFIED))
        return Prediction(jnp.array([1.]),jnp.atleast_1d(status),
                          jnp.atleast_1d(status),jnp.array([jnp.nan]))
    monkeypatch.setattr(s.point,'differential',child)
    result=s.integral({},state,spec,2.,lindhard_kf_initial=.2,lindhard_kf_final=.2,
                      order=8,coordinate='linear_q2')
    assert result.value_status[0]==Status.INVALID_INPUT
    assert result.gradient_status[0]==Status.INVALID_INPUT and jnp.isnan(result.total)

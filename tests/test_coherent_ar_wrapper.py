"""Independent invariant and wrapper validity/measure contracts."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import coherent_ar_wrapper as m,coherent_ar
from genie_diff_scanner.core.contracts import Status

C=m.Constants(.938918747,.13957,.1349768,1e-8,2.568e27)


def test_lepton_four_vector_invariant_and_zero_momentum_endpoint():
    energy=2.;mass=.105658
    for el,theta in ((.65,.12),(1.2,2.3),(mass,.9)):
        x,y,q2=jax.jit(lambda:m.kinematics(energy,el,theta,lepton_mass=mass,constants=C))()
        expected=2*energy*(el-np.sqrt(max(el*el-mass*mass,0))*np.cos(theta))-mass*mass
        np.testing.assert_allclose(q2,expected,rtol=3e-14,atol=2e-15)
        np.testing.assert_allclose(q2,2*C.nucleon_mass*energy*x*y,rtol=3e-14)


def test_neutral_threshold_does_not_replace_charged_pion_y_opening():
    energy=.137;target_mass=11.18
    neutral_threshold=C.neutral_pion_mass+C.neutral_pion_mass**2/(2*target_mass)
    assert energy>neutral_threshold and energy<C.pion_mass
    accepted,*_=m.support(energy,.0001,.1,target_mass=target_mass,lepton_mass=0.,current='NC',constants=C)
    assert not bool(accepted)


def test_invalid_child_cannot_be_hidden_outside_wrapper_support(monkeypatch):
    def child(*args,**kwargs):
        return coherent_ar.Result(jnp.nan,jnp.zeros(4,dtype=jnp.complex128),Status.INVALID_INPUT,Status.INVALID_INPUT)
    monkeypatch.setattr(m.coherent_ar,'density',child)
    result=m.density(.1,.05,.12,.18,.7,target_mass=11.18,lepton_mass=0.,wrapper_constants=C,
                     direct_lepton_mass=0.,current='NC')
    assert int(result.value_status)==Status.INVALID_INPUT and np.isnan(result.value)


def test_polar_measure_contains_both_solid_angle_jacobians(monkeypatch):
    monkeypatch.setattr(m.coherent_ar,'density',lambda *a,**k:coherent_ar.Result(jnp.asarray(2.),jnp.zeros(4,dtype=jnp.complex128),Status.OK,Status.UNQUALIFIED))
    options=dict(target_mass=11.18,lepton_mass=0.,wrapper_constants=C,direct_lepton_mass=0.,current='NC')
    point=(1.,.65,.12,.18,.7)
    direct=m.density(*point,**options);angular=m.density(*point,measure='polar_integrand',**options)
    assert direct.value_status==Status.OK
    np.testing.assert_allclose(angular.value/direct.value,2*np.pi*np.sin(point[2])*np.sin(point[3]),rtol=2e-15)
    assert angular.gradient_status==Status.UNQUALIFIED

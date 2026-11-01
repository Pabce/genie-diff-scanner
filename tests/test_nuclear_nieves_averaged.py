"""Structural moment identities; independent native qualification is separate."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from diff_xsec.models import nuclear_nieves_averaged as model,nuclear_nieves_tensor as ordinary

K=np.asarray([2.,.4,.5,np.sqrt(4-.4**2-.5**2)])
L=np.asarray([1.2,.3,-.2,np.sqrt(1.2**2-.105**2-.3**2-.2**2)])
FF=(.7,2.1,-1.1,-2.)


def test_zero_variance_stationary_moments_recover_ordinary_tensor():
    mass=1.;q0=.2;dq=np.sqrt(q0*q0+2*mass*q0)
    for sign in (-1,1):
        options=dict(probe_sign=sign,polarization=(.8,.9,1.2))
        expected=ordinary.contraction(K,(mass,0.,0.,0.),L,q0,dq,mass,FF,**options)
        actual=model.contraction(K,L,q0,dq,mass,FF,mass,mass*mass,**options)
        assert bool(actual.valid)
        np.testing.assert_allclose(actual.elements,expected.elements,rtol=2e-15,atol=2e-14)
        np.testing.assert_allclose(actual.value,expected.value,rtol=2e-15,atol=2e-14)


def test_tensor_is_affine_in_supplied_average_moments():
    def evaluate(x):
        result=model.contraction(K,L,.2,.6,.939,FF,*x,probe_sign=1,polarization=(.8,.9,1.2))
        return jnp.concatenate((result.elements,jnp.atleast_1d(result.value)))
    center=jnp.asarray((.97,.95));delta=jnp.asarray((.013,-.017))
    expected=(evaluate(center+delta)-evaluate(center-delta))/2
    _,ad=jax.jvp(evaluate,(center,),(delta,))
    np.testing.assert_allclose(ad,expected,rtol=2e-13,atol=2e-13)
    cotangent=jnp.arange(1.,8.);reverse=jax.grad(lambda x:jnp.vdot(evaluate(x),cotangent))(center)
    np.testing.assert_allclose(jnp.vdot(ad,cotangent),jnp.vdot(delta,reverse),rtol=2e-14)


def test_malformed_moments_rejected_without_clamping_signed_transverse_moment():
    for moments in ((jnp.nan,1.),(1.,jnp.inf)):
        actual=model.contraction(K,L,.2,.6,.939,FF,*moments,probe_sign=1)
        assert not bool(actual.valid) and np.isnan(actual.value)
    # Real finite supplied moments can give a negative transverse square in the
    # literal algebra. This dependency must not invent an occupation clamp.
    signed=model.contraction(K,L,.2,.6,.939,FF,.2,.1,probe_sign=1)
    assert bool(signed.valid) and np.isfinite(signed.value)

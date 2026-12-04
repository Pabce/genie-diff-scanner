import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import maid_rsbw as m,res_weak
from genie_diff_scanner.core.contracts import Status
P=dict(zip(m.WIDTH_KEYS,(6.,4.,2.)));C=res_weak.Constants();COUNTS=res_weak.normalization_counts(P,C)


def test_native_maid_delta_cap_is_not_the_rs_else_chain_cap():
    # IR0 gets6 widths in MAID, independently of the general4-width control.
    w=C.masses[0]+5*C.widths[0]
    result=m.line_shape(P,w,1.232,resonance=0,count=COUNTS[0],constants=C)
    assert result.value_status==Status.OK and result.value>0
    assert result.cap==C.masses[0]+6*C.widths[0]
    exact=m.line_shape(P,result.cap,1.232,resonance=0,count=COUNTS[0],constants=C)
    assert exact.value>0 and exact.gradient_status==Status.UNDEFINED_DERIVATIVE
    after=m.line_shape(P,jnp.nextafter(result.cap,jnp.inf),1.232,resonance=0,count=COUNTS[0],constants=C)
    assert after.value_status==Status.PHYSICAL_ZERO and after.value==0


def test_independent_maid_mass_correction_and_live_norm_derivative():
    fn=lambda mass:m.line_shape(P,1.3,mass,resonance=0,count=COUNTS[0],constants=C).value
    mass=1.232;np.testing.assert_allclose(jax.grad(fn)(mass),-2*fn(mass)/mass,rtol=2e-14)
    x=jnp.asarray([P[k] for k in m.WIDTH_KEYS]);f=lambda v:m.line_shape(dict(zip(m.WIDTH_KEYS,v)),1.3,mass,resonance=0,count=COUNTS[0],constants=C).value
    direction=jnp.array([.01,.02,.03]);_,t=jax.jvp(f,(x,),(direction,));_,pull=jax.vjp(f,x)
    np.testing.assert_allclose(t,jnp.dot(pull(jnp.array(1.))[0],direction),rtol=2e-13)
    np.testing.assert_allclose(jax.grad(f)(x)[1:],0.,atol=0)


def test_malformed_or_stale_normalization_does_not_become_zero_above_cap():
    bad=m.line_shape(P|{m.WIDTH_KEYS[0]:jnp.nan},10.,1.232,resonance=0,count=COUNTS[0],constants=C)
    assert bad.value_status==Status.INVALID_INPUT and jnp.isnan(bad.value)
    stale=m.line_shape(P|{m.WIDTH_KEYS[0]:7.},10.,1.232,resonance=0,count=COUNTS[0],constants=C)
    assert stale.value_status==Status.UNQUALIFIED and jnp.isnan(stale.value)

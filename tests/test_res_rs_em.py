import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.core.contracts import Status
from genie_diff_scanner.models import res_rs_em as m,res_weak

P={key:1. for key in m.PARAMETERS}
P.update({'RES-Omega':1.05,'RES-Mv':.84,'RES-Ma':1.12,'RES-Zeta':.76338,'Wcut':3.,'MaxNWidthForN0Res':6.,'MaxNWidthForGNRes':4.,'MaxNWidthForN2Res':2.})
C=m.Constants();COUNTS=res_weak.normalization_counts(P,C)
ARGS=dict(hit=2212,probe=11,lepton_mass=.0005109989461,resonance=0,counts=COUNTS,constants=C)


def test_charge_sign_and_exact_linear_normalization():
    fn=lambda p:m.density(p,4.,1.3,.2,**ARGS)
    a=fn(P);b=m.density(P,4.,1.3,.2,**(ARGS|{'probe':-11}))
    assert a.value_status==Status.OK and a.value>0
    np.testing.assert_array_equal(a.value,b.value)
    np.testing.assert_allclose(fn(P|{'RES-EM-XSecScale':2.}).value,2*a.value,rtol=1e-15)


def test_loaded_inactive_weak_controls_and_live_vector_factor():
    names=('RES-CC-XSecScale','RES-NC-XSecScale','RES-Zeta','RES-Ma','WeinbergAngle','CKM-Vud')
    fn=lambda x:m.density(P|dict(zip(names,x)),4.,1.3,.2,**ARGS).value
    x=jnp.asarray([P[k] for k in names]);np.testing.assert_array_equal(jax.jacfwd(fn)(x),jnp.zeros(6))
    assert jax.grad(lambda mv:m.density(P|{'RES-Mv':mv},4.,1.3,.2,**ARGS).value)(.84)>0


def test_rs_else_chain_cap_and_invalid_vs_physical_zero():
    # IR0's native general cap is stricter than its own N0 cap.
    assert m.density(P,4.,1.8,.2,**ARGS).value_status==Status.PHYSICAL_ZERO
    assert C.masses[0]+P['MaxNWidthForGNRes']*C.widths[0]<1.8<C.masses[0]+P['MaxNWidthForN0Res']*C.widths[0]
    assert m.density(P,4.,1.3,.001,**ARGS).value_status==Status.PHYSICAL_ZERO
    bad=m.density(P|{'RES-Omega':jnp.nan},4.,1.8,.2,**ARGS)
    assert bad.value_status==Status.INVALID_INPUT and jnp.isnan(bad.value)

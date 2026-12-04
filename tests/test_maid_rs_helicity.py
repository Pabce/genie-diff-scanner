import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import maid_rs_helicity as m
from genie_diff_scanner.core.contracts import Status

P=dict(DeltaMass=1.232,RSVectorMass=.84,**{'RES-Omega':1.05,'RES-Zeta':.76338,'RSOriginalPhase':-1.})
OPTIONS=dict(resonance='P33(1232)',neutron=False,source='RSOriginalP33',pole_mass=1.233,alpha=1/137.)


def test_native_lab_to_star_ratio_and_phase():
    lab=m.compute(P,1.5,.6,.94,**OPTIONS).values
    star=m.compute(P,1.5,.6,.94,q_convention='QStar',**OPTIONS).values
    np.testing.assert_allclose(star,lab*.94/1.5,rtol=2e-14,atol=0)
    changed=m.compute(dict(P,RSOriginalPhase=.5),1.5,.6,.94,**OPTIONS).values
    np.testing.assert_allclose(changed,-.5*lab,rtol=0,atol=0)


def test_p33_missing_provider_is_distinct_from_invalid():
    missing=m.compute(P,1.5,.6,.94,**(OPTIONS|dict(resonance='D13(1520)')))
    assert not missing.native_valid and missing.value_status==Status.UNQUALIFIED
    np.testing.assert_array_equal(missing.values,jnp.zeros(9))
    invalid=m.compute(dict(P,RSVectorMass=-1.),1.5,.6,.94,**OPTIONS)
    assert invalid.value_status==Status.INVALID_INPUT and jnp.all(jnp.isnan(invalid.values))


def test_rs_full_has_live_omega_but_inactive_p33_scalars():
    options=OPTIONS|dict(source='RSOriginal',resonance='D13(1520)')
    fn=lambda x:m.compute(dict(zip(m.PARAMETERS,x)),1.5,.6,.94,**options).values
    jac=jax.jacfwd(fn)(jnp.array([P[key] for key in m.PARAMETERS]))
    np.testing.assert_array_equal(jac[:,[0,3,4]],jnp.zeros((9,3)))
    assert jnp.any(jac[:,1]!=0) and jnp.any(jac[:,2]!=0)


def test_full_rs_parity_and_real_photon_scalar():
    for name,parity in zip(m.res_em.NAMES,m.PARITY):
        result=m.compute(P,1.5,0.,.94,**(OPTIONS|dict(source='RSOriginal',resonance=name)))
        assert result.native_valid and result.value_status==Status.OK
        a=result.values
        np.testing.assert_array_equal(a[jnp.array([4,6,8])],parity*a[jnp.array([3,5,7])])
        assert a[2]==0

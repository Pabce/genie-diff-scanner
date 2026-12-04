import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import maid_rs_nuclear as n,maid_rs_xsec as f
from genie_diff_scanner.core.contracts import Target,Status
from test_maid_rs_xsec import P,MODEL,RES,C,ARGS


def test_asymmetric_nuclear_species_transport_and_reverse_product():
    target=Target(1000180400,40,18)
    for hit,count in ((2212,18),(2112,22)):
        kwargs=ARGS|{'hit':hit,'probe':-13,'lepton_mass':.1056583745,'source':'RSOriginal'}
        fn=lambda scale:n.density(MODEL|{'RES-EM-XSecScale':scale},RES,P,4.,1.5,.3,target=target,**kwargs).value
        child=f.density(MODEL,RES,P,4.,1.5,.3,**kwargs)
        np.testing.assert_array_equal(fn(1.),count*child.value)
        _,jvp=jax.jvp(fn,(1.,),(.3,));_,pull=jax.vjp(fn,1.)
        np.testing.assert_allclose(jvp,.3*count*child.value,rtol=2e-14)
        np.testing.assert_allclose(pull(.7)[0],.7*count*child.value,rtol=2e-14)


def test_nuclear_provider_zero_invalid_and_overflow_are_distinct():
    target=Target(1000260560,56,26)
    missing=n.density(MODEL,RES,P,4.,1.5,.3,target=target,**(ARGS|{'resonance':'D13(1520)'}))
    invalid=n.density(MODEL,RES,P|{'RSVectorMass':jnp.nan},4.,1.5,.3,target=target,**ARGS)
    assert missing.value_status==Status.PHYSICAL_ZERO and missing.value==0
    assert invalid.value_status==Status.INVALID_INPUT and jnp.isnan(invalid.value)
    huge=f.Result(jnp.asarray(1e308),0.,0.,Status.OK,Status.UNQUALIFIED)
    result=n._scaled(huge,26)
    assert result.value_status==Status.UNQUALIFIED and jnp.isnan(result.value)

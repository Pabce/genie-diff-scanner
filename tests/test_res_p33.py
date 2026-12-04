"""Small independent identities for the literal P33 development profile."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import res_p33 as m
from genie_diff_scanner.core.contracts import Status

P={'FermiConstant':1.16639e-5,'RES-Ma':1.12,'RES-Mv':.84,'CabibboAngle':.22853207}


def test_exact_overall_couplings_and_species_count():
    def raw(p):return m.raw(p,2.,1.233,.2,nucleon_mass=m.Constants().proton_mass)
    value=raw(P)
    np.testing.assert_allclose(raw(P|{'FermiConstant':2*P['FermiConstant']}),4*value,rtol=3e-15)
    np.testing.assert_allclose(raw(P|{'CabibboAngle':0.})*np.cos(P['CabibboAngle'])**2,value,rtol=3e-15)
    kwargs=dict(current='CC',probe=14,hit=2212)
    one=m.density(P,2.,1.233,.2,**kwargs)
    seven=m.density(P,2.,1.233,.2,scattering_centers=7,**kwargs)
    np.testing.assert_allclose(seven.value,7*one.value,rtol=3e-15)
    assert one.gradient_status==Status.UNQUALIFIED
    # A free PDG target has native Z=N=0 unless assume-free is set.
    assert m.density(P,2.,1.233,.2,scattering_centers=0,**kwargs).value==0
    assert np.isnan(m.density(P,2.,1.,.2,scattering_centers=0,**kwargs).value)


def test_native_sign_and_current_are_inactive_inside_shared_support():
    # This describes the literal owning implementation, not a physics repair.
    values=[m.density(P,2.,1.233,.2,current=current,probe=probe,hit=2212).value
            for current in ('CC','NC') for probe in (14,-14)]
    np.testing.assert_array_equal(values,np.full(4,values[0]))


def test_zero_support_does_not_mask_invalid_input_or_native_nan():
    fn=jax.jit(lambda p,e:m.density(p,e,1.233,.2,current='CC',probe=16,hit=2212))
    result=fn(P,.1)
    assert result.value==0 and result.value_status==Status.PHYSICAL_ZERO
    assert all(float(x)==0 for x in jax.grad(lambda p:fn(p,.1).value)(P).values())
    assert np.isnan(fn(P|{'RES-Ma':jnp.nan},.1).value)
    undefined=m.density(P,2.,1.,.2,current='CC',probe=14,hit=2212)
    assert np.isnan(undefined.value) and undefined.value_status==Status.UNQUALIFIED


def test_strict_native_pauli_join_is_not_silently_continued():
    # Exact binary fixture: pion momentum=q*=3/4 and 2qF=3/2.
    # All three native strict comparisons are false at this first join.
    assert m.pauli(0.,2.,1.,pion_mass=0.,fermi_momentum=.75)==0


def test_native_running_width_string_precedence():
    opts=dict(nucleon_mass=m.Constants().proton_mass)
    a=m.raw(P,2.,1.3,.2,running_gamma='Hagiwara-Galster',**opts)
    b=m.raw(P,2.,1.3,.2,running_gamma='Hagiwara',**opts)
    np.testing.assert_array_equal(a,b)
    np.testing.assert_array_equal(m.raw(P,2.,1.3,.2,running_gamma='unrecognized',**opts),m.raw(P,2.,1.3,.2,**opts))

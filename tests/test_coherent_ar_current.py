import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import coherent_ar as model,coherent_ar_current as current,coherent_ar_eikonal as eikonal
from genie_diff_scanner.models.coherent_ar_diagrams import diagram_polynomials
from genie_diff_scanner.models.coherent_ar_bessel import j0_j1


def constants():
    return current.Constants(eikonal.Constants(.19733,4.75811456443521,.7072932650889372,
                             6.243348705214615,.17,2.13),1.,.84,1.28,.73,1.267,-1.21,2.,.093/.19733,.47717921300065247)


def test_four_diagrams_are_complex_linear_in_distorted_wave():
    c=constants();q0,q1,q3=.3,.7,.4
    args=current.form_factors(q0*q0-q1*q1-q3*q3,pion_mass=c.optical.charged_pion_mass,constants=c,current='CC')
    for name,value in [('mn',c.optical.nucleon_mass),('mdel',c.optical.delta_mass),('q0',q0),('q1',q1),('q3',q3)]:
        args[name]=value
        for power in range(2,6 if name=='q0' else 5 if name in ('q1','q3') else 4):args[name+str(power)]=value**power
    args.update(I=1j,twoI=2j,bej0=.73,uwavefunc=.3+.8j,ppi1d=.1-.2j,ppi2d=.4+.1j,ppi3d=-.2+.6j)
    values=diagram_polynomials(**args);scale=.2+.7j
    varied=dict(args)
    for name in ('uwavefunc','ppi1d','ppi2d','ppi3d'):varied[name]*=scale
    np.testing.assert_allclose(diagram_polynomials(**varied),values*scale,rtol=3e-14,atol=2e-10)


def test_leptonic_contraction_is_invariant_under_global_current_phase():
    j=jnp.array([.7+.3j,-.2+.1j,.9-.5j,.4+.2j]);q=jnp.array([.5,-.4,0.,.8])
    for sign in (-1,1):
        original=model._contract(j,q,2.,probe_sign=sign)
        changed=model._contract(j*jnp.exp(.73j),q,2.,probe_sign=sign)
        np.testing.assert_allclose(changed,original,rtol=3e-14,atol=2e-13)


def test_nc_changes_only_vector_form_factors():
    c=constants();cc=current.form_factors(-.4,pion_mass=c.optical.charged_pion_mass,constants=c,current='CC');nc=current.form_factors(-.4,pion_mass=c.optical.charged_pion_mass,constants=c,current='NC')
    for key in ('C5a','C4a','C6a','FA','FP'):np.testing.assert_allclose(nc[key],cc[key],rtol=0,atol=0)
    for key in ('C3v','C4v','F1','F2'):np.testing.assert_allclose(nc[key],cc[key]*(1-2*c.sin_weinberg**2),rtol=3e-15)


def test_bessel_parity_and_regular_zero_derivative():
    x=jnp.array([0.,.1,2.,7.9,8.,12.,100.]);p=j0_j1(x);n=j0_j1(-x)
    np.testing.assert_array_equal(p[0],n[0]);np.testing.assert_array_equal(p[1],-n[1])
    assert jax.grad(lambda t:j0_j1(t)[0])(0.)==0
    np.testing.assert_allclose(jax.grad(lambda t:j0_j1(t)[1])(0.),.5,atol=1e-9)

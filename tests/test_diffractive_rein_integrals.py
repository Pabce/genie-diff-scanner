"""Exact Q² contraction and explicit diffraction total-profile domains."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.core.contracts import Status
from genie_diff_scanner.models import diffractive_rein_integrals as m
from test_diffractive_rein import fixture


def test_axial_integral_matches_independent_gaussian_and_endpoint_terms():
 z,w=np.polynomial.legendre.leggauss(128)
 for ma,lo,hi in [(1.1,.0001,4.),(.4,.1,1.7),(2.,1.,1.00000001)]:
  q=lo+(hi-lo)*(z+1)/2;weights=w*(hi-lo)/2;expected=np.dot(weights,(ma*ma/(ma*ma+q))**2)
  np.testing.assert_allclose(m.axial_q2_integral(ma,lo,hi),expected,rtol=3e-14)
  dm,dl,dh=jax.grad(m.axial_q2_integral,argnums=(0,1,2))(ma,lo,hi)
  np.testing.assert_allclose(dm,np.dot(weights,4*ma**3*q/(ma*ma+q)**3),rtol=3e-14)
  np.testing.assert_allclose(dl,-(ma*ma/(ma*ma+lo))**2,rtol=3e-14)
  np.testing.assert_allclose(dh,(ma*ma/(ma*ma+hi))**2,rtol=3e-14)


def test_zero_energy_integral_and_gradients(fixture):
 p,o=fixture;fn=jax.jit(lambda pp:m.integral(pp,0.,t_order=3,p_order=3,**o).value)
 assert fn(p)==0
 assert all(float(v)==0 for v in jax.grad(fn)(p).values())


def test_explicit_independent_cap_coincidence(fixture):
 p,o=fixture;p=p|{'integrator::DFR-t-max':p['phase::DFR-t-max']}
 result=m.integral(p,3.,shared_tmax=False,t_order=3,p_order=3,**o)
 assert result.value_status==Status.OK and result.gradient_status==Status.UNDEFINED_DERIVATIVE


def test_positive_pion_chart_rejects_unrepresented_negative_energy_branch(fixture):
 p,o=fixture;p=p|{'phase::DFR-t-max':jnp.asarray(1.)}
 result=m.integral(p,3.,t_order=3,p_order=3,**o)
 assert result.value_status==Status.UNQUALIFIED and jnp.isnan(result.value)


def test_input_invalidity_is_not_an_integrated_zero(fixture):
 p,o=fixture
 result=m.integral(p|{'DFR-Ma':jnp.nan},0.,t_order=3,p_order=3,**o)
 assert result.value_status==Status.INVALID_INPUT and jnp.isnan(result.value)


def test_raw_integral_withholds_general_gradient_certificate(fixture):
 p,o=fixture
 result=m.integral(p,3.,t_order=3,p_order=3,**o)
 assert result.value_status==Status.OK and result.gradient_status==Status.UNQUALIFIED

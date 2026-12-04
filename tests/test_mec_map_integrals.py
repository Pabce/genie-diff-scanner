from dataclasses import replace
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import mec_nieves as m,mec_nieves_integrals as plain,mec_map_integrals as mapped
from genie_diff_scanner.core.contracts import Status
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
from test_mec_nieves import setup


def test_constant_map_matches_unscaled_measure_and_moving_cut_has_flux():
    bundle,profile,p=setup();with_map=replace(profile,scale_vs_w=True)
    bounds=(.2217,.2431,.4613,.4877);rule=gauss_legendre(6)
    def parameters(cut,default):
        return {**p,'MECScaleVsW-LowerLimitQ0':jnp.array([cut,cut]),'MECScaleVsW-LowerLimitQ3':jnp.array([.1,.9]),
            'MECScaleVsW-Default-Weight':default,'MECScleVsW-LowerLimit-Weight':1.,'MECScleVsW-UpperLimit-Weight':1.}
    fn=jax.jit(lambda cut,default:mapped.integral_q0_q3(bundle,with_map,parameters(cut,default),1.,bounds,rule,rule).total)
    ordinary=plain.integral_q0_q3(bundle,profile,p,1.,bounds,rule).total
    np.testing.assert_allclose(fn(.232,1.),ordinary,rtol=2e-12)
    actual=jax.grad(lambda cut:fn(cut,.5))(.232)
    q0=.232;t=1.-q0-profile.final_mass;k=jnp.sqrt(t*t+2*profile.final_mass*t)
    q3=bounds[2]+(bounds[3]-bounds[2])*rule.nodes
    def density(r):
        cosine=(1.+k*k-r*r)/(2*k)
        return m.differential(bundle,profile,p,1.,t,cosine).total*r/k
    expected=-.5*(bounds[3]-bounds[2])*jnp.dot(rule.weights,jax.vmap(density)(q3))
    np.testing.assert_allclose(actual,expected,rtol=2e-10,atol=1e-26)
    for h in (2e-5,1e-5):np.testing.assert_allclose(actual,(fn(.232+h,.5)-fn(.232-h,.5))/(2*h),rtol=2e-8)


def test_optional_map_bad_topology_is_invalid_even_outside_support():
    bundle,profile,p=setup();profile=replace(profile,scale_vs_w=True)
    p.update({'MECScaleVsW-LowerLimitQ0':jnp.array([.1,.2]),'MECScaleVsW-LowerLimitQ3':jnp.array([.9,.1]),'MECScaleVsW-Default-Weight':1.})
    rule=gauss_legendre(2)
    result=mapped.integral_q0_q3(bundle,profile,p,.05,(.1,.2,.3,.4),rule,rule)
    assert result.value_status[0]==Status.INVALID_INPUT and np.isnan(result.total)


def test_duplicate_configured_w_keys_reject_full_xml_derivative_claim():
    bundle,profile,p=setup();profile=replace(profile,scale_vs_w=True)
    p.update({'MECScaleVsW-LowerLimitQ0':jnp.array([.1,.2]),'MECScaleVsW-LowerLimitQ3':jnp.array([.1,.9]),'MECScaleVsW-Default-Weight':1.,
        'MECScaleVsW-WValues':jnp.array([1.05,1.05]),'MECScaleVsW-Weights':jnp.array([.8,1.2])})
    rule=gauss_legendre(2)
    result=jax.jit(lambda:mapped.integral_q0_q3(bundle,profile,p,1.,(.22,.24,.46,.49),rule,rule))()
    assert result.value_status[0]==Status.OK and np.isfinite(result.total)
    assert result.gradient_status[0]==Status.UNDEFINED_DERIVATIVE


def test_root_capacity_overflow_is_explicit_not_silent_boundary_loss():
    bundle,profile,p=setup();profile=replace(profile,scale_vs_w=True)
    p.update({'MECScaleVsW-LowerLimitQ0':jnp.array([.2,.3]),'MECScaleVsW-LowerLimitQ3':jnp.array([.1,.9]),'MECScaleVsW-Default-Weight':1.})
    rule=gauss_legendre(2)
    result=jax.jit(lambda:mapped.integral_q0_q3(bundle,profile,p,1.,(.22,.26,.2,.8),rule,rule,root_capacity=1))()
    assert result.value_status[0]==Status.UNQUALIFIED and np.isnan(result.total)

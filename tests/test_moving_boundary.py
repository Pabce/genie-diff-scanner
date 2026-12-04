import math
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.numerics.moving_boundary import (
    gauss_legendre, interval_integral, split_integral, OK, TOPOLOGY_BOUNDARY, INVALID_DOMAIN,
)
from genie_diff_scanner.numerics.join_prototype import (
    Parameters, joined_integral, normalized_bin, bin_value_and_grad, low_shape, high_shape,
)


def analytic_integral(p, lo, hi):
    """Independent closed-form Python/math reference, no JAX quadrature."""
    c = min(max(p.wcut, lo), hi)
    res = (math.atan((c-p.mass)/p.width)-math.atan((lo-p.mass)/p.width))/math.pi
    expint = lambda a,b: (math.exp(-p.slope*a)-math.exp(-p.slope*b))/p.slope
    return p.res_scale*res + p.dis_scale*(p.nrb_scale*p.suppression*expint(lo,c)+expint(c,hi))


def analytic_bin(p, lo=1.4, hi=1.9):
    return p.total_rate*analytic_integral(p,lo,hi)/analytic_integral(p,1.08,2.2)


@pytest.mark.parametrize('cut',[0.9,1.2,1.7,2.1,2.4])
def test_value_and_boundary_derivative(cut):
    p=Parameters(wcut=cut);rule=gauss_legendre(96)
    result=joined_integral(p,1.08,2.2,rule)
    assert result.status==OK
    np.testing.assert_allclose(result.value,analytic_integral(p,1.08,2.2),rtol=2e-12)
    derivative=jax.grad(lambda c:joined_integral(p._replace(wcut=c),1.08,2.2,rule).value)(cut)
    expected=low_shape(cut,p)-high_shape(cut,p) if 1.08<cut<2.2 else 0.
    np.testing.assert_allclose(derivative,expected,rtol=1e-10,atol=2e-12)


def test_leibniz_with_moving_endpoints_and_integrand():
    rule=gauss_legendre(8)
    # Integral from a to 2a of a*x^2 = 7*a^4/3.
    f=lambda a:interval_integral(lambda x:a*x*x,a,2*a,rule)
    np.testing.assert_allclose(jax.grad(f)(1.3),28*1.3**3/3,rtol=1e-13)


def test_normalization_gradient_matches_quotient_boundary_term():
    p=Parameters();rule=gauss_legendre(96)
    result,g=bin_value_and_grad(p,1.4,1.9,1.08,2.2,rule)
    z=analytic_integral(p,1.08,2.2);n=analytic_integral(p,1.4,1.9)
    jump=float(low_shape(p.wcut,p)-high_shape(p.wcut,p))
    expected=p.total_rate*jump*(z-n)/(z*z)
    np.testing.assert_allclose(result.value,analytic_bin(p),rtol=2e-12)
    np.testing.assert_allclose(g.wcut,expected,rtol=1e-10)
    frozen_denominator=p.total_rate*jump/z
    assert abs(float(g.wcut)-frozen_denominator)>0.01*abs(expected)


def test_all_parameter_gradients_against_independent_closed_form():
    p=Parameters();_,g=bin_value_and_grad(p,1.4,1.9,1.08,2.2,gauss_legendre(96))
    for name,actual in zip(p._fields,g):
        estimates=[]
        for h in (1e-4,3e-5,1e-5):
            a=p._replace(**{name:getattr(p,name)+h});b=p._replace(**{name:getattr(p,name)-h})
            estimates.append((analytic_bin(a)-analytic_bin(b))/(2*h))
        np.testing.assert_allclose(actual,estimates[-1],rtol=2e-7,atol=1e-9,err_msg=name)
        assert abs(estimates[-1]-estimates[-2])<2e-7*max(1,abs(estimates[-1]))


def test_refinement_and_jit_vmap():
    p=Parameters();values=[];grads=[]
    for order in (16,32,64,96):
        result,g=bin_value_and_grad(p,1.4,1.9,1.08,2.2,gauss_legendre(order))
        values.append(float(result.value));grads.append(np.asarray(g))
    assert abs(values[-1]-values[-2])<1e-11
    np.testing.assert_allclose(grads[-1],grads[-2],rtol=2e-10,atol=1e-10)
    assert abs(values[-1]-analytic_bin(p))<abs(values[0]-analytic_bin(p))
    rule=gauss_legendre(96)
    f=jax.jit(jax.vmap(lambda cut:bin_value_and_grad(p._replace(wcut=cut),1.4,1.9,1.08,2.2,rule)))
    results,g=f(jnp.array([1.5,1.7,2.0]))
    assert np.all(np.asarray(results.status)==OK)
    assert np.all(np.isfinite(np.asarray(g.wcut)))


@pytest.mark.parametrize('cut',[1.08,1.4,1.9,2.2])
def test_endpoint_gradients_are_not_advertised(cut):
    result,g=bin_value_and_grad(Parameters(wcut=cut),1.4,1.9,1.08,2.2,gauss_legendre(32))
    assert result.status==TOPOLOGY_BOUNDARY
    assert math.isfinite(result.value)
    assert np.all(np.isnan(np.asarray(g)))


@pytest.mark.parametrize('p,lo,hi',[(Parameters(width=0),1.4,1.9),
    (Parameters(wcut=float('nan')),1.4,1.9),(Parameters(),1.9,1.4),
    (Parameters(res_scale=0,dis_scale=0),1.4,1.9),(Parameters(),0.9,1.4)])
def test_invalid_domains(p,lo,hi):
    result,g=bin_value_and_grad(p,lo,hi,1.08,2.2,gauss_legendre(16))
    assert result.status==INVALID_DOMAIN
    assert math.isnan(result.value)
    assert np.all(np.isnan(np.asarray(g)))


def test_full_domain_is_total_rate():
    p=Parameters();result,g=bin_value_and_grad(p,1.08,2.2,1.08,2.2,gauss_legendre(64))
    np.testing.assert_allclose(result.value,p.total_rate,rtol=1e-14)
    np.testing.assert_allclose(np.asarray(g)[:-1],0.,atol=5e-13)
    np.testing.assert_allclose(g.total_rate,1.,rtol=1e-14)


def test_naive_fixed_node_mask_misses_cut_derivative():
    p=Parameters();rule=gauss_legendre(128)
    w=1.08+(2.2-1.08)*rule.nodes
    def naive(cut):
        return (2.2-1.08)*jnp.dot(rule.weights,jnp.where(w<cut,low_shape(w,p),high_shape(w,p)))
    assert float(jax.grad(naive)(p.wcut))==0.
    assert abs(float(low_shape(p.wcut,p)-high_shape(p.wcut,p)))>0.01

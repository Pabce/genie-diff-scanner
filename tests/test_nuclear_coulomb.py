import math
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import nuclear_coulomb as c
from genie_diff_scanner.models.nuclear_general import Target,density
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
from genie_diff_scanner.core.contracts import Status


def test_gaussian_charge_integral_including_center_and_clamped_exterior():
    p=c.Parameters();target=Target(4,2);rule=gauss_legendre(64)
    upper=float(c.maximum_radius(p,target));a=1.9/math.sqrt(2);norm=1/(5.568*a**3)
    radii=np.array([0.,.3,2.,upper,upper+1])
    expected=[]
    for original in radii:
        r=min(original,upper)
        inner=0 if r==0 else norm*(a**3*math.sqrt(math.pi)/4*math.erf(r/a)-a*a*r/2*math.exp(-(r/a)**2))/r
        outer=norm*a*a/2*(math.exp(-(r/a)**2)-math.exp(-(upper/a)**2))
        expected.append(-4*math.pi*p.alpha*p.hbarc*p.scale*target.z*(inner+outer))
    result=jax.jit(lambda r:c.potential(p,target,r,rule))(radii)
    np.testing.assert_allclose(result.total,expected,rtol=3e-14,atol=1e-17)
    assert result.values.shape==(1,5)
    assert result.gradient_status[0,3]==Status.UNDEFINED_DERIVATIVE
    assert np.isnan(result.errors).all()


def test_gauss_law_radius_derivative_and_center_limit():
    p=c.Parameters();target=Target(12,6);rule=gauss_legendre(64);r=1.3
    f=lambda x:c.potential(p,target,x,rule).total
    expected=4*jnp.pi*p.alpha*p.hbarc*p.scale*target.z*r*jnp.sum(rule.weights*density(r*rule.nodes,target)*rule.nodes**2)
    np.testing.assert_allclose(jax.grad(f)(r),expected,rtol=3e-13)
    assert float(jax.grad(f)(0.))==pytest.approx(0.,abs=1e-17)
    assert float(jax.grad(f)(20.))==0


def test_live_upper_boundary_and_inactive_mode():
    p=c.Parameters(r0=.7);target=Target(40,18);rule=gauss_legendre(64)
    f=lambda r0:c.potential(p._replace(r0=r0),target,1.3,rule).total
    rmax=c.maximum_radius(p,target);drmax=3*target.a**(1/3)
    expected=-4*jnp.pi*p.alpha*p.hbarc*p.scale*target.z*density(rmax,target)*rmax*drmax
    np.testing.assert_allclose(jax.grad(f)(p.r0),expected,rtol=2e-11)
    inactive=lambda r0:c.potential(p._replace(r0=r0),target,1.3,rule,mode='Nieves').total
    assert float(jax.grad(inactive)(p.r0))==0


def test_invalid_input_and_zero_scale_do_not_claim_gradient_convergence():
    p=c.Parameters();target=Target(12,6);rule=gauss_legendre(16)
    for radius in (-1.,float('inf'),float('nan')):
        result=c.potential(p,target,radius,rule)
        assert result.value_status[0]==Status.INVALID_INPUT and np.isnan(result.total)
    zero=c.potential(p._replace(scale=0),target,1.3,rule)
    assert zero.value_status[0]==Status.PHYSICAL_ZERO
    assert zero.gradient_status[0]==Status.UNQUALIFIED
    assert jax.grad(lambda scale:c.potential(p._replace(scale=scale),target,1.3,rule).total)(0.)!=0
    with pytest.raises(NotImplementedError):c.maximum_radius(p,target,mode='unknown')


def test_literal_argon_native_voltage_and_failed_refinement(monkeypatch):
    from genie_diff_scanner.models import bounded_qag31
    from genie_diff_scanner.models.bardin_quadrature import NativeResult

    p = c.Parameters(hbarc=.19732698040000002)
    target = Target(40,18)
    result = c.literal_potential(p,target,2.4)
    assert result.value_status[0] == Status.OK
    np.testing.assert_allclose(result.total,-.008281038636308658,rtol=2e-14)
    assert c.literal_potential(p,target,-1.).value_status[0] == Status.INVALID_INPUT
    unresolved = NativeResult(jnp.nan,jnp.nan,2,False,False,0.)
    monkeypatch.setattr(bounded_qag31,'two_panel',lambda *a, **k: unresolved)
    failed = c.literal_potential(p,target,2.4)
    assert np.isnan(failed.total)
    assert failed.value_status[0] == failed.gradient_status[0] == Status.NONCONVERGED

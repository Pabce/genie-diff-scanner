import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import cevns as c
from genie_diff_scanner.models.nuclear_general import Target
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
from genie_diff_scanner.core.contracts import Status


@pytest.fixture(scope='module')
def rules():return gauss_legendre(512),gauss_legendre(64)


def test_native_radius_and_nonvolume_moments(rules):
    p=c.Parameters();t=Target(12,6);m=c.density_moments(p,t,rules[0])
    # Independent Gaussian-integral identity for rho=(1+alpha*u)*exp(-u).
    a,alpha=1.69,1.08
    expected_r2=a*a*(.5+.75*alpha)/(1+.5*alpha)
    assert float(m[1]/m[0])==pytest.approx(expected_r2,rel=2e-12)
    assert p.radius_coefficient>6 # Native numerical convention, not 1.2.


def test_native_coordinate_jacobian():
    e,q,m=.03,.0004,37.2
    ta=c.recoil_from_q2(e,q,m)
    assert c.q2_from_recoil(e,ta,m)==pytest.approx(q)
    assert jax.grad(lambda x:c.recoil_from_q2(e,x,m))(q)==pytest.approx(c.recoil_jacobian(e,q,m))


def test_active_optional_upper_limit_and_implicit_root(rules):
    t=Target(40,18);p=c.Parameters(upper_multiplier=.2)
    f=lambda u:c.integral(p._replace(upper_multiplier=u),t,37.2,.2,*rules).total
    ad=jax.grad(f)(.2);fd=(f(.200001)-f(.199999))/.000002
    assert ad!=0
    np.testing.assert_allclose(ad,fd,rtol=2e-7)
    cf=c.coefficients(p,c.density_moments(p,t,rules[0]));q=c.form_factor_root(cf)
    assert float(1-cf[0]*q+cf[1]*q*q-cf[2]*q**3)==pytest.approx(0,abs=1e-14)
    d=jnp.array([.02,-.01,.003]);ad=jax.jvp(c.form_factor_root,(cf,),(d,))[1]
    fd=(c.form_factor_root(cf+1e-5*d)-c.form_factor_root(cf-1e-5*d))/2e-5
    np.testing.assert_allclose(ad,fd,rtol=1e-6,atol=1e-12)


def test_recoil_bin_and_q2_total_have_same_measure(rules):
    p=c.Parameters();t=Target(40,18);e=.03;m=37.2
    tmax=c.recoil_from_q2(e,4*e*e,m)
    total=c.integral(p,t,m,e,*rules).total
    bin=c.recoil_bin(p,t,m,e,0.,tmax,*rules).total
    np.testing.assert_allclose(total,bin,rtol=2e-15)
    halves=c.recoil_bin(p,t,m,e,0.,tmax/2,*rules).total+c.recoil_bin(p,t,m,e,tmax/2,tmax,*rules).total
    np.testing.assert_allclose(total,halves,rtol=2e-13)


def test_native_support_and_unavailable_parameters(rules):
    p=c.Parameters();t=Target(40,18);rule=rules[0]
    assert c.differential(p,t,37.2,.03,0.,rule).value_status==Status.PHYSICAL_ZERO
    assert c.differential(p,t,37.2,.03,-1.,rule).value_status==Status.INVALID_INPUT
    assert c.differential(p,t,37.2,.03,100.,rule).value_status==Status.PHYSICAL_ZERO
    assert c.differential(p,t,37.2,.03,0.,rule).gradient_status==Status.UNDEFINED_DERIVATIVE
    with pytest.raises(NotImplementedError):c.differential(p,t,37.2,.03,.001,rule,probe_pdg=11)
    with pytest.raises(NotImplementedError):c.require_xml_derivatives(['WeinbergAngle'])
    assert c.require_xml_derivatives(['nuclear-density-moment-gsl-upper-limit'])==('upper_multiplier',)
    assert c.recoil_bin(p,t,37.2,.03,.002,.001,*rules).value_status==Status.INVALID_INPUT
    assert c.integral(p,t,37.2,1e-7,*rules).value_status==Status.INVALID_INPUT


def test_all_supported_probe_flavors_share_native_kernel(rules):
    values=[c.differential(c.Parameters(),Target(12,6),11.17,.03,.001,rules[0],probe_pdg=p).total for p in [12,-12,14,-14,16,-16]]
    assert np.all(np.asarray(values)==values[0])


def test_converged_moment_and_integral_refinement(rules):
    p=c.Parameters();t=Target(208,82)
    a=c.integral(p,t,193.7,.2,*rules).total
    b=c.integral(p,t,193.7,.2,gauss_legendre(1024),gauss_legendre(128)).total
    np.testing.assert_allclose(a,b,rtol=1e-10)


def test_raw_rule_errors_are_unassessed_not_zero(rules):
    p=c.Parameters();t=Target(208,82)
    coarse=c.integral(p,t,193.7,.2,gauss_legendre(16),rules[1])
    fine=c.integral(p,t,193.7,.2,*rules)
    assert abs(float(coarse.total/fine.total)-1)>1
    assert np.isnan(coarse.errors).all() and np.isnan(fine.errors).all()
    assert np.isnan(c.differential(p,t,193.7,.2,.001,rules[0]).errors).all()
    assert np.isnan(c.recoil_bin(p,t,193.7,.2,0.,.00001,*rules).errors).all()


def test_saved_native_cevns():
    p=Path(__file__).parents[1]/'audit/full-port-execution-2026-10-31/cevns/qualification-v5/summary.json'
    if not p.exists():pytest.skip('Native pilot pending')
    s=json.loads(p.read_text());assert s['passed'] and s['native_point_count']>=70


def test_single_component_axis_does_not_sum_points(rules):
    result=c.differential(c.Parameters(),Target(40,18),37.2,.03,jnp.array([.0001,.0002]),rules[0])
    assert result.values.shape==(1,2)
    assert result.value_status.shape==(1,2) and result.gradient_status.shape==(1,2)
    assert result.total.shape==(2,)
    np.testing.assert_array_equal(result.total,result.values[0])

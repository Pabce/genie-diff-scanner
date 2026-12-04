"""Independent outer-measure identities, without an expensive QE campaign."""
import math
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import nuclear_qel_radial as fold,nuclear_qel_local as inner
from genie_diff_scanner.models import nuclear_general as n,nuclear_radial as radial,nuclear_qel_com as q
from genie_diff_scanner.core.contracts import Prediction,Status


def fixture():
    target=n.Target(12,6,True);spec=q.Spec(target,14)
    local=n.LocalParameters(.3005,.28037,.2)
    rs=radial.RadialSpec(n.HistogramSpec.at(local.pmax),method='uniform_volume')
    medium=inner.Medium(11.174862,10.25255,11.17793,.1973269804,.1973269804)
    return local,radial.RadialParameters(2.,.03),medium,spec,rs


def test_uniform_volume_moment_and_live_shell_cancellation(monkeypatch):
    def squared_radius(parameters,local,rp,medium,spec,rs,energy,radius,**options):
        return Prediction(jnp.atleast_1d(radius**2),jnp.array([Status.OK]),
                          jnp.array([Status.OK]),jnp.array([jnp.nan]))
    monkeypatch.setattr(inner,'fixed_radius',squared_radius)
    local,rp,medium,spec,rs=fixture()
    fn=lambda coordinates:fold.average({},local._replace(pmax=coordinates[1]),
        rp._replace(r0=coordinates[0]),medium,spec,rs,.8,radial_order=3).total
    value,gradient=jax.jit(jax.value_and_grad(fn))(jnp.array([rp.r0,local.pmax]))
    expected=3*(rp.r0*spec.target.a**(1/3))**2/5
    np.testing.assert_allclose(value,expected,rtol=2e-13)
    np.testing.assert_allclose(gradient,[2*expected/rp.r0,0.],atol=3e-11,rtol=2e-12)


def test_density_normalization_and_outer_boundary_against_closed_form(monkeypatch):
    def squared_radius(parameters,local,rp,medium,spec,rs,energy,radius,**options):
        return Prediction(jnp.atleast_1d(radius**2),jnp.array([Status.OK]),
                          jnp.array([Status.OK]),jnp.array([jnp.nan]))
    monkeypatch.setattr(inner,'fixed_radius',squared_radius)
    local,rp,medium,spec,_=fixture()
    rs=radial.RadialSpec(n.HistogramSpec.at(local.pmax),method='density',
                        momentum_dependent=True,force_positive=True)
    def observable(coordinates):
        return fold.average({},local._replace(pmax=coordinates[1]),
            rp._replace(r0=coordinates[0],removal=coordinates[2]),medium,spec,rs,
            .8,radial_order=16).total
    evaluate=jax.jit(jax.value_and_grad(observable))
    # Independent elementary Gaussian moments of the native C12 MHO density.
    # No pure density or shell helper is used for this closed form.
    a,b=1.69,1.08
    for r0 in (.7,1.4):
        limit=3*r0*12**(1/3);u=limit/a;exponential=math.exp(-u*u)
        i0=math.sqrt(math.pi)*math.erf(u)/2
        i2=i0/2-u*exponential/2
        i4=3*i2/2-u**3*exponential/2
        i6=5*i4/2-u**5*exponential/2
        norm=(i2+b*i4)/(5.568+8.353*b)
        expected=a*a*(i4+b*i6)/(i2+b*i4)
        density=(1+b*u*u)*exponential/((5.568+8.353*b)*a**3)
        boundary_derivative=3*12**(1/3)*limit**2*density*(limit**2-expected)/norm
        value,gradient=evaluate(jnp.array([r0,local.pmax,.0317]))
        np.testing.assert_allclose(value,expected,rtol=2e-12)
        np.testing.assert_allclose(gradient,[boundary_derivative,0.,0.],rtol=2e-10,atol=2e-11)
        result=fold.average({},local,rp._replace(r0=r0,removal=.0317),medium,spec,rs,.8,radial_order=16)
        np.testing.assert_allclose(result.radial_normalization,norm,rtol=2e-12)


def test_invalid_conditional_measure_is_not_a_physical_zero(monkeypatch):
    def unavailable(*args,**options):
        return Prediction(jnp.array([jnp.nan]),jnp.array([Status.INVALID_INPUT]),
                          jnp.array([Status.INVALID_INPUT]),jnp.array([jnp.nan]))
    monkeypatch.setattr(inner,'fixed_radius',unavailable)
    local,rp,medium,spec,rs=fixture()
    result=jax.jit(lambda:fold.average({},local,rp,medium,spec,rs,.8,radial_order=3))()
    assert int(result.prediction.value_status[0])==Status.INVALID_INPUT
    assert np.isnan(float(result.total)) and float(result.partial_value)==0.
    np.testing.assert_allclose(result.unresolved_radial_probability,1.,atol=3e-14)


def test_zero_value_keeps_raw_gradient_unqualified_and_bad_r0_invalid(monkeypatch):
    def zero(*args,**options):
        return Prediction(jnp.array([0.]),jnp.array([Status.PHYSICAL_ZERO]),
                          jnp.array([Status.OK]),jnp.array([jnp.nan]))
    monkeypatch.setattr(inner,'fixed_radius',zero)
    local,rp,medium,spec,rs=fixture()
    fn=jax.jit(lambda r0:fold.average({},local,rp._replace(r0=r0),medium,spec,rs,.8,radial_order=2))
    result=fn(2.)
    assert float(result.total)==0. and int(result.prediction.gradient_status[0])==Status.UNQUALIFIED
    assert np.isnan(float(result.prediction.errors[0]))
    for r0 in (0.,-1.,jnp.nan,jnp.inf):
        result=fn(r0)
        assert int(result.prediction.value_status[0])==Status.INVALID_INPUT and np.isnan(float(result.total))

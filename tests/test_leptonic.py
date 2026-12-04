import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest

from genie_diff_scanner.core.contracts import Current, Status, Target
from genie_diff_scanner.models.leptonic import (ELECTRON_MASS, nu_electron_dy,
    nu_electron_y_support, nu_electron_integral, nu_electron_full_support_total,
    nu_electron_native_total, nu_electron_recoil_bin, nu_electron_recoil_measure,
    nu_electron_prediction, target_electrons)
from genie_diff_scanner.models.leptonic import (imd_annihilation_dy, imd_annihilation_y_support,
    imd_annihilation_threshold, imd_annihilation_full_support_total, imd_annihilation_native_total,
    imd_annihilation_integral)

P = {"WeinbergAngle": .501716712132}


@pytest.mark.parametrize("probe", [12, -12, 14, -14, 16, -16])
def test_full_measure_and_native_total_are_distinct_and_integrate_correctly(probe):
    energy = .002
    lo, hi = nu_electron_y_support(energy)
    x, w = np.polynomial.legendre.leggauss(8)
    y = (lo + hi) / 2 + (hi - lo) / 2 * x
    integral = np.dot(w, nu_electron_dy(P, energy, y, probe=probe)) * (hi - lo) / 2
    full = nu_electron_full_support_total(P, energy, probe=probe)
    np.testing.assert_allclose(full, integral, rtol=2e-15)
    assert full > nu_electron_native_total(P, energy, probe=probe) > 0
    assert np.isnan(nu_electron_native_total(P, 1e-4, probe=probe))


def test_recoil_y_convention_flavor_and_target_multiplicities():
    e, t = .02, .006
    y = 1 - (t + ELECTRON_MASS) / e
    measure = nu_electron_recoil_measure(P, e, t, probe=14)
    np.testing.assert_allclose(measure.dsigma_dT, nu_electron_dy(P, e, y, probe=14) / e)
    assert float(measure.cosine) > 0
    assert float(measure.cosine) < 1
    np.testing.assert_allclose(nu_electron_dy(P, e, y, probe=14), nu_electron_dy(P, e, y, probe=16))
    np.testing.assert_allclose(nu_electron_dy(P, e, y, probe=-14), nu_electron_dy(P, e, y, probe=-16))
    assert nu_electron_dy(P, e, y, probe=14) != nu_electron_dy(P, e, y, probe=-14)
    carbon = Target(1000060120, 12, 6)
    assert target_electrons(carbon) == 6
    assert target_electrons(carbon, assume_free_electron=True) == 1
    assert target_electrons(Target(11, 0, 0, "electron")) == 1
    np.testing.assert_allclose(nu_electron_dy(P, e, y, probe=14, electrons=6), 6 * nu_electron_dy(P, e, y, probe=14))


def test_invalid_unsupported_and_physical_zero_are_not_conflated():
    assert np.isnan(nu_electron_dy(P, -1., .3, probe=14))
    assert np.isnan(nu_electron_dy(P, 1., .3, probe=14, electrons=.5))
    assert np.isnan(nu_electron_dy({"WeinbergAngle": jnp.nan}, 1., 2., probe=14))
    result = nu_electron_prediction(P, 1., jnp.array([.3, 2., jnp.nan]), probe=14)
    assert result.values.shape == (1, 3)
    assert result.total.shape == (3,)
    np.testing.assert_array_equal(result.value_status, [[Status.OK, Status.PHYSICAL_ZERO, Status.INVALID_INPUT]])
    assert np.isnan(result.total[-1])
    scalar = nu_electron_prediction(P, 1., .3, probe=14)
    assert scalar.values.shape == (1, 1)
    np.testing.assert_allclose(scalar.total[0], nu_electron_dy(P, 1., .3, probe=14))
    with pytest.raises(ValueError, match="six neutrino"):
        nu_electron_dy(P, 1., .3, probe=11)
    with pytest.raises(ValueError, match="Unsupported"):
        nu_electron_dy(P, 1., .3, probe=14, current=Current.CC)
    with pytest.raises(ValueError, match="not read"):
        nu_electron_dy(dict(P, FermiConstant=1e-5), 1., .3, probe=14)


def test_exact_bin_and_moving_edge_derivatives():
    e, lower, upper = .02, .002, .01
    integral = nu_electron_recoil_bin(P, e, lower, upper, probe=12)
    x, w = np.polynomial.legendre.leggauss(8)
    t = (lower + upper) / 2 + (upper - lower) / 2 * x
    np.testing.assert_allclose(integral, np.dot(w, nu_electron_recoil_measure(P, e, t, probe=12).dsigma_dT) * (upper - lower) / 2, rtol=2e-15)
    derivative = jax.grad(lambda edge: nu_electron_recoil_bin(P, e, lower, edge, probe=12))(upper)
    np.testing.assert_allclose(derivative, nu_electron_recoil_measure(P, e, upper, probe=12).dsigma_dT, rtol=2e-15)
    assert nu_electron_recoil_bin(P, e, .03, .04, probe=12) == 0
    assert np.isnan(nu_electron_recoil_bin(P, e, lower, upper, probe=12, cosine_lower=-.5))


def test_xml_angle_jvp_vjp_and_moving_energy_boundaries():
    fn = lambda angle: nu_electron_recoil_bin({"WeinbergAngle": angle}, .02, .002, .01,
                                               probe=-12, cosine_lower=.85, cosine_upper=.98)
    angle = P["WeinbergAngle"]
    value, jvp = jax.jvp(fn, (angle,), (.7,))
    _, pullback = jax.vjp(fn, angle)
    np.testing.assert_allclose(jvp, .7 * pullback(1.)[0], rtol=2e-15)
    h = 1e-5
    np.testing.assert_allclose(jvp, .7 * (fn(angle + h) - fn(angle - h)) / (2 * h), rtol=2e-9)
    energy_fn = lambda e: nu_electron_recoil_bin(P, e, .002, .01, probe=-12, cosine_lower=.85, cosine_upper=.98)
    ad = jax.grad(energy_fn)(.02)
    np.testing.assert_allclose(ad, (energy_fn(.02000001) - energy_fn(.01999999)) / 2e-8, rtol=1e-8)
    assert value > 0


def test_imd_annihilation_threshold_integral_and_parameter_scope():
    threshold = float(imd_annihilation_threshold())
    for energy in (.5*threshold, threshold):
        assert imd_annihilation_full_support_total({}, energy) == 0
        assert imd_annihilation_native_total({}, energy) == 0
    assert np.isnan(imd_annihilation_native_total({}, threshold + 1e-5))
    energy = 20.
    lo, hi = imd_annihilation_y_support(energy)
    x, w = np.polynomial.legendre.leggauss(8)
    ys = (lo+hi)/2+(hi-lo)/2*x
    native_measure = np.dot(w, imd_annihilation_dy({}, energy, ys))*(hi-lo)/2
    np.testing.assert_allclose(imd_annihilation_full_support_total({}, energy), native_measure, rtol=3e-15)
    assert imd_annihilation_full_support_total({}, energy) > imd_annihilation_native_total({}, energy)
    with pytest.raises(ValueError, match="electron antineutrino"):
        imd_annihilation_dy({}, energy, .2, probe=14)
    with pytest.raises(ValueError, match="no active XML"):
        imd_annihilation_dy({"WeinbergAngle":.5}, energy, .2)
    assert np.isnan(imd_annihilation_native_total({}, -1.))


def test_imd_annihilation_moving_support_derivative():
    fn = lambda energy: imd_annihilation_full_support_total({}, energy)
    energy = 12.
    derivative = jax.grad(fn)(energy)
    np.testing.assert_allclose(derivative, (fn(energy+1e-4)-fn(energy-1e-4))/2e-4, rtol=2e-9)
    low, high = map(float, imd_annihilation_y_support(energy))
    upper = (low+high)/2
    endpoint = jax.grad(lambda y: imd_annihilation_integral({},energy,low,y))(upper)
    np.testing.assert_allclose(endpoint,imd_annihilation_dy({},energy,upper),rtol=1e-14)

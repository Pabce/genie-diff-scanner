import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import hedis_lo as he, hedis_lo_integrals as integ


def tables():
    return he.Tables(jnp.array([.1, .4, .8]), jnp.array([10., 50., 800.]), jnp.ones((1, 3, 3, 3)), jnp.array(True))


def test_measure_and_moving_w_cut():
    mass = .938272081
    a, b = 20., 400.
    def measure(cut):
        x, q, weights, valid = integ.nodes({'Xsec-Wmin': cut}, tables(), mass, w_bounds=(1.8, 6.), q2_bounds=(a, b), order=24)
        return weights.sum()
    def analytic(cut):
        dl, dh = cut*cut-mass*mass, 36-mass*mass
        return dh*jnp.log((b+dh)/(a+dh))-dl*jnp.log((b+dl)/(a+dl))
    np.testing.assert_allclose(measure(2.), analytic(2.), rtol=2e-13)
    np.testing.assert_allclose(jax.grad(measure)(2.), jax.grad(analytic)(2.), rtol=2e-12)


def test_geometry_empty_and_invalid_are_distinct():
    args = dict(w_bounds=(1.8, 6.), q2_bounds=(20., 400.), order=4)
    _, _, weights, valid = integ.nodes({'Xsec-Wmin': 7.}, tables(), .938272081, **args)
    assert valid and weights.sum() == 0
    _, _, _, valid = integ.nodes({'Xsec-Wmin': 2.}, tables(), -.9, **args)
    assert not valid


def test_whole_rectangle_guard_rejects_arbitrarily_thin_unsupported_strip():
    from genie_diff_scanner.models import inelastic_phase_space as phase
    from genie_diff_scanner.core import Current
    c = he.Channel('CC', 14, 2212, 1, False, 2)
    mass, energy, ml = .938272081, 5., .105658
    p = {'Xsec-Wmin': 2.}
    w = (1.8, 2.1)
    _, _, lower, upper, _ = phase.dis_limits(energy, mass, ml, w[1], current=Current.CC)
    check = lambda bounds: integ.rectangle_supported(p, c, energy, mass, ml, w_bounds=w, q2_bounds=bounds)
    assert check((lower, upper))
    assert not check((lower, np.nextafter(float(upper), np.inf)))
    assert not check((np.nextafter(float(lower), 0), upper))
    assert integ.rectangle_supported({'Xsec-Wmin': 3.}, c, energy, mass, ml, w_bounds=w, q2_bounds=(1., 2.))

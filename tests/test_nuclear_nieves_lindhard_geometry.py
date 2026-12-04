"""Check exact moving angular veto against the provider's native equation."""
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np

from genie_diff_scanner.models import nuclear_nieves_lindhard_geometry as geometry
from genie_diff_scanner.models import nuclear_nieves_tensor as tensor

TOL = 1e-6


def test_imaginary_veto_matches_across_both_signed_species_orderings():
    for omega, first, second in ((.1, .23, .28), (.12, .27, .23), (.016, .2, .32)):
        a = jnp.linspace(omega+.001, .91, 750)
        observed = tensor.imaginary_lindhard(omega, a, first, second, .939, is_neutrino=True)
        interval = geometry.interval(omega, first, second, .939, TOL, a[0], a[-1])
        expected = interval.open & (a >= interval.lower) & (a <= interval.upper)
        np.testing.assert_array_equal(expected, observed.imaginary <= TOL)


def test_two_moving_roots_have_finite_ad_and_match_central_differences():
    def bounds(x):
        interval = geometry.interval(x[0], x[1], .22, .939, TOL, .16, 1.2)
        return jnp.stack((interval.lower, interval.upper))
    x = jnp.array([.1, .25])
    jac = jax.jit(jax.jacrev(bounds))(x)
    for h in (2e-5, 3e-6):
        expected = np.column_stack([(bounds(x+h*d)-bounds(x-h*d))/(2*h)
                                    for d in jnp.eye(2)])
        np.testing.assert_allclose(jac, expected, rtol=1e-7, atol=1e-8)
    assert np.all(np.isfinite(jac))
    assert np.all(np.abs(jac) > 0)


def test_degenerate_support_box_carries_no_angular_weight():
    interval = geometry.interval(.1, .25, .22, .939, TOL, .4, .4)
    assert not interval.open and interval.tie

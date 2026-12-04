import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import nuclear_histogram_quadrature as g, nuclear_general as n, nuclear_radial as r
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre


def test_exact_polynomial_moments_and_preserved_nonunit_mass():
    low = jnp.array([0., .15, .8]); high = jnp.array([.1, .35, 1.2]); mass = jnp.array([.2, 2.7, .8])
    rule = jax.jit(lambda a,b,c:g.uniform_bins(a,b,c,order=8))(low,high,mass)
    assert bool(rule.valid)
    for power in range(16):
        exact = jnp.sum(mass*(high**(power+1)-low**(power+1))/((power+1)*(high-low)))
        assert float(jnp.dot(rule.weights, rule.nodes**power)) == pytest.approx(float(exact), rel=5e-13, abs=2e-14)
    assert float(jnp.sum(rule.weights)) == pytest.approx(3.7, rel=2e-14)
    assert np.all(np.asarray(rule.weights) > 0)


def test_moving_endpoints_and_masses_have_exact_moment_ad():
    def calculated(v):
        low=jnp.array([0.,v[0]]); high=jnp.array([.3,v[1]])
        rule=g.uniform_bins(low,high,jnp.array([v[2],v[3]]),order=8)
        return jnp.sum(rule.weights*rule.nodes**7)
    def exact(v):
        return v[2]*.3**7/8+v[3]*(v[1]**8-v[0]**8)/(8*(v[1]-v[0]))
    v=jnp.array([.5,.9,.7,1.3])
    np.testing.assert_allclose(jax.jit(jax.grad(calculated))(v),jax.grad(exact)(v),rtol=3e-12,atol=2e-13)
    np.testing.assert_allclose(jax.jacfwd(calculated)(v),jax.grad(exact)(v),rtol=3e-12,atol=2e-13)


def test_conditional_removal_correlation_and_normalization():
    p=n.LocalParameters(1.0005,.70037,.2); rp=r.RadialParameters(1.4,.0317); target=n.Target(12,6)
    spec=r.RadialSpec(n.HistogramSpec.at(p.pmax),momentum_dependent=True,force_positive=True)
    gaussian=jax.jit(lambda x:g.local_rule(p,x,target,.938272,1.3,spec,order=16))(rp)
    full=r.conditional_rule(p,rp,target,.938272,1.3,spec,gauss_legendre(16))
    assert bool(gaussian.valid) and 0<float(gaussian.acceptance)<1
    assert np.all(np.asarray(gaussian.removal)>=0)
    for power in (0,1,2):
        actual=jnp.sum(gaussian.weights*gaussian.momentum**power*gaussian.removal)
        expected=jnp.sum(full.weights*full.momentum**power*full.removal)
        assert float(actual)==pytest.approx(float(expected),rel=5e-13,abs=2e-14)
    assert float(jnp.sum(gaussian.weights))==pytest.approx(1.,abs=2e-14)


@pytest.mark.parametrize('low,high,mass', [([0.],[0.],[1.]),([0.],[1.],[0.]),([0.],[1.],[-1.]),([0.],[np.inf],[1.]),([np.nan],[1.],[1.])])
def test_malformed_measure_is_invalid(low,high,mass):
    got=jax.jit(lambda a,b,c:g.uniform_bins(a,b,c,order=8))(jnp.array(low),jnp.array(high),jnp.array(mass))
    assert not bool(got.valid)
    assert np.all(np.isnan(got.nodes)) and np.all(np.isnan(got.weights))


def test_zero_mass_empty_bins_do_not_create_atoms():
    rule=g.uniform_bins(jnp.array([0.,.5]),jnp.array([0.,1.]),jnp.array([0.,1.]),order=8)
    assert bool(rule.valid)
    assert float(jnp.sum(rule.weights*rule.nodes))==pytest.approx(.75,abs=2e-14)
    with pytest.raises(ValueError,match='matching'):
        g.uniform_bins([],[],[],order=8)


def test_narrow_fixed_support_preserves_live_moments_in_reverse_mode():
    def quadrature(values):
        left, width, mass = values
        rule = g.uniform_bins(jnp.array([0., left, .97]),
            jnp.array([0., left + width, 1.]), jnp.array([0., mass, 0.]),
            order=64, fixed_support=True)
        return jnp.dot(rule.weights, rule.nodes**3)

    def exact(values):
        left, width, mass = values
        return mass * (left**3 + 1.5 * left**2 * width + left * width**2 + width**3 / 4)

    inputs = jnp.array([.07, .00002, .015])
    value, reverse = jax.jit(jax.value_and_grad(quadrature))(inputs)
    assert float(value) == pytest.approx(float(exact(inputs)), rel=2e-13)
    np.testing.assert_allclose(reverse, jax.grad(exact)(inputs), rtol=5e-10, atol=2e-13)
    np.testing.assert_allclose(jax.jit(jax.jacfwd(quadrature))(inputs), reverse,
                               rtol=5e-10, atol=2e-13)


def test_default_zero_mass_preserves_an_independent_activation_tangent():
    def first_moment(mass):
        rule = g.uniform_bins(jnp.array([.2, .31]), jnp.array([.3, .4]),
                              jnp.array([1., mass]), order=4)
        return jnp.dot(rule.weights, rule.nodes)

    value, tangent = jax.jvp(first_moment, (0.,), (1.,))
    assert float(value) == pytest.approx(.25, abs=2e-14)
    assert float(tangent) == pytest.approx(.355, abs=3e-13)


def test_clipped_bin_entry_retains_distinct_one_sided_mass_fluxes():
    low = jnp.array([.1, .2])
    high = jnp.array([.2, .3])
    density = jnp.array([1., 3.])

    def cumulative(endpoint):
        upper = jnp.maximum(low, jnp.minimum(high, endpoint))
        rule = g.uniform_bins(low, upper, density * (upper - low), order=8, fixed_support=True)
        return jnp.sum(rule.weights)

    for offset, expected in ((-1e-5, 1.), (1e-5, 3.)):
        assert float(jax.grad(cumulative)(.2 + offset)) == pytest.approx(expected, abs=2e-14)
        step = 1e-6
        fd = (cumulative(.2 + offset + step) - cumulative(.2 + offset - step)) / (2 * step)
        assert float(fd) == pytest.approx(expected, abs=2e-9)

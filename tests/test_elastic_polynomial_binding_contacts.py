import jax
import jax.numpy as jnp
import numpy as np

from genie_diff_scanner.models.elastic_polynomial_binding_contacts import local_correlated_contacts, spline_contacts


def test_spline_contacts_filter_mirrored_mass_shell_and_keep_live_derivatives():
    def roots(a):
        return spline_contacts(jnp.array([a,-.018,-.003,.0007]),.1,.7,.1,.938,.4)[0]

    point = jnp.asarray(.879)
    measured = jax.jit(roots)(point)
    keep = np.asarray(measured)>0.
    expected = []
    for sign in (-1,1):
        energy = np.polynomial.Polynomial([float(point)+.1,-.018,-.003,.0007])
        momentum = np.polynomial.Polynomial([.4+sign*.4,.3])
        for x in (energy**2-.938**2-momentum**2).roots():
            if np.isreal(x) and -1.<x.real<1. and energy(x.real)>0.:
                expected.append(.4+.3*x.real)
    assert len(expected)>=1
    np.testing.assert_allclose(np.sort(measured[keep]),sorted(expected),rtol=2e-13)
    forward = jax.jacfwd(roots)(point)
    reverse = jax.jacrev(roots)(point)
    np.testing.assert_allclose(forward,reverse,rtol=1e-14,atol=1e-14)
    finite = (roots(point+1e-6)-roots(point-1e-6))/2e-6
    np.testing.assert_allclose(forward,finite,rtol=2e-8,atol=1e-10)
    reflected,_ = spline_contacts(jnp.array([-1.079,-.018,-.003,.0007]),.1,.7,.1,.938,.4)
    assert jnp.all(reflected==0.)


def test_local_correlated_contacts_match_unsquared_recoil_and_pauli():
    def roots(offset):
        return local_correlated_contacts(offset,10.,0.,.67,.07,.939,.939,.39)[0]

    offset = jnp.asarray(-.098)
    found = roots(offset)
    assert jnp.any(found>0.)
    valid = found[found>0.]
    state = offset+jnp.hypot(.939,valid)-valid**2/20+.07
    discrepancy = jnp.minimum(jnp.abs(state-jnp.hypot(.939,valid-.39)),
                              jnp.abs(state-jnp.hypot(.939,valid+.39)))
    np.testing.assert_allclose(discrepancy,0.,atol=1e-12)
    forward = jax.jacfwd(roots)(offset)
    np.testing.assert_allclose(forward,jax.jacrev(roots)(offset),rtol=2e-14,atol=1e-14)
    finite = (roots(offset+1e-6)-roots(offset-1e-6))/2e-6
    np.testing.assert_allclose(forward,finite,rtol=3e-8,atol=1e-10)
    fixed = jnp.hypot(.939,.19)
    contacts,_ = local_correlated_contacts(offset,10.,0.,.67,.07,.939,.939,0.,pauli_energy=fixed)
    p = contacts[contacts>0.]
    assert len(p)==1
    np.testing.assert_allclose(offset+jnp.hypot(.939,p)-p**2/20+.07,fixed,rtol=3e-14)


def test_correlated_total_pauli_faces_retain_the_four_physical_crossings():
    from genie_diff_scanner.models.elastic_polynomial_binding_contacts import correlated_total_pauli_joins

    mass = .939565413
    kf = .23
    denominator = 10.2353
    def contacts(removal):
        offset = mass - removal - jnp.hypot(mass, kf)
        faces, tied = correlated_total_pauli_joins(.145, mass, mass, offset, denominator, .7055, kf, 1e-4)
        return jnp.sort(faces), tied

    roots, tied = contacts(.02)
    assert not tied
    positive = roots > 0.
    # Solutions of the four original unsquared, signed recoil-face equations.
    np.testing.assert_allclose(roots[positive], [.01536936047696504, .1670953113714536,
        .2717862730475027, .6041725056743088], rtol=2e-12)
    _, slopes = jax.jvp(lambda r: contacts(r)[0], (.02,), (1.,))
    step = 7e-7
    finite = (contacts(.02 + step)[0] - contacts(.02 - step)[0]) / (2 * step)
    np.testing.assert_allclose(slopes[positive], finite[positive], rtol=2e-7, atol=1e-8)

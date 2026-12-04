import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import apfel_structure_functions as sf,apfel_grid as grid


def test_flavor_rotation_preserves_each_physical_basis_vector():
    physical=jnp.eye(13)
    evolution=sf.physical_to_evolution(physical)
    restored=sf.evolution_to_physical(evolution)
    np.testing.assert_allclose(restored,physical,rtol=0,atol=3e-16)
    # Gluon never contributes to the quark singlet or valence generators.
    np.testing.assert_array_equal(evolution[6],jnp.eye(14)[2])


def test_displaced_operator_has_triangular_support():
    n=6;operators=jnp.zeros((n,4,14,3)).at[2,3,7,0].set(3.)
    pdf=jnp.arange(n*14,dtype=float).reshape(n,14)
    values=sf.convolve(operators,pdf)
    expected=np.zeros((n,4,3));expected[:-2,3,0]=3*np.asarray(pdf[2:,7])
    np.testing.assert_array_equal(values,expected)
    bad=operators.at[-1,0,0,0].set(jnp.nan)
    assert np.isnan(sf.convolve(bad,pdf)).all()


def test_component_floor_precedes_total_sum():
    topology=grid.prepare(1.07e-6);g=grid.construct(1.07e-6,topology)
    n=sum(topology.join_counts)
    values=jnp.zeros((n,4,3)).at[:,0,0].set(2.5e-14).at[:,1,0].set(-2e-14)
    result=sf.interpolate(values,g,.01)
    assert bool(result.valid)
    # The separately retained components sum below the cutoff; the total
    # itself is not clipped by native F2total.
    np.testing.assert_allclose(sf.total_components(result.value)[0],5e-15,rtol=2e-12)
    assert not bool(sf.interpolate(values,g,2.).valid)


def test_invalid_layout_is_explicit():
    with pytest.raises(ValueError):sf.physical_to_evolution(jnp.ones(12))
    with pytest.raises(ValueError):sf.evolution_to_physical(jnp.ones(13))
    with pytest.raises(ValueError):sf.convolve(jnp.zeros((4,4,13,3)),jnp.zeros((4,14)))
    with pytest.raises(ValueError):sf.total_components(jnp.zeros((3,3)))


def test_interpolation_excludes_knot_derivatives_and_overflow():
    topology=grid.prepare(1.07e-6);g=grid.construct(1.07e-6,topology)
    n=sum(topology.join_counts);values=jnp.ones((n,4,3))
    result=sf.interpolate(values,g,g.joined[45])
    assert bool(result.valid) and not bool(result.gradient_defined)
    query=jnp.sqrt(g.joined[44]*g.joined[45])
    assert bool(sf.interpolate(values,g,query).gradient_defined)
    weights=jax.vmap(lambda beta:grid.joined_weight(g.joined,5,beta,query))(jnp.arange(n))
    large=jnp.sign(weights)*(.99*jnp.finfo(jnp.float64).max)
    extreme=jnp.broadcast_to(large[:,None,None],(n,4,3))
    assert np.isfinite(extreme).all()
    overflow=sf.interpolate(extreme,g,query)
    assert not bool(overflow.valid) and np.isnan(overflow.value).all()

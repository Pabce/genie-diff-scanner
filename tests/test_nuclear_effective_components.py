"""Exact positive decomposition preserves the native law and all live moments."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import nuclear_general as n,nuclear_effective as effective
from genie_diff_scanner.models import nuclear_measure as measure

P=effective.Parameters(1.0005,.65037,2.12,.7366,12.94,10.62,197.,9.94,4.36e-5,.0125,.808,1.18)
SPEC=effective.Spec(n.HistogramSpec.at(P.pmax))


def test_component_sum_is_the_original_histogram_with_one_normalization():
    original=effective.histogram(P,SPEC)
    components=effective.positive_component_histograms(P,SPEC)
    assert all(bool(h.valid) for h in components)
    np.testing.assert_allclose(sum(h.masses for h in components),original.masses,rtol=5e-15,atol=1e-19)
    np.testing.assert_allclose(sum(h.normalization for h in components),original.normalization,rtol=5e-15)


def test_partitioned_component_rule_preserves_exact_moments_and_jacobian():
    def compressed(p):
        # The internal splits move with an XML coordinate; all pieces together
        # must still integrate the original whole source law.
        rule=measure.effective_positive_component_rule(p,SPEC,order=4,
            boundaries=jnp.array([.1,.25,p.cutoff-.13]))
        return jnp.stack([jnp.sum(rule.weights*rule.nodes**power) for power in range(6)])
    def exact(p):
        source=effective.histogram(p,SPEC)
        low,high=source.edges[:-1],source.edges[1:]
        return jnp.stack([jnp.sum(source.masses*sum(high**i*low**(power-i)
            for i in range(power+1))/(power+1)) for power in range(6)])
    value,reference=jax.jit(compressed)(P),jax.jit(exact)(P)
    np.testing.assert_allclose(value,reference,rtol=2e-13,atol=3e-16)
    actual=jax.jit(jax.jacfwd(compressed))(P)
    expected=jax.jit(jax.jacfwd(exact))(P)
    for column,truth,scale in zip(actual,expected,P,strict=True):
        np.testing.assert_allclose(np.asarray(column)*max(abs(scale),.1),
            np.asarray(truth)*max(abs(scale),.1),rtol=2e-9,atol=3e-10)
    direction=effective.Parameters(*(v*.01+.001 for v in P))
    tangent=jax.jit(lambda p,d:jax.jvp(compressed,(p,),(d,))[1])(P,direction)
    np.testing.assert_allclose(tangent,sum(c*d for c,d in zip(actual,direction,strict=True)),rtol=3e-11,atol=2e-12)
    cotangent=jnp.arange(1.,7.)
    reverse=jax.jit(jax.grad(lambda p:jnp.dot(compressed(p),cotangent)))(P)
    for column,got in zip(actual,reverse,strict=True):
        np.testing.assert_allclose(got,jnp.dot(column,cotangent),rtol=2e-10,atol=5e-11)


def test_coefficient_changes_move_only_mixture_weights():
    def rule(c):
        return measure.effective_positive_component_rule(P._replace(c3=c),SPEC,order=4)
    nodes=jax.jit(jax.jacfwd(lambda c:rule(c).nodes))(P.c3)
    weights=jax.jit(jax.jacfwd(lambda c:rule(c).weights))(P.c3)
    np.testing.assert_allclose(nodes,0.,atol=2e-12)
    assert np.max(np.abs(weights))>1.
    assert abs(float(jnp.sum(weights)))<1e-9


@pytest.mark.parametrize('coefficient',[0.,-1e-8])
def test_opt_in_domain_does_not_remove_combined_histogram_support(coefficient):
    p=P._replace(c3=coefficient)
    assert bool(effective.histogram(p,SPEC).valid)
    assert not any(bool(h.valid) for h in effective.positive_component_histograms(p,SPEC))

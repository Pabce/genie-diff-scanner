"""Independent geometry and live-boundary checks for accepted vertex CDF."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import nuclear_general as n,nuclear_radial as radial
from genie_diff_scanner.models import nuclear_measure as measure,nuclear_vertex_cdf as cdf

@pytest.mark.parametrize('target',[n.Target(12,6),n.Target(16,8),n.Target(56,26)])
@pytest.mark.parametrize('r0',[.08,1.4])
def test_cdf_matches_independent_split_vertex_rule(target,r0):
    for p in (.001,.1,.2,.4):
        end=3*r0*target.a**(1/3)
        edges=radial.fermi_crossings(jnp.array(p),target,end).ravel()
        reference=measure.vertex_rule(r0,target,order=64,boundaries=edges)
        direct=reference.weights@(n.local_fermi_momentum(reference.radius,target)<=p)
        result=cdf.pauli_probability(p,r0,target,order=32)
        assert result.valid
        np.testing.assert_allclose(result.value,direct,rtol=3e-10,atol=3e-13)

@pytest.mark.parametrize('target',[n.Target(12,6),n.Target(56,26)])
def test_cdf_live_momentum_and_vertex_derivatives(target):
    p=.15;r0=.7
    fn=lambda x:cdf.pauli_probability(x[0],x[1],target,order=32).value
    x=jnp.array([p,r0]);ad=jax.jit(jax.grad(fn))(x)
    for step in (1e-5,3e-6):
        observed=jnp.array([(fn(x+jnp.eye(2)[i]*step)-fn(x-jnp.eye(2)[i]*step))/(2*step) for i in range(2)])
        np.testing.assert_allclose(ad,observed,rtol=3e-6,atol=2e-9)
    np.testing.assert_allclose(jax.jvp(fn,(x,),(jnp.array([.2,.1]),))[1],ad@jnp.array([.2,.1]),rtol=3e-12)


def test_clipped_heavy_vertex_retains_tail_derivatives():
    target=n.Target(56,26,False)
    x=jnp.array([.15,80.])
    fn=lambda x:cdf.pauli_probability(x[0],x[1],target,order=32).value
    value,ad=jax.jit(jax.value_and_grad(fn))(x)
    assert 0<value<1 and jnp.all(jnp.isfinite(ad))
    direction=jnp.array([.2,.1])
    np.testing.assert_allclose(jax.jvp(fn,(x,),(direction,))[1],ad@direction,rtol=2e-12)
    # The linked native two-step comparison is the scientific acceptance;
    # this regression protects both the large-interval and AD failure path.
    assert jax.grad(lambda r:n.density(r,target))(1000.)==0.
    assert jax.grad(lambda r:n.local_fermi_momentum(r,target))(1000.)==0.
    corners=jax.jacfwd(lambda r:jnp.stack(cdf.PauliMeasure(r,target).recoil_boundaries()))(80.)
    assert jnp.all(jnp.isfinite(corners))

def test_cdf_keeps_both_mho_roots_and_flags_density_tangency():
    target=n.Target(16,8);kind,(size,shape)=n.density_parameters(target)
    peak=size*np.sqrt(1-1/shape);kf0=n.local_fermi_momentum(0.,target);kfpeak=n.local_fermi_momentum(peak,target)
    p=(kf0+kfpeak)/2
    roots=radial.fermi_crossings(p,target,8.)
    assert 0<roots[0]<peak<roots[1]
    assert 0<cdf.pauli_probability(p,1.4,target).value<1
    assert cdf.pauli_probability(kfpeak,1.4,target).derivative_boundary
    result=cdf.pauli_probability(jnp.array([-.1,0.,1.]),1.4,target)
    assert not result.valid[0] and result.value[1]==0 and result.value[2]==pytest.approx(1.)


def test_fast_mho_mass_preserves_closed_gamma_mass_and_endpoint_tangents():
    from genie_diff_scanner.models import nuclear_radial_cell_mass as cells
    for target in (n.Target(2,1),n.Target(12,6),n.Target(16,8)):
        _,(size,shape)=n.density_parameters(target)
        left=jnp.array([0.,1e-7,.1,.8,2.,6.,9.,.7])
        right=jnp.array([9.,.1,.10000001,2.,3.,8.,10.,.7])
        actual=cdf._mho_mass(left,right,size,shape)
        expected=cells.interval_mass(left,right,target)
        np.testing.assert_allclose(actual,expected,rtol=2e-13,atol=1e-18)
        got=jax.jvp(lambda x:cdf._mho_mass(x,right,size,shape),(left,),(jnp.ones_like(left),))[1]
        want=jax.jvp(lambda x:cells.interval_mass(x,right,target),(left,),(jnp.ones_like(left),))[1]
        np.testing.assert_allclose(got,want,rtol=3e-14,atol=1e-20)


@pytest.mark.parametrize('r0', [15.02, 26.4])
def test_clipped_density_radius_changes_normalized_interior_response(r0):
    target = n.Target(56, 26, False)
    momentum = .15
    radius = jnp.asarray(r0)
    end = 3 * radius * target.a**(1/3)
    edges = radial.fermi_crossings(jnp.asarray(momentum), target, end).ravel()
    vertices = measure.vertex_rule(radius, target, order=64, boundaries=edges)
    slope = cdf.density_radius_variation(radius, target, vertices)
    assert slope.valid and not slope.boundary
    response = (n.local_fermi_momentum(vertices.radius, target) <= momentum).astype(float)
    endpoint = (n.local_fermi_momentum(end, target) <= momentum).astype(float)
    mean = vertices.weights @ response
    actual = slope.weight_derivative @ response + slope.endpoint_coefficient * (endpoint - mean)
    assert abs(float(actual)) > 1e-5
    np.testing.assert_allclose(slope.weight_derivative.sum(), 0., atol=2e-14)
    for step in (2e-5 * r0, 7e-6 * r0):
        high = cdf.pauli_probability(momentum, radius + step, target).value
        low = cdf.pauli_probability(momentum, radius - step, target).value
        np.testing.assert_allclose(actual, (high - low)/(2 * step), rtol=3e-5)

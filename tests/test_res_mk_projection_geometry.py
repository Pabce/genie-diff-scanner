import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import res_mk_projection_geometry as geometry


def test_both_forward_massive_branches_satisfy_unsquared_geometry():
    roots,regular=geometry.energy_crossings(5.,1.2,.998,mass=.939,final_mass=1.776,lower=1.776,upper=5.)
    assert regular and np.all(np.asarray(roots)>1.776)
    for ep in roots:
        np.testing.assert_allclose(geometry.cosine_at_w(5.,ep,1.2,mass=.939,final_mass=1.776),.998,rtol=1e-12)


def test_zero_cosine_keeps_unique_unsquared_root_and_its_derivative():
    def roots(c):return geometry.energy_crossings(3.,1.2,c,mass=1.,final_mass=.1,lower=.1,upper=3.)[0]
    expected=(1+6+.01-1.2**2)/(2*4)
    np.testing.assert_allclose(roots(0.),[.1,expected],rtol=1e-14)
    derivative=jax.jacfwd(roots)(jnp.asarray(0.))
    np.testing.assert_allclose(derivative,[0.,3/4*np.sqrt(expected**2-.01)],rtol=1e-13)


def test_absent_squared_tangent_does_not_mark_physical_topology():
    roots,regular=geometry.energy_crossings(4.,2.,-1.,mass=1.,final_mass=1.,lower=1.,upper=3.)
    np.testing.assert_array_equal(roots,[1.,1.]);assert regular
    physical,regular=geometry.energy_crossings(4.,2.,1.,mass=1.,final_mass=1.,lower=1.,upper=3.)
    np.testing.assert_allclose(physical,[5/3,5/3],rtol=1e-14);assert not regular


def test_vector_w_boundaries_broadcast_over_both_massive_branches():
    ws=jnp.array([1.2,1.3]);roots,regular=geometry.energy_crossings(5.,ws,.998,mass=.939,final_mass=1.776,lower=1.776,upper=5.)
    assert roots.shape==(2,2) and regular.shape==(2,)
    for w,pair in zip(ws,roots):
        for ep in pair:
            np.testing.assert_allclose(geometry.cosine_at_w(5.,ep,w,mass=.939,final_mass=1.776),.998,rtol=1e-12)


def _constant_integral(edges):
    width=edges[1:]-edges[:-1]
    # Collapsed panels are not evaluated by either consuming quadrature.
    return jnp.sum(jnp.where(width>0,width,0.))


def test_mapped_energy_cut_at_bin_endpoint_has_zero_artificial_area_derivative():
    root=(5-1.3**2)/(2*3.4)
    for low,high in ((root,1.),(.2,root)):
        def fn(w):
            edges,_=geometry.energy_panels(2.,jnp.array([w]),-.2,.2,mass=1.,final_mass=0.,energy_lower=low,energy_upper=high)
            return _constant_integral(edges)
        for w in (1.3-1e-6,1.3,1.3+1e-6):
            value,jvp=jax.jvp(fn,(jnp.asarray(w),),(jnp.asarray(1.),));_,pull=jax.vjp(fn,jnp.asarray(w))
            np.testing.assert_allclose([value,jvp,pull(jnp.asarray(1.))[0]],[high-low,0.,0.],atol=2e-14)


def test_mapped_cosine_cut_at_bin_endpoint_has_zero_artificial_area_derivative():
    # E=2,M=1,Eprime=.5,W=1 gives cosine=-.5 exactly.
    for low,high in ((-.5,.5),(-1.,-.5)):
        def fn(w):return _constant_integral(geometry.cosine_panels(2.,.5,jnp.array([w]),low,high,mass=1.,final_mass=0.))
        for w in (1-1e-6,1.,1+1e-6):
            value,jvp=jax.jvp(fn,(jnp.asarray(w),),(jnp.asarray(1.),));_,pull=jax.vjp(fn,jnp.asarray(w))
            np.testing.assert_allclose([value,jvp,pull(jnp.asarray(1.))[0]],[high-low,0.,0.],atol=2e-14)

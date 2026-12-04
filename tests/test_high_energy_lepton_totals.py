import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import high_energy_lepton_totals as model,high_energy_lepton as density,high_energy_born as born
C=born.Constants(1.16639e-5,80.385,91.1876,2.07002,2.48009)
CH=next(c for c in density.channels() if c.model=='HENuEl' and c.probe==12)
ME=.00051099895


def test_finite_interval_moments_and_moving_edges():
    def moments(v):
        n,w,valid,supported=model.outer_nodes({},CH,v[0],constants=C,electron_mass=ME,outgoing_mass=ME,n1_bounds=v[1:],order=16,log_panels=8)
        return jnp.asarray([jnp.sum(w*n**k) for k in range(4)])
    v=jnp.asarray([1e4,-.8,.3]);expected=np.asarray([(v[2]**(k+1)-v[1]**(k+1))/(k+1) for k in range(4)])
    np.testing.assert_allclose(jax.jit(moments)(v),expected,rtol=2e-12,atol=2e-13)
    jac=np.asarray(jax.jacfwd(moments)(v));np.testing.assert_allclose(jac[:,0],0.,atol=2e-14)
    np.testing.assert_allclose(jac[:,1],[-v[1]**k for k in range(4)],rtol=2e-11,atol=2e-12)
    np.testing.assert_allclose(jac[:,2],[v[2]**k for k in range(4)],rtol=2e-11,atol=2e-12)


def test_live_positive_radiator_boundary_measure():
    def width(e):
        return jnp.sum(model.outer_nodes({},CH,e,constants=C,electron_mass=ME,outgoing_mass=ME,order=20,log_panels=16)[1])
    e=.003
    expected=2-np.e*ME*(2*e+ME)/(2*e**2)-ME**2/(2*e**2)
    derivative=np.e*ME/e**2+(np.e+1)*ME**2/e**3
    np.testing.assert_allclose(width(e),expected,rtol=2e-12)
    np.testing.assert_allclose(jax.jit(jax.grad(width))(e),derivative,rtol=2e-11)


def test_threshold_and_unsupported_constants():
    n,w,valid,supported=model.outer_nodes({},CH,1.,constants=C,electron_mass=ME,outgoing_mass=1.77)
    assert bool(valid) and bool(supported) and np.all(np.asarray(w)==0)
    _,w,valid,_=model.outer_nodes({},CH,1e4,constants=C,electron_mass=ME,outgoing_mass=ME,n1_bounds=(.4,-.2))
    assert not bool(valid) and np.all(np.asarray(w)==0)
    _,_,_,supported=model.outer_nodes({},CH,1e4,constants=C._replace(mass_w=100.),electron_mass=ME,outgoing_mass=ME)
    assert not bool(supported)


def test_tiny_upper_q_panels_keep_live_angles_in_domain():
    channel=next(c for c in density.channels() if c.model=='HENuEl' and c.probe==14 and c.current=='NC')
    n,w,valid,supported=jax.jit(lambda e:model.outer_nodes({},channel,e,constants=C,electron_mass=.0005109989461,outgoing_mass=.0005109989461,order=8,log_panels=8))(1e4)
    active=np.asarray(w)!=0
    assert bool(valid) and bool(supported) and active.any()
    assert np.all(np.asarray(n)[active]>=-1.) and np.all(np.asarray(n)[active]<=1.)
    # At least one formerly invalid tiny panel is retained with positive measure.
    assert np.any((np.asarray(w)>0)&(np.asarray(w)<1e-14))

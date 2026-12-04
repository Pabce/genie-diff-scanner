"""Analytic moving partition and xy-measure identities, without native assets."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import dis_integrals as di,dis_structure as ds
from genie_diff_scanner.core import Current
from test_dis_general import P,CP
from test_res_dis import grid


def test_by_and_charm_inverse_partition_maps_stay_live():
    q=1.12;x=jnp.asarray([.02,.13,.47]);p=P['structure']
    xi=ds.scaling_variable(p,x,q,'BY',ds.Constants())
    np.testing.assert_allclose(di.inverse_scaling(p,xi,q,'BY'),x,rtol=2e-14)
    fn=lambda a:di.inverse_scaling({**p,'BY-A':a},xi,q,'BY')
    analytic=jax.jacfwd(fn)(p['BY-A']);h=1e-5
    np.testing.assert_allclose(analytic,(fn(p['BY-A']+h)-fn(p['BY-A']-h))/(2*h),rtol=2e-9)
    mass=.938272081;eta=2*x/(1+jnp.sqrt(1+4*mass**2*x*x/q));charm_xi=eta*(1+CP['charm']['Charm-Mass']**2/q)
    np.testing.assert_allclose(di.inverse_charm_xi(CP['charm'],charm_xi,q,mass),x,rtol=2e-14)


def test_xy_jacobian_integrates_constant_density_on_a_supported_box():
    e=50.;m=.938272081;ql,qh=.9,1.1;xl,xh=.05,.08
    for family,p in [('QPM',P),('CHARM',CP)]:
        x,y,weights,valid=di.nodes(grid(),p,e,family=family,mass=m,lepton_mass=.1056583745,current=Current.CC,
            q2_bounds=(ql,qh),x_bounds=(xl,xh),q_order=6,x_order=6,log_panels=2,pdf_model='BYPDF' if family=='QPM' else 'GRV98LO')
        assert valid
        expected=(qh-ql)*np.log(xh/xl)/(2*m*e)
        np.testing.assert_allclose(weights.sum(),expected,rtol=2e-11)
        active=weights>0
        assert np.all(np.asarray(x[active]>=xl)) and np.all(np.asarray(x[active]<=xh))
        q=2*m*e*x[active]*y[active]
        assert np.all(np.asarray(q>=ql)) and np.all(np.asarray(q<=qh))


def test_zero_geometry_has_zero_measure_and_reversed_bounds_invalid():
    args=dict(family='CHARM',mass=.938272081,lepton_mass=1.77686,current=Current.CC,pdf_model='GRV98LO')
    x,y,w,valid=di.nodes(grid(),CP,1.,**args)
    assert valid and w.sum()==0
    *_,valid=di.nodes(grid(),CP,20.,q2_bounds=(2.,1.),**args)
    assert not valid


def test_massless_fixed_x_crossing_matches_exact_backward_scattering_limit():
    e=20.;m=.938272081;x=jnp.asarray([.01,.03,.1,.4])
    lo,hi=di.q2_at_fixed_x(e,m,0.,x,current=Current.CC)
    np.testing.assert_array_equal(lo,jnp.zeros_like(x))
    np.testing.assert_allclose(hi,2*m*e*x/(1+m*x/(2*e)),rtol=3e-15)

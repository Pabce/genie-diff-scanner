"""Independent nonuniform-spline checks and native zero-neighbor identities."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from scipy.interpolate import CubicSpline
from genie_diff_scanner.core import Current
from genie_diff_scanner.models import kno_cached,dis_join
from test_agky_kno import parameters


def test_padded_not_a_knot_system_matches_independent_dense_interpolator():
    p=parameters();join={'Wcut':1.7,'NRB-EM-XSecScale':1.}
    for weight in (.1,0.,-.3):
        p['DIS-HMultWgt-vp-CC-m2']=weight
        c=jax.jit(lambda par:kno_cached.build(join,par,probe_pdg=14,hit_pdg=2212,current=Current.CC))(p)
        n=int(c.count);x=np.asarray(c.spline.x)[:n];y=np.asarray(c.spline.y)[:n]
        reference=CubicSpline(x,y,bc_type='not-a-knot')
        np.testing.assert_allclose(np.asarray(c.spline.second)[:n],reference(x,2),rtol=2e-9,atol=2e-8)
        if weight==0:assert n>300 and int(c.restart_index)>0
        if weight==.1:assert n==300 and int(c.restart_index)==0


def test_native_asymmetric_zero_neighbor_and_negative_values():
    def cache(values):
        s=dis_join.Spline(jnp.arange(4,dtype=float),jnp.asarray(values,dtype=float),jnp.zeros(4))
        return kno_cached.Cache(s,jnp.asarray(4),jnp.asarray(0),jnp.asarray(True),jnp.asarray(True))
    np.testing.assert_allclose(kno_cached.spline_value(cache([1.,2.,0.,1.]),1.25),.5)
    np.testing.assert_allclose(kno_cached.spline_value(cache([1.,0.,2.,1.]),1.25),.5)
    np.testing.assert_allclose(kno_cached.spline_value(cache([-1.,-2.,-3.,-4.]),1.25),-2.25)
    assert kno_cached.spline_value(cache([0.,0.,0.,0.]),1.25)==0


def test_exact_native_zero_knot_uses_left_interval():
    for x in ([0.,1.,2.,3.],[0.,1.,2.2,3.]):
        s=dis_join.Spline(jnp.asarray(x),jnp.asarray([1.,0.,2.,3.]),jnp.zeros(4))
        c=kno_cached.Cache(s,jnp.asarray(4),jnp.asarray(0),jnp.asarray(True),jnp.asarray(True))
        fn=jax.jit(lambda w:kno_cached.spline_value(c,w))
        assert fn(1.)==1.
        np.testing.assert_allclose(fn(np.nextafter(1.,0.)),1.,rtol=0,atol=3e-16)
        assert fn(np.nextafter(1.,2.))<1e-14

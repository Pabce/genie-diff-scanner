import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.numerics import cut_measure as cm
from genie_diff_scanner.models.dis_join import Spline


def polynomial_measure(edges,order=8):
    nodes,_=np.polynomial.legendre.leggauss(order)
    x=(np.asarray(edges[1:])+edges[:-1])[:,None]/2+np.diff(edges)[:,None]*nodes/2
    return cm.prepare(edges,(1+x+x*x)[...,None])


def test_gaussian_primitive_and_moving_boundary_derivative():
    edges=np.array([1.,1.2,1.51,1.9]);m=polynomial_measure(edges)
    primitive=lambda x:x+x*x/2+x*x*x/3
    for cut in [1.01,1.2,1.44,1.51,1.89]:
        value=cm.prefix(m,cut)[0,0]
        derivative=jax.grad(lambda c:cm.prefix(m,c)[0,0])(cut)
        np.testing.assert_allclose(value,primitive(cut)-primitive(1),atol=2e-13)
        np.testing.assert_allclose(derivative,1+cut+cut*cut,atol=2e-12)
    assert jax.grad(lambda c:cm.prefix(m,c)[0,0])(.9)==0.


def test_join_derivative_contains_jump_and_live_spline_bulk():
    m=polynomial_measure(np.array([1.,1.13,1.44,1.7,2.]))
    # S(x;c)=c*x, nrb=.7. Native spline is linear, but changes with cut.
    def value(c):
        s=Spline(jnp.array([1.,1.5,2.]),c*jnp.array([1.,1.5,2.]),jnp.zeros(3))
        return cm.joined(m,s,c,.7)[0]
    cut=1.43
    bulk=.7*((cut**2-1)/2+(cut**3-1)/3+(cut**4-1)/4)
    surface=(.7*cut*cut-1)*(1+cut+cut*cut)
    np.testing.assert_allclose(jax.grad(value)(cut),bulk+surface,atol=2e-12)
    h=1e-5
    np.testing.assert_allclose(jax.grad(value)(cut),(value(cut+h)-value(cut-h))/(2*h),rtol=2e-9)


def test_tiny_spline_intervals_keep_finite_differences_stable():
    from genie_diff_scanner.models import dis_join,dis_em
    from genie_diff_scanner.models.inelastic_common import Common
    m=polynomial_measure(np.linspace(1.08,1.4,31),10)
    def value(cut):return cm.joined(m,dis_join.build(dis_em.Parameters(),Common(wcut=cut),False),cut,1.2)[0]
    for cut in [1.1,1.3]:
        h=1e-7
        np.testing.assert_allclose(jax.grad(value)(cut),(value(cut+h)-value(cut-h))/(2*h),rtol=2e-7,atol=1e-7)


def test_crossing_cut_lifts_dis_nrb_product_degeneracy_and_retains_atoms():
    from genie_diff_scanner.observables import cut_density_c12 as cd,c12
    edges=np.array([1.2,1.4,1.6]);m=polynomial_measure(edges)
    res=cm.prepare(edges,np.ones((2,8,4)))
    point=cd.Prepared(res,(m,m),np.array([1.45,1.45]),np.zeros((2,4)),np.array([1.45,1.45]),np.zeros(2),np.array(.2))
    plan=cd.assemble([point]);p=c12.Parameters()
    def dis(z,cut):
        pp=p._replace(inelastic=p.inelastic._replace(common=p.inelastic.common._replace(wcut=cut),dis=p.inelastic.dis._replace(scale=z[0],nrb_scale=z[1])))
        return cd.values(plan,pp)[0,1]
    high=jax.grad(dis)(jnp.ones(2),1.7);crossed=jax.grad(dis)(jnp.ones(2),1.4)
    np.testing.assert_allclose(high[0],high[1],rtol=1e-12)
    assert crossed[0]>crossed[1]>0
    atom=point._replace(atom_dis=np.ones(2))
    pp=p._replace(inelastic=p.inelastic._replace(common=p.inelastic.common._replace(wcut=1.45)))
    assert np.isnan(cd.values(cd.assemble([atom]),pp)).all()

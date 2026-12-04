"""Exact fit specialization, live spline dependence, and explicit domain limits."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import res_em,res_basis,dis_join,dis_em
from genie_diff_scanner.models.inelastic_common import Common
from genie_diff_scanner.numerics import spline_quadrature as sq
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
from genie_diff_scanner.observables import prepared_c12 as fast,c12


@pytest.mark.parametrize('neutron',[False,True])
def test_res_basis_matches_values_and_all_res_parameter_derivatives(neutron):
    p=res_em.Parameters(mv=.79,omega=1.12);c=Common();nr=gauss_legendre(128)
    def factored(p):
        norm=res_em.normalizations(p,c,nr)
        a=res_basis.coefficients(p,c,2.3,1.53,.31,neutron,norm)
        return p.scale*(a@jnp.array([p.omega,1.,1/p.omega,1/p.omega**2]))/(1+.31/p.mv**2)**4
    def reference(p):
        return res_em.raw_channels(p,c,2.3,1.53,.31,neutron,res_em.normalizations(p,c,nr)).sum()
    np.testing.assert_allclose(factored(p),reference(p),rtol=3e-14)
    ga=jax.jit(jax.grad(factored))(p);gb=jax.jit(jax.grad(reference))(p)
    for a,b in zip(jax.tree.leaves(ga),jax.tree.leaves(gb)):np.testing.assert_allclose(a,b,rtol=2e-12,atol=1e-9)


def test_prefix_sum_equals_native_spline_and_live_cut_derivative():
    rng=np.random.default_rng(17)
    pairs=[(rng.uniform(1.081,1.66,1753),rng.uniform(0,2,1753)),(rng.uniform(1.082,1.64,991),rng.uniform(0,2,991))]
    m=sq.prepare(pairs);p=dis_em.Parameters();c=Common()
    def summed(cut):return sq.integrate(m,dis_join.build(p,c._replace(wcut=cut),False),2)
    def reference(cut):
        spline=dis_join.build(p,c._replace(wcut=cut),False)
        return jnp.stack([jnp.sum(dis_join.evaluate(spline,jnp.asarray(x))*w) for x,w in pairs])
    a=jax.jit(summed);b=jax.jit(reference)
    for cut in (1.69,1.7,1.73,1.81):
        np.testing.assert_allclose(a(cut),b(cut),rtol=2e-9,atol=1e-8)
        ga=jax.jacfwd(a)(cut);gb=jax.jacfwd(b)(cut)
        np.testing.assert_allclose(ga,gb,rtol=3e-8,atol=1e-6)
    assert np.max(abs(np.array(jax.jacfwd(a)(1.7))))>1.
    h=1e-6
    np.testing.assert_allclose(jax.jacfwd(a)(1.7),(b(1.7+h)-b(1.7-h))/(2*h),rtol=2e-5,atol=1e-5)


def test_negative_spline_extremum_is_rejected_instead_of_ignoring_clamp():
    # Positive endpoints, negative interior: endpoint-only validation is wrong.
    s=dis_join.Spline(jnp.array([1.,2.]),jnp.array([.1,.1]),jnp.array([10.,10.]))
    m=sq.prepare([(np.array([1.3,1.5]),np.ones(2))])
    assert np.isnan(sq.integrate(m,s,1)).all()


def test_prepared_domain_and_full_parameter_api_are_separate():
    p=c12.Parameters();dummy=dict(tensor=np.ones(2),res=np.ones(4),q2=.2,ceiling=1.68,
                                species=[(np.array([1.4]),np.ones(1))]*2)
    plan=fast.assemble([dummy],p);theta=jnp.array([1.,1.,1.,.84,1.05,1.7,1.,1.])
    assert np.isfinite(fast.values(plan,theta)).all()
    assert np.isnan(fast.values(plan,theta.at[5].set(1.67))).all()
    assert np.isnan(fast.values(plan,theta.at[5].set(2.9))).all()
    assert np.isnan(fast.values(plan,theta.at[3].set(0.))).all()
    with pytest.raises(ValueError,match='eight'):fast.values(plan,theta[:-1])
    # The general model still exposes resonance masses, not just eight controls.
    q=c12.replace(p,'res.masses.0',1.24)
    assert q.inelastic.res.masses[0]==1.24


def test_support_certificate_bounds_dense_native_states():
    from genie_diff_scanner.models import nuclear_c12,inelastic_bound as b
    p=c12.Parameters().inelastic;e=1.501;ep=e-.886;co=np.cos(np.deg2rad(37.5))
    ceiling=fast.support_ceiling(p,e,ep,co)
    pn=jnp.linspace(0,.269,1001);q0,q3,q2=b.lab_kinematics(p.common,e,ep,co)[2:5]
    for neutron,pdg in [(False,p.common.proton_mass),(True,p.common.neutron_mass)]:
        en=nuclear_c12.bound_energy(p.nuclear,pn,neutron);m=jnp.sqrt(en*en-pn*pn)
        numerator=2*en*q0-q2+2*pn*q3
        w=jnp.sqrt(m*m+numerator);wo=jnp.sqrt(pdg*pdg+pdg*numerator/m)
        assert float(jnp.maximum(w.max(),wo.max()))<float(ceiling)<1.7


def test_prefix_sum_includes_spline_endpoints_and_zero_measures():
    s=dis_join.Spline(jnp.array([1.,1.5,2.]),jnp.array([1.,2.,1.]),jnp.zeros(3))
    m=sq.prepare([(np.array([1.,1.5,2.]),np.array([2.,3.,4.])),(np.array([0.]),np.zeros(1))])
    np.testing.assert_allclose(sq.integrate(m,s,2),[12.,0.],atol=1e-12)

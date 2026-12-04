import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import coherent_ar_nucleus as n,coherent_ar_eikonal as e
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
from genie_diff_scanner.core.contracts import Status


def constants():
    hb=.19733
    return e.Constants(hb,.9389185/hb,.13957039/hb,1.232/hb,.17,2.13)


def test_density_keeps_native_harmonic_tail_normalization():
    g=n.native_geometry(12);rule=gauss_legendre(128)
    d=n.density(0.,mass_number=12,geometry=g,rule=rule)
    u=g.radius_max/g.radius;dt=3*g.diffuseness+2
    exact=jnp.pi*.5*(jnp.sqrt(jnp.pi)*dt*g.radius**3*jax.scipy.special.erf(u)
                       -2*g.radius_max*jnp.exp(-u*u)*(dt*g.radius**2+2*g.diffuseness*g.radius_max**2))
    literal=n.normalization(g,g.radius,g.diffuseness,rule,harmonic=True)
    assert abs(float(literal-exact))>1e-7
    np.testing.assert_allclose(d.matter,12/literal,rtol=0,atol=0)


def test_native_sampling_is_rounded_and_reflected():
    x=n.sample_points(-2.,3.,panels=1);y,w=n.native_rule20()
    np.testing.assert_allclose(x[:10],.5-2.5*y,rtol=0,atol=0)
    np.testing.assert_allclose(x[10:],(1.-x[:10])[::-1],rtol=0,atol=0)
    assert not np.array_equal(np.asarray(x),.5+2.5*np.polynomial.legendre.leggauss(20)[0])
    assert abs(float(2*w.sum())-2)<1e-9


def test_complex_wave_coordinates_have_finite_jit_jvp_vjp():
    c=constants();g=n.native_geometry(12);rule=gauss_legendre(64)
    def fn(x):
        r=e.element(*x,mass_number=12,charge=6,geometry=g,pion_mass=c.charged_pion_mass,constants=c,normalization_rule=rule)
        return jnp.stack((r.value.real,r.value.imag))
    x=jnp.array([.8,.3,1.8]);v=jnp.array([.1,-.2,.3]);cot=jnp.array([.3,-.7])
    primal,tangent=jax.jit(lambda x,v:jax.jvp(fn,(x,),(v,)))(x,v)
    _,pullback=jax.vjp(fn,x);reverse=pullback(cot)[0]
    assert np.isfinite(primal).all() and np.isfinite(tangent).all()
    np.testing.assert_allclose(cot@tangent,reverse@v,rtol=2e-12,atol=1e-12)


def test_invalid_and_unqualified_path_are_distinct():
    c=constants();g=n.native_geometry(12);kw=dict(mass_number=12,charge=6,geometry=g,pion_mass=c.charged_pion_mass,constants=c,normalization_rule=gauss_legendre(64))
    assert e.element(.8,1.1,1.8,**kw).value_status==Status.INVALID_INPUT
    assert e.element(.8,.3,c.charged_pion_mass,**kw).value_status==Status.UNQUALIFIED
    assert e.element(.8,.3,1.8,**kw).gradient_status==Status.UNQUALIFIED
    assert n.density(float('nan'),mass_number=12,geometry=g,rule=kw['normalization_rule']).value_status==Status.INVALID_INPUT


def test_fermi_density_uses_unit_interval_rule():
    # Fresh public-native ARSampledNucleus receipt in coherent-ar/dependencies-v3.
    result=n.density(0.,mass_number=40,geometry=n.native_geometry(40),rule=gauss_legendre(256))
    np.testing.assert_allclose(result.matter,.1761040252316616,rtol=2e-11)
    np.testing.assert_allclose(result.centres,.17571449629716293,rtol=2e-11)
    bad=(jnp.array([-.5,.5]),jnp.array([.5,.5]))
    assert n.density(0.,mass_number=40,geometry=n.native_geometry(40),rule=bad).value_status==Status.INVALID_INPUT

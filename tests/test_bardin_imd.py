"""Independent integral identities and malformed/empty-domain behavior."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import quad
from genie_diff_scanner.models import bardin_imd as b,bardin_integrals as bi


def test_truncated_li2_integral_and_analytic_derivative():
    fn=jax.jit(lambda z:b.li2_truncated(z,order=128))
    derivative=jax.jit(jax.grad(lambda z:b.li2_truncated(z,order=128)))
    for z in (-1e5,-100.,-.1,0.,.1,.99,1.):
        reference=quad(lambda t:np.log1p(-z*t)/t,.01,.99,epsabs=2e-12,epsrel=2e-13)[0]
        exact_slope=(np.log1p(-.99*z)-np.log1p(-.01*z))/z if z else -.98
        assert float(fn(z))==pytest.approx(reference,rel=2e-12,abs=2e-13)
        assert float(derivative(z))==pytest.approx(exact_slope,rel=3e-12,abs=2e-13)
    assert np.isnan(fn(1.01))


def test_live_bin_measure_and_endpoint_derivatives():
    def width(q):
        _,weights=bi.nodes(q[0],q[1],q[2],order=8)
        return jnp.sum(weights)
    q=jnp.array([20.,.05,.2])
    assert float(width(q))==pytest.approx(.15,abs=2e-16)
    np.testing.assert_allclose(jax.jacfwd(width)(q),[0.,-1.,1.],rtol=0,atol=5e-16)
    full=lambda e:jnp.sum(bi.nodes(e,0.,1.,order=8)[1])
    _,hi,_=b.support(20.)
    assert float(full(20.))==pytest.approx(float(hi)-(1-(1-1e-5)),rel=2e-15)
    me=b.Constants().electron_mass;fm=b.leptonic.MUON_MASS
    expected=(fm*fm+me*me)/(2*me*20.**2)
    assert float(jax.grad(full)(20.))==pytest.approx(expected,rel=2e-14)


def test_empty_support_cannot_mask_invalid_parameters():
    integral=jax.jit(lambda e:bi.full_support_total({},e,order=8,li2_order=32))
    assert float(integral(5.))==0.
    assert float(jax.grad(integral)(5.))==0.
    for bad in (np.nan,np.inf,-np.inf):
        assert np.isnan(integral(bad))
        assert np.isnan(bi.integral({},20.,0.,0.,order=8,constants=b.Constants(alpha=bad)))
        assert np.isnan(bi.integral({},20.,bad,0.,order=8))
    assert np.isnan(bi.integral({},20.,.5,.1,order=8))
    assert np.isnan(bi.full_support_total({},20.,order=8,electrons=.5))


def test_density_multiplicity_and_compiled_rate_constant():
    fn=lambda gf:b.density({},20.,.2,constants=b.Constants(fermi_constant=gf))
    gf=b.Constants().fermi_constant;value=fn(gf)
    assert float(b.density({},20.,.2,electrons=26))==pytest.approx(26*float(value),rel=2e-15)
    assert float(jax.grad(fn)(gf))==pytest.approx(2*float(value)/gf,rel=2e-14)
    with pytest.raises(ValueError):b.density({'FermiConstant':gf},20.,.2)
    with pytest.raises(NotImplementedError):b.density({},20.,.2,probe=-14)


def test_energy_projection_measure_and_reversed_bin():
    e=20.;lo,hi=16.,18.
    ylo,yhi=1-hi/e,1-lo/e
    a=bi.energy_bin({},e,lo,hi,order=32)
    assert float(a)==pytest.approx(float(bi.integral({},e,ylo,yhi,order=32)),rel=1e-15)
    assert float(bi.energy_density({},e,17.))*e==pytest.approx(float(b.density({},e,.15)),rel=2e-15)
    assert np.isnan(bi.energy_bin({},e,hi,lo,order=8))


def test_native_mesh_cut_preserves_measure_and_jump_boundary_derivative():
    me=b.Constants().electron_mass;mm=b.Constants().muon_mass
    def cut(e):return (1-mm*mm/(2*me*e))/(1-bi.NATIVE_LI2_SWITCH)
    def integral(e):
        y,w=bi.nodes(e,0.,1.,order=8,li2_profile='native_qk31')
        return jnp.sum(w*jnp.where(y<cut(e),2.,5.))
    e=20.;lo,hi,_=b.support(e)
    expected=2*(cut(e)-lo)+5*(hi-cut(e))
    assert float(integral(e))==pytest.approx(float(expected),rel=2e-15)
    derivative=5*jax.grad(lambda energy:b.support(energy)[1])(e)-3*jax.grad(cut)(e)
    assert float(jax.grad(integral)(e))==pytest.approx(float(derivative),rel=3e-15)
    for energy in (5.,11.,20.,1e4):
        a=bi.nodes(energy,0.,1.,order=8)[1].sum()
        z=bi.nodes(energy,0.,1.,order=8,li2_profile='native_qk31')[1].sum()
        assert float(z)==pytest.approx(float(a),rel=3e-15,abs=1e-17)


def test_li2_numerical_profile_is_explicit():
    for profile in ('converged','native_qk31'):
        assert np.isfinite(b.density({},20.,.2,li2_profile=profile))
        assert np.isnan(bi.integral({},20.,0.,0.,order=8,
            constants=b.Constants(alpha=np.nan),li2_profile=profile))
    with pytest.raises(ValueError):b.density({},20.,.2,li2_profile='automatic')
    with pytest.raises(ValueError):bi.nodes(20.,0.,1.,li2_profile='automatic')

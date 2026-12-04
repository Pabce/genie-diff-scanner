"""Independent analytic controls for MEC-specific normalization and support."""
import math
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.assets.tensors import Tensor
from genie_diff_scanner.models import qe_c12 as qe, mec_c12 as mec
from genie_diff_scanner.models.tensor_em import OK, NONSMOOTH, INVALID, NONCONVERGED, GEV2_TO_NB
from genie_diff_scanner.observables import mec_bins
from genie_diff_scanner.observables.tensor_bins import Bin
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre


def synthetic_table(q0=(0.,.25,.5,2.),linear=False):
    x=jnp.array(q0);y=jnp.array([0.,.2,.7,2.]);xx,yy=jnp.meshgrid(x,y,indexing='ij')
    w00=2+3*xx if linear else jnp.ones_like(xx)*2
    wxx=1+.4*xx if linear else jnp.ones_like(xx)
    return Tensor(x,y,jnp.stack([w00,0*xx,wxx,0*xx,0*xx],axis=-1))


def scalar_mec(p,e,ep,c):
    """Independent scalar formula for the linear synthetic tensor."""
    ki=math.sqrt(e*e-p.electron_mass**2);kf=math.sqrt(ep*ep-p.electron_mass**2)
    q3sq=ki*ki+kf*kf-2*ki*kf*c;q2=q3sq-(e-ep)**2
    x=e-ep+2*p.carbon_removal_energy
    response=(q2/q3sq)**2*(2+3*x)*(1+c)/2+((1-c)+q2*(1+c)/(2*q3sq))*(1+.4*x)/2
    return 2*math.pi*(2*ep*p.alpha/q2)**2*response*p.scale*GEV2_TO_NB


def test_one_inclusive_channel_has_no_qe_species_factor():
    t=synthetic_table();p=mec.Parameters()
    m=mec.density(mec.Model(t),p,.56313,.32137,.8037)
    q=qe.density(qe.Model(t,t),p,.56313,.32137,.8037)
    assert m.channels.shape==(1,) and mec.CHANNELS==('MEC_inclusive',)
    np.testing.assert_allclose(q.species,jnp.repeat(3*m.channels,2),rtol=1e-13)
    np.testing.assert_allclose(m.total,m.channels[0])


def test_em_shift_and_all_exposed_gradients_against_independent_formula():
    p=mec.Parameters();model=mec.Model(synthetic_table(linear=True));e,ep,c=.56313,.32137,.8037
    r,g=mec.value_and_jacobian(model,p,e,ep,c)
    assert r.status==OK
    np.testing.assert_allclose(r.total,scalar_mec(p,e,ep,c),rtol=1e-13)
    for name,h in [('scale',1e-5),('carbon_removal_energy',1e-5),('alpha',1e-7),('electron_mass',1e-6)]:
        fd=(scalar_mec(p._replace(**{name:getattr(p,name)+h}),e,ep,c)-scalar_mec(p._replace(**{name:getattr(p,name)-h}),e,ep,c))/(2*h)
        np.testing.assert_allclose(getattr(g,name),[fd],rtol=2e-5,atol=1e-5)
    assert abs(float(g.carbon_removal_energy[0]))>1
    np.testing.assert_array_equal(g.q2_min,[0])
    np.testing.assert_allclose(mec.energy_shift(p),-.04)


def test_shifted_support_is_not_a_q2_shift():
    model=mec.Model(synthetic_table(q0=(0.,.1,.2,.28)))
    p=mec.Parameters()
    # q0=.27 is inside the unshifted domain but q0+2Eb=.31 is outside.
    r=mec.density(model,p,.56,.29,.7)
    assert r.status==OK;np.testing.assert_array_equal(r.channels,[0])
    # Changing binding must not change the physical Q2 floor.
    for eb in (.001,.02,.08):
        r=mec.density(mec.Model(synthetic_table()),p._replace(carbon_removal_energy=eb),.56,.42,.99999)
        np.testing.assert_array_equal(r.channels,[0])


def test_moving_removal_energy_support_boundary_has_leibniz_term():
    model=mec.Model(synthetic_table(q0=(0.,.1,.2,.28)))
    p=mec.Parameters();b=Bin(.29,.39,.5,.6);e=.56
    result,g=jax.jit(mec_bins.bin_value_and_jacobian)(model,p,e,b,gauss_legendre(12))
    assert result.status==OK
    # Constant tensor: only the lower Eprime endpoint moves, at speed +2.
    lower=e+2*p.carbon_removal_energy-.28
    x,w=np.polynomial.legendre.leggauss(80);cos=.5+.1*(x+1)/2
    flux=np.array([mec.density(model,p,e,lower+1e-12,c).total for c in cos])
    expected=-2*.05*np.dot(w,flux)
    np.testing.assert_allclose(g.carbon_removal_energy,[expected],rtol=1e-9)
    assert expected<0
    # Interior fixed-point derivative would be zero for this constant table.
    _,point_grad=mec.value_and_jacobian(model,p,e,.36,.55)
    np.testing.assert_array_equal(point_grad.carbon_removal_energy,[0])


def test_mec_bin_convergence_and_statuses():
    model=mec.Model(synthetic_table(linear=True));p=mec.Parameters(q2_min=.03);b=Bin(.29,.39,.85,.99)
    r=mec_bins.checked_bin(model,p,.56,b,gauss_legendre(12),gauss_legendre(24))
    assert r.prediction.status==OK and np.isfinite(np.asarray(r.jacobian)).all()
    bad=mec_bins.checked_bin(model,p,.56,b,gauss_legendre(2),gauss_legendre(4),rtol=0,atol=0,grad_rtol=0,grad_atol=0)
    assert bad.prediction.status==NONCONVERGED and np.isnan(np.asarray(bad.jacobian)).all()
    invalid=mec.density(model,p,.56,.6,.9)
    assert invalid.status==INVALID and np.isnan(invalid.channels).all()
    support=mec.Model(synthetic_table(q0=(0.,.1,.2,.28)))
    # Exactly shifted q0 support endpoint at a bin corner.
    r=mec_bins.checked_bin(support,p,.56,Bin(.32,.39,.5,.6),gauss_legendre(4),gauss_legendre(8))
    assert r.prediction.status==NONSMOOTH and np.isnan(np.asarray(r.jacobian)).all()


def test_strict_mec_assets_and_explicit_capabilities(tmp_path):
    path=tmp_path/'mec.dat'
    path.write_text('synthetic\n6 12 MEC_EM 2 2\n0 .005 .005 0 .005 .005\n'+'0 '*20)
    model,assets=mec.load_c12(path,expected_sha256=None)
    assert assets[0].compatibility_zero_rows==0
    with pytest.raises(ValueError,match='hash'):mec.load_c12(path)
    path.write_text('synthetic\n6 12 MEC_EM 2 2\n0 .005 .005 0 .005 .005\n'+'0 '*15)
    with pytest.raises(ValueError,match='Malformed'):mec.load_c12(path,expected_sha256=None)
    for name in ('PairRatio','MECScaleAlg','QvalueShifterAlg','tensor_internal_parameters','QEL-EM-XSecScale'):
        with pytest.raises(NotImplementedError):mec.require_parameters([name])
    assert mec.require_parameters(['RFG-NucRemovalE@Pdg=1000060120'])==('carbon_removal_energy',)
    with pytest.raises(NotImplementedError):mec.load_c12(path,target=1000180400)


def test_mec_point_knots_and_jit_batch():
    model=mec.Model(synthetic_table());p=mec.Parameters()
    # q0=.21, corrected q0=.25 is a native knot.
    r,g=mec.value_and_jacobian(model,p,.56,.35,.7)
    assert r.status==NONSMOOTH and np.isnan(np.asarray(g)).all()
    f=jax.jit(jax.vmap(lambda ep:mec.density(model,p,.56,ep,.7).channels))
    assert f(jnp.array([.30,.32,.37])).shape==(3,1)


def test_bin_derivative_at_angular_support_crossings_converges():
    # q3 support crosses the lower angular edge inside one q0 cell. A bin-value
    # convergence test alone can miss the derivative error if that crossing is
    # not also used to split the outer energy integral.
    t=synthetic_table(q0=(.005,.1,.2,.28))
    t=t._replace(q3=jnp.array([.005,.1,.2,.35]))
    model=mec.Model(t);p=mec.Parameters();e=.56;b=Bin(.29,.39,.8,.9)
    lo=e+2*p.carbon_removal_energy-.28
    kf=math.sqrt(lo*lo-p.electron_mass**2)
    cl=max(b.cosine_min,(e*e+kf*kf-.35**2)/(2*e*kf))
    x,w=np.polynomial.legendre.leggauss(80)
    c=cl+(b.cosine_max-cl)*(x+1)/2
    flux=np.array([mec.density(model,p,e,lo+1e-12,cc).total for cc in c])
    expected=-(b.cosine_max-cl)*np.dot(w,flux)
    for n in (4,8):
        r,g=mec_bins.bin_value_and_jacobian(model,p,e,b,gauss_legendre(n))
        assert r.status==OK
        np.testing.assert_allclose(g.carbon_removal_energy,[expected],rtol=1e-6)

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.assets.tensors import Tensor
from genie_diff_scanner.core.contracts import Status
from genie_diff_scanner.models import mec_general as m
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre


def setup(probe=11,target=None):
    target=target or m.Target(40,18)
    profile,kfs=m.profile_from_table(target,probe,{1000060120:(.228,.23),1000180400:(.241,.25)})
    p={m.CARBON_REMOVAL:.02,m.removal_key(target.a):.028,profile.scale_key:1.,**kfs}
    p['EM-Q2-min' if profile.em else 'CKM-Vud']=.02 if profile.em else .97417
    axis=jnp.array([0.,.25,.6,1.2])
    values=jnp.broadcast_to(jnp.array([.3,.1,1.,-.2,.2]),(4,4,5))
    return Tensor(axis,axis,values),profile,p


def test_component_axis_status_and_active_control_contract():
    tensor,profile,p=setup()
    result=m.differential(tensor,profile,p,1.,.7,.9)
    assert result.values.shape==(1,) and result.total.shape==()
    assert result.value_status[0]==Status.OK
    assert np.isnan(result.errors).all()
    assert m.PROJECTION_MEASURE.kind=='integral'
    np.testing.assert_allclose(result.total,result.values[0])
    assert m.differential(None,profile,p,1.,.7,.9).value_status[0]==Status.MISSING_ASSET
    invalid=m.differential(tensor,profile,dict(p,**{profile.scale_key:-1.}),1.,.1,-1.)
    assert invalid.value_status[0]==Status.INVALID_INPUT and np.isnan(invalid.total)
    zero=m.differential(tensor,profile,p,1.,.7,-1.)
    assert zero.total==0 and zero.value_status[0]==Status.PHYSICAL_ZERO
    with pytest.raises(ValueError,match='unsupported/inactive'):
        m.differential(tensor,profile,dict(p,**{'MEC-NC-XSecScale':1.}),1.,.7,.9)
    with pytest.raises(NotImplementedError):m.Profile(m.Target(12,6),-11)


@pytest.mark.parametrize('probe',[11,12,-12,14,-14,16,-16])
def test_live_normalization_derivatives_and_jit(probe):
    tensor,profile,p=setup(probe)
    energy=5. if abs(probe)==16 else 1.;kin=energy-profile.final_mass-.3
    cosine=.98 if energy==5. else .85
    fn=lambda pp:m.differential(tensor,profile,pp,energy,kin,cosine).total
    value=jax.jit(fn)(p);jac=jax.jacfwd(fn)(p)
    assert np.isfinite(value) and value>0
    np.testing.assert_allclose(jac[profile.scale_key],value/p[profile.scale_key],rtol=2e-14)
    key=m.kf_key(profile.table_name,profile.kf_target_pdg)
    np.testing.assert_allclose(jac[key],2*value/p[key],rtol=2e-14)
    if not profile.em:np.testing.assert_allclose(jac['CKM-Vud'],2*value/p['CKM-Vud'],rtol=2e-14)


def test_target_shift_aliases_optional_relative_shift_and_projection_invalidity():
    tensor,profile,p=setup()
    p['QvalueShiftDefault']=.2
    profile=m.Profile(profile.target,profile.probe,kf_target_pdg=1000180400,qvalue_shifter=True,reference_q_value=.0168)
    assert m.energy_shift(profile,p)==pytest.approx(2*(.028-.02)+(.0168+2*(.028-.02))*.2-.04)
    assert m.removal_key(40)==m.REMOVAL_PREFIX+'1000180400'
    assert m.removal_key(58)==m.REMOVAL_PREFIX+'1000260560'
    assert m.removal_key(197)==m.REMOVAL_PREFIX+'1000501190'
    bad=dict(p,**{profile.scale_key:-1.})
    result=m.integral_q0_q3(tensor,profile,bad,1.,(.7,.8,2.,3.),gauss_legendre(2))
    assert result.value_status[0]==Status.INVALID_INPUT and np.isnan(result.total)
    result=m.integral_q0_q3(tensor,profile,p,1.,(.7,.8,2.,3.),gauss_legendre(2))
    assert result.total==0 and result.value_status[0]==Status.PHYSICAL_ZERO


def test_below_final_mass_projection_is_physical_zero_with_finite_derivative():
    tensor,profile,p=setup(14)
    fn=lambda energy:m.integral_q0_q3(tensor,profile,p,energy,(.1,.2,.3,.4),gauss_legendre(2)).total
    value,derivative=jax.jit(jax.value_and_grad(fn))(.05)
    assert value==0 and derivative==0


def test_invalid_optional_spline_is_not_hidden_by_zero_support():
    tensor,profile,p=setup()
    profile=m.Profile(profile.target,11,kf_target_pdg=1000180400,scale_vs_w=True)
    p.update({'MECScaleVsW-Default-Weight':1.,'MECScaleVsW-LowerLimitQ0':jnp.array([.1,.2]),
              'MECScaleVsW-LowerLimitQ3':jnp.array([.3,.3])})
    result=m.differential(tensor,profile,p,1.,.7,-1.)
    assert result.value_status[0]==Status.INVALID_INPUT and np.isnan(result.total)


def test_cut_crossing_projection_derivative_includes_moving_boundary_flux():
    tensor,profile,p=setup()
    bounds=(.21,.25,.26,.30);rule=gauss_legendre(8)
    fn=lambda cut:m.integral_q0_q3(tensor,profile,dict(p,**{'EM-Q2-min':cut}),1.,bounds,rule).total
    value,derivative=jax.jit(jax.value_and_grad(fn))(.02)
    # Independent one-dimensional Leibniz flux along q3=sqrt(q0²+cut).
    nodes,weights=np.polynomial.legendre.leggauss(32)
    lower=np.sqrt(bounds[2]**2-.02);upper=bounds[1]
    q0=(lower+upper)/2+(upper-lower)/2*nodes
    def flux(q):
        kinetic=1.-q-profile.final_mass;kf=jnp.sqrt(kinetic*kinetic+2*kinetic*profile.final_mass)
        q3=jnp.sqrt(q*q+.02);cosine=(1.+kf*kf-q3*q3)/(2*kf)
        # A nextafter toward support is unnecessary: evaluate with an inactive
        # lower cut so roundoff at equality cannot introduce a pointwise zero.
        density=m.differential(tensor,profile,dict(p,**{'EM-Q2-min':.019}),1.,kinetic,cosine).total
        return -density/(2*kf)
    expected=(upper-lower)/2*np.dot(weights,np.asarray(jax.vmap(flux)(jnp.asarray(q0))))
    assert value>0 and derivative<0
    np.testing.assert_allclose(derivative,expected,rtol=2e-9,atol=1e-16)

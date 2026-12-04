import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.inference.fit_spec import FitSpec,Coordinate
from genie_diff_scanner.inference.preparation import strategy,cache_key,PreparedFit,prepare,_point_checkpoint
from genie_diff_scanner.observables import c12,prepared_c12,inelastic_c12
from genie_diff_scanner.models import dis_join,mec_c12
from test_qe_c12 import constant_model
from test_mec_c12 import synthetic_table
from test_res_dis import grid


def bind(*names):return FitSpec(tuple(Coordinate(n) for n in names)).bind()


def test_alias_duplicates_phase_two_discrete_inactive_and_nonsmooth():
    with pytest.raises(ValueError,match='Duplicate'):bind('RES-Mv','inelastic.res.mv')
    with pytest.raises(ValueError,match='phase two'):bind('inelastic.res.masses.0')
    with pytest.raises(ValueError,match='phase two'):bind('C12-density-a')
    with pytest.raises(ValueError,match='discrete'):bind('UseDRJoinScheme')
    with pytest.raises(ValueError,match='inactive'):bind('WeinbergAngle')
    with pytest.raises(ValueError,match='inactive'):bind('inelastic.dis.weinberg_angle')
    with pytest.raises(ValueError,match='phase-one work'):bind('EM-Q2-min')
    with pytest.raises(ValueError,match='nonsmooth'):bind('PDF-Q2min')
    with pytest.raises(ValueError,match='not implemented'):bind('SRC-Fraction')


def test_scaled_shared_parameter_and_explicit_priors():
    bound=FitSpec((Coordinate('Wcut',.17,1.5,2.0),Coordinate('RES-Mv',.084,prior_mean=.8,prior_sigma=.1))).bind()
    z=jnp.array([.1,.2]);p=bound.unpack(z)
    assert p.inelastic.common.wcut==pytest.approx(1.717)
    np.testing.assert_allclose(jax.grad(lambda x:bound.unpack(x).inelastic.common.wcut)(z),[.17,0])
    assert float(bound.prior_chi2(z))==pytest.approx(((.8568-.8)/.1)**2)
    assert not bound.valid(jnp.array([-3.,0.]))
    assert bind('RES-Mv').prior_chi2(jnp.zeros(1))==0
    with pytest.raises(ValueError,match='positive'):FitSpec((Coordinate('RES-Mv',0),)).bind()


def test_dependency_selection_and_fixed_input_cache_identity():
    points=np.array([[1.501,.615,np.cos(np.deg2rad(37.5))]])
    assert strategy(bind('KNO-Alpha-vp'),points)['strategy']=='exact_res_and_spline'
    for name in ('BY-A','NUCL-R0','MaxNWidthForN0Res'):
        report=strategy(bind(name),points)
        assert report['strategy']=='general_moving_boundary'
        assert 'nuclear_quadrature' not in report['cached']
    assert strategy(bind('Wcut'),points,'direct')['strategy']=='general_moving_boundary'
    assert strategy(bind('Wcut'),points)['strategy']=='gaussian_cut_measure'
    bound=bind('Wcut');key=cache_key(bound,(jnp.array([1.]),),points,(), 'scanner_cached')
    changed=FitSpec((Coordinate('Wcut'),)).bind(c12.replace(c12.Parameters(),'BY-A',.6))
    assert key!=cache_key(changed,(jnp.array([1.]),),points,(),'scanner_cached')
    free_change=FitSpec((Coordinate('Wcut'),)).bind(c12.replace(c12.Parameters(),'Wcut',1.8))
    assert key==cache_key(free_change,(jnp.array([1.]),),points,(),'scanner_cached')
    assert key!=cache_key(bound,(jnp.array([2.]),),points,(),'scanner_cached')


def test_live_multiplicity_derivatives_equal_explicit_spline_node_sum():
    p=c12.Parameters();xs=np.array([1.19,1.27,1.41,1.59]);weights=np.array([.7,.3,1.1,.2])
    point=dict(tensor=np.ones(2),res=np.ones(4),q2=.2,ceiling=1.68,species=[(xs,weights),(xs,weights*.8)])
    plan=prepared_c12.assemble([point],p)
    bound=bind('KNO-Alpha-vp','KNO-Beta-vn','DIS-HMultWgt-vp-EM-m2','Wcut')
    def fast(z):return prepared_c12._values_from_parameters(plan,bound.unpack(z))[0,3]
    def direct(z):
        pp=bound.unpack(z).inelastic
        return sum(jnp.sum(dis_join.evaluate(dis_join.build(pp.dis,pp.common,bool(n)),xs)*weights*(1 if n==0 else .8)) for n in (0,1))
    z=jnp.array([.01,.02,.01,.02])
    np.testing.assert_allclose(fast(z),direct(z),rtol=1e-11)
    gradient=jax.grad(fast)(z)
    np.testing.assert_allclose(gradient,jax.grad(direct)(z),rtol=2e-8,atol=1e-10)
    assert np.all(abs(np.asarray(gradient[:3]))>1e-5)
    fd=np.array([(direct(z+jnp.eye(4)[i]*1e-6)-direct(z-jnp.eye(4)[i]*1e-6))/2e-6 for i in range(4)])
    np.testing.assert_allclose(gradient,fd,rtol=2e-6,atol=1e-8)


def test_mec_coordinate_dependency_stays_live_and_qe_cancels():
    model=c12.Model(constant_model(),mec_c12.Model(synthetic_table(linear=True)),grid())
    p=c12.Parameters();point=(.56,.3,.8)
    bound=FitSpec((Coordinate('RFG-NucRemovalE@Pdg=1000060120',.002),)).bind()
    dummy=dict(tensor=np.ones(2),res=np.ones(4),q2=.2,ceiling=1.68,species=[(np.array([1.4]),np.ones(1))]*2)
    plan=prepared_c12.assemble([dummy],p)
    obj=PreparedFit(bound,model,jnp.array([point]),(),(plan,plan),None,
                    dict(strategy='exact_res_and_spline',live_tensor_coordinates=True),'scanner_cached')
    z=jnp.zeros(1)
    jac=jax.jacrev(lambda x:obj.components(x)[:,:2])(z)[0,:,0]
    expected=jax.jacrev(lambda x:c12._tensors(model,bound.unpack(x),*point)[0])(z)[:,0]
    np.testing.assert_allclose(jac,expected,rtol=1e-12)
    assert jac[0]==0 and jac[1]!=0


def test_general_by_and_width_limit_derivatives_reach_physics():
    model=c12.Model(constant_model(),mec_c12.Model(synthetic_table()),grid())
    bound=FitSpec((Coordinate('BY-A',.05),Coordinate('MaxNWidthForN0Res',.6))).bind()
    point=(.96,.52,.8);r=inelastic_c12.rules(2,4,2,64)
    obj=prepare(bound,model,[point],r,r,progress=None)
    assert obj.report['strategy']=='general_moving_boundary'
    fn=jax.jit(obj.components);z=jnp.array([.1,.1])
    expected=inelastic_c12.integral(model.pdf,bound.unpack(z).inelastic,*point,r,'scanner_cached')
    np.testing.assert_allclose(fn(z)[0,2:],expected,rtol=1e-12)
    jac=jax.jit(jax.jacrev(obj.components))(z)[0,2:,:]
    fd=np.stack([(np.asarray(fn(z+jnp.eye(2)[i]*1e-4)[0,2:])-np.asarray(fn(z-jnp.eye(2)[i]*1e-4)[0,2:]))/2e-4 for i in range(2)],axis=-1)
    np.testing.assert_allclose(jac,fd,rtol=3e-4,atol=1e-5)
    assert abs(jac[1,0])>1e-5 and abs(jac[0,1])>1e-5
    assert jac[0,0]==0 and jac[1,1]==0


def test_point_checkpoint_reuses_verified_work_and_rejects_corruption(tmp_path):
    path=tmp_path/'point.npz'
    value=dict(tensor=np.ones(2),res=np.ones(4),q2=.2,ceiling=1.68,
               species=[(np.array([1.4]),np.ones(1))]*2)
    _point_checkpoint(path,lambda:value)
    def must_not_run():raise AssertionError('Repeated completed work')
    loaded=_point_checkpoint(path,must_not_run)
    np.testing.assert_array_equal(loaded['res'],value['res'])
    with path.open('ab') as stream:stream.write(b'changed')
    with pytest.raises(ValueError,match='Corrupt'):_point_checkpoint(path,must_not_run)

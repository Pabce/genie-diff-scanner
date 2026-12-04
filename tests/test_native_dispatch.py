import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models.native_dispatch import norm_prediction,linear_prediction,linear_coefficients,linear_valid_process,HybridDispatch,hybrid_valid_process
from genie_diff_scanner.core import Target,Prediction,Status


def p(v,status=Status.OK,gradient=Status.OK):
    return Prediction(jnp.atleast_1d(v),jnp.asarray([status]),jnp.asarray([gradient]),jnp.asarray([0.]))


def test_norm_channel_and_scale_derivative():
    target=Target(1000060120,12,6)
    fn=lambda scale:norm_prediction({'NormScale':scale},target=target).values[0]
    assert fn(2.)==12*2.*1e-11
    assert jax.grad(fn)(2.)==12*1e-11
    assert norm_prediction({'NormScale':jnp.inf},target=target).value_status[0]==Status.INVALID_INPUT
    assert norm_prediction({'NormScale':2.},target=Target(11,0,0,'electron')).value_status[0]==Status.PHYSICAL_ZERO
    assert norm_prediction({'NormScale':2.},target=Target(2212,1,1,'nucleon')).values[0]==0
    assert norm_prediction({'NormScale':2.},target=Target(1000010010,1,1)).values[0]==2e-11
    with pytest.raises(ValueError):norm_prediction({'NormScale':[1.,2.]},target=target)


def test_normalized_live_coefficient_and_child_derivatives():
    def fn(v):return linear_prediction(v[:2],(p(v[2]),p(v[3])),normalise=True,integral=True).values[0]
    v=jnp.asarray([2.,3.,7.,11.]);np.testing.assert_allclose(fn(v),9.4)
    np.testing.assert_allclose(jax.grad(fn)(v),[-.48,.32,.4,.6],rtol=1e-14)
    np.testing.assert_allclose(jnp.vdot(jax.grad(fn)(v)[:2],v[:2]),0.,atol=1e-15)
    assert not bool(linear_coefficients([1.,-1.],normalise=True)[1])
    assert bool(linear_coefficients([1.,-2.],normalise=True)[1])


def test_validity_and_zero_weight_do_not_hide_required_child():
    bad=p(jnp.nan,Status.MISSING_ASSET)
    failed=linear_prediction([1.,0.],(p(2.),bad),normalise=False,integral=True)
    assert failed.value_status[0]>Status.PHYSICAL_ZERO and jnp.isnan(failed.total)
    skipped=linear_prediction([1.,5.],(p(2.),bad),normalise=False,kinematic_support=[[True],[False]])
    assert skipped.values[0]==2 and skipped.value_status[0]==Status.OK
    assert failed.value_status[0]==Status.MISSING_ASSET
    assert linear_prediction([1.,1.],(p(2.),p(0.,Status.PHYSICAL_ZERO)),normalise=False,integral=True).value_status[0]==Status.OK
    fn=lambda c:linear_prediction(c,(p(2.),bad),normalise=False,kinematic_support=[[True],[False]]).values[0]
    np.testing.assert_array_equal(jax.grad(fn)(jnp.asarray([1.,5.])),[2.,0.])
    overflow=linear_prediction([1e308],(p(2.),),normalise=False,integral=True)
    assert overflow.value_status[0]==Status.INVALID_INPUT and overflow.gradient_status[0]==Status.INVALID_INPUT
    assert not bool(linear_valid_process([True,False]))
    with pytest.raises(ValueError):linear_prediction([1.],(p(2.),),normalise=False)
    with pytest.raises(ValueError):linear_prediction([1.],(p(2.),),normalise=False,integral=True,kinematic_support=[[True]])


def test_hybrid_exact_key_and_pointer_identity_measure_rule():
    key='nu:14;tgt:1000000010;N:2112;proc:Weak[CC],QES;'
    default=('genie::SuSAv2QELPXSec','Default');other=('genie::LwlynSmithQELCCPXSec','Dipole')
    dispatch=HybridDispatch({'XSecAlg@Interaction='+key:other,'XSecAlg@Interaction=same':default},default)
    assert dispatch.select(key,'kPSTlctl').measure=='kPSQ2fE'
    assert dispatch.select('same','kPSTlctl').measure=='kPSTlctl'
    assert dispatch.select(key+' ','kPSTlctl').child_identity==default
    assert dispatch.select(key,'kPSTlctl',integral=True).measure=='total'
    assert HybridDispatch({}).select(key,'kPSQ2fE').native_missing_zero


def test_owned_same_id_clones_are_distinct_pointers():
    a=('genie::Model','Default','instanceA');b=('genie::Model','Default','instanceB')
    dispatch=HybridDispatch({'XSecAlg@Interaction=clone':b,'XSecAlg@Interaction=alias':a},a,ownership='owned')
    assert dispatch.select('clone','kPSTlctl').measure=='kPSQ2fE'
    assert dispatch.select('alias','kPSTlctl').measure=='kPSTlctl'
    with pytest.raises(ValueError):HybridDispatch({},a[:2],ownership='owned')


def test_native_empty_sum_and_hybrid_skip_process():
    result=linear_prediction([],(),normalise=False,integral=True,output_shape=(3,))
    np.testing.assert_array_equal(result.values,jnp.zeros(3))
    assert jnp.all(result.value_status==Status.PHYSICAL_ZERO)
    assert bool(linear_valid_process([]))
    assert jnp.all(linear_prediction([],(),normalise=True,integral=True).value_status==Status.INVALID_INPUT)
    route=HybridDispatch({}).select('missing','kPSQ2fE')
    assert not bool(hybrid_valid_process(route))
    assert bool(hybrid_valid_process(route,skip_process_check=True))
    chosen=HybridDispatch({},('genie::Model','Default')).select('x','kPSQ2fE')
    assert not bool(hybrid_valid_process(chosen,False))
    assert bool(hybrid_valid_process(chosen,False,skip_process_check=True))


def test_empty_component_axis_rejected_but_empty_points_allowed():
    for shape in [(0,),(0,3)]:
        with pytest.raises(ValueError):linear_prediction([],(),normalise=False,integral=True,output_shape=shape)
    assert linear_prediction([],(),normalise=False,integral=True,output_shape=(1,0)).values.shape==(1,0)
    scalar=Prediction(jnp.array(1.),jnp.array(0),jnp.array(0),jnp.array(0.))
    with pytest.raises(ValueError):linear_prediction([1.],(scalar,),normalise=False,integral=True)

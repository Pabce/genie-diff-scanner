"""Adapter contracts on a tiny explicit tensor; native science is replayed separately."""
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.assets.tensors import Tensor
from genie_diff_scanner.core.compiled import Numerics
from genie_diff_scanner.core.contracts import Current,Interaction,Target,Measure,Prediction,Status,complete_total
from genie_diff_scanner.core.susav2 import compile_susav2_qe,ASSET_HASHES,POINT_OBSERVABLE,BIN_OBSERVABLE
from genie_diff_scanner.models import qel_susav2_general as point,qel_susav2_integrals as bins


def declaration(target=1000060120,probe=11,hit=2212,shifter=False):
    ar=target==1000180400;em=probe==11
    interaction=Interaction(probe,Current.EM if em else Current.CC,Target(target,40 if ar else 12,18 if ar else 6),'QEL',hit)
    kind=('QE_EM_proton' if hit==2212 else 'QE_EM_neutron') if em else 'QE_Full'
    parameters={point.CARBON:.02,('EM-Q2-min' if em else 'CKM-Vud'):.02 if em else .97417,('QEL-EM-XSecScale' if em else 'QEL-CC-XSecScale'):1.}
    if ar:parameters.update({point.removal_key(40):.028,point.kf_key('SuSA',1000060120):.228,point.kf_key('SuSA',1000200400):.241})
    if shifter:parameters['QvalueShiftDefault']=.07
    spec=dict(schema_version=1,algorithm='genie::SuSAv2QELPXSec',configuration='SuSAv2',reference_profile='explicit test tensor; no native qualification',parameters=parameters,selectors={'Model-Config':1,'FermiMomentumTable':'SuSA'},assets=[dict(path='/explicit/tensor',sha256=ASSET_HASHES[kind],policy='strict',kind=kind)],constants=dict(incident_mass=.00051099895 if em else 0.,final_mass=.00051099895 if em else .1056583745,alpha=1/137.03599976,fermi_constant=1.16639e-5),profile=dict(target_pdg=target,probe_pdg=probe,hit_pdg=hit,kf_target_pdg=1000200400 if ar else 1000060120,kf_reference_pdg=1000060120,qvalue_shifter=shifter,reference_q_value=.016 if shifter else None))
    return spec,interaction


@pytest.fixture
def explicit_tensor(monkeypatch):
    q0=jnp.array([0.,.3,.6]);q3=jnp.array([0.,.5,1.]);values=jnp.ones((3,3,5))*.2
    tensor=Tensor(q0,q3,values)
    reads=[]
    def loader(path,profile,**kwargs):
        reads.append((path,profile,kwargs));return SimpleNamespace(tensor=tensor)
    monkeypatch.setattr(point,'load_tensor',loader)
    return tensor,reads


def compile_test(spec,interaction,observable=POINT_OBSERVABLE,**kwargs):
    return compile_susav2_qe(spec,interaction=interaction,observable=observable,measure=point.MEASURE if observable==POINT_OBSERVABLE else bins.MEASURE,**kwargs)


def test_point_selected_operators_and_shared_cancellation(explicit_tensor,monkeypatch):
    spec,interaction=declaration();model=compile_test(spec,interaction)
    x=jnp.array([[1.,.8,.85],[1.,.75,.82]])
    result=model.evaluate(spec['parameters'],x)
    assert np.all(result.value_status==Status.OK) and np.all(result.gradient_status==Status.OK)
    assert np.isnan(result.errors).all()
    assert np.all(model.raw_prediction(spec['parameters'],x).gradient_status==Status.UNQUALIFIED)
    jac=model.jacobian(spec['parameters'],x)
    np.testing.assert_array_equal(jac[:,model.free_parameters.index(point.CARBON)],0.)
    direction=jnp.linspace(-.03,.06,len(model.free_parameters));cotangent=jnp.array([.7,-.2])
    # These operators must use forward/reverse products, not a dense Jacobian.
    monkeypatch.setattr(jax,'jacfwd',lambda *a,**kw:(_ for _ in ()).throw(AssertionError('dense Jacobian called')))
    _,tangent=model.jvp(spec['parameters'],x,direction);_,adjoint=model.vjp(spec['parameters'],x,cotangent)
    np.testing.assert_allclose(tangent,jac@direction,rtol=1e-12,atol=1e-20)
    np.testing.assert_allclose(adjoint,jac.T@cotangent,rtol=1e-12,atol=1e-20)
    assert len(explicit_tensor[1])==1


@pytest.mark.parametrize('mutate,error',[
    (lambda s:s.update(configuration='Default'),NotImplementedError),
    (lambda s:s['selectors'].update({'Model-Config':2}),NotImplementedError),
    (lambda s:s.update(schema_version=2),ValueError),
    (lambda s:s['profile'].update(target_pdg=1000180400),ValueError),
    (lambda s:s['profile'].update(kf_target_pdg=1000180400),ValueError),
    (lambda s:s['parameters'].update({'inactive-kF':.2}),ValueError),
    (lambda s:s['assets'][0].update(kind='QE_EM_neutron'),ValueError),
    (lambda s:s['assets'][0].update(sha256='0'*64),ValueError),
    (lambda s:s['assets'][0].update(policy='pad_any_tail'),ValueError),
    (lambda s:s['constants'].update(incident_mass=0.),ValueError),
])
def test_reject_before_asset_read(explicit_tensor,mutate,error):
    spec,interaction=declaration();mutate(spec)
    with pytest.raises(error):compile_test(spec,interaction)
    assert not explicit_tensor[1]


def test_measure_interaction_selection_rejected(explicit_tensor):
    spec,interaction=declaration()
    with pytest.raises(ValueError):compile_susav2_qe(spec,interaction=interaction,observable=POINT_OBSERVABLE,measure=Measure(('Tl','costheta_l'),'nb/sr/GeV','per_nucleus'))
    with pytest.raises(ValueError):compile_test(spec,replace(interaction,current=Current.CC))
    with pytest.raises(ValueError):compile_test(spec,interaction,free_parameters=('QEL-EM-XSecScale','QEL-EM-XSecScale'))
    assert not explicit_tensor[1]


def test_exact_live_closure_and_selected_fit_subset(explicit_tensor):
    spec,interaction=declaration(1000180400,14,2112,True)
    model=compile_test(spec,interaction,free_parameters=('QEL-CC-XSecScale',))
    assert set(model.parameter_names)==set(spec['parameters']) and len(model.parameter_names)==7
    assert model.free_parameters==('QEL-CC-XSecScale',)
    p=dict(spec['parameters']);p.pop(point.CARBON)
    with pytest.raises(ValueError):model.evaluate(p,[[1.,.7,.85]])


def test_signed_invalid_zero_and_required_component(explicit_tensor):
    spec,interaction=declaration();model=compile_test(spec,interaction)
    p=dict(spec['parameters']);p['QEL-EM-XSecScale']=-1.
    negative=model.evaluate(p,[[1.,.8,.85]])
    assert negative.values.item()<0 and negative.value_status.item()==Status.OK
    zero=model.evaluate(spec['parameters'],[[1.,0.,.85]])
    invalid=model.evaluate(spec['parameters'],[[1.,.8,1.2]])
    assert zero.value_status.item()==Status.PHYSICAL_ZERO
    assert invalid.value_status.item()==Status.INVALID_INPUT and np.isnan(invalid.total).all()
    assert np.isnan(complete_total(jnp.concatenate((zero.values,invalid.values)),jnp.concatenate((zero.value_status,invalid.value_status)))).all()
    with pytest.raises(ValueError):model.jacobian(spec['parameters'],[[1.,.8,1.2]])


def test_bin_fails_closed_on_coarse_component_and_refinement(explicit_tensor):
    spec,interaction=declaration();model=compile_test(spec,interaction,BIN_OBSERVABLE,numerics=Numerics(order=2))
    def prediction(value,status):
        return lambda p,x:Prediction(jnp.full((1,len(x)),value),jnp.full((1,len(x)),status),jnp.full((1,len(x)),Status.UNQUALIFIED),jnp.full((1,len(x)),jnp.nan))
    x=[[1.,.1,.2,.4,.5]]
    failed=replace(model,prediction_kernel=prediction(1.,Status.OK),coarse_prediction_kernel=prediction(jnp.nan,Status.INVALID_INPUT))
    result=failed.evaluate(spec['parameters'],x)
    assert result.value_status.item()==Status.INVALID_INPUT and np.isnan(result.total).all()
    refined=replace(model,prediction_kernel=prediction(1.,Status.OK),coarse_prediction_kernel=prediction(.9,Status.OK))
    result=refined.evaluate(spec['parameters'],x)
    assert result.value_status.item()==Status.NONCONVERGED and np.isnan(result.total).all()
    with pytest.raises(ValueError):refined.jvp(spec['parameters'],x,[1.]*len(model.free_parameters))


def test_actual_asset_hash_failure(tmp_path):
    spec,interaction=declaration();bad=tmp_path/'bad.dat';bad.write_text('not a tensor')
    spec['assets'][0]['path']=str(bad)
    with pytest.raises(ValueError,match='hash mismatch'):compile_test(spec,interaction)

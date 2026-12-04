"""Compiled MEC structure/status contracts; saved native science is replayed separately."""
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
from genie_diff_scanner.core.mec import (compile_susav2_mec,EM_HASH,DIAGNOSTIC_WEAK_HASH,
    ORIGINAL_WEAK_HASH,WEAK_DIAGNOSTIC,POINT_OBSERVABLE,BIN_OBSERVABLE)
from genie_diff_scanner.models import mec_general as child


def declaration(target=1000060120,probe=11,shifter=None):
    ar=target==1000180400;em=probe==11
    interaction=Interaction(probe,Current.EM if em else Current.CC,Target(target,40 if ar else 12,18 if ar else 6),'MEC')
    parameters={child.CARBON_REMOVAL:.02,('EM-Q2-min' if em else 'CKM-Vud'):.02 if em else .97417,('MEC-EM-XSecScale' if em else 'MEC-CC-XSecScale'):1.}
    if ar:parameters.update({child.removal_key(40):.028,child.kf_key('SuSA',1000060120):.228,child.kf_key('SuSA',1000200400):.241})
    if shifter:parameters[shifter]=.07
    spec=dict(schema_version=1,algorithm='genie::SuSAv2MECPXSec',configuration='Default',reference_profile='explicit tiny test tensor; no native qualification',parameters=parameters,selectors={'FermiMomentumTable':'SuSA','MECScaleAlg':None,'QvalueShifterAlg':'genie::QvalueShifter/Default' if shifter else None,'weak_asset_profile':'not_applicable' if em else WEAK_DIAGNOSTIC},assets=[dict(path='/explicit/tensor',sha256=EM_HASH if em else DIAGNOSTIC_WEAK_HASH,policy='strict',kind='MEC_EM' if em else 'MEC_FullAll')],constants=dict(incident_mass=.0005109989461 if em else 0.,final_mass=.0005109989461 if em else child.LEPTON_MASSES[abs(probe)],alpha=1/137.03599976,fermi_constant=1.16639e-5),profile=dict(target_pdg=target,probe_pdg=probe,kf_target_pdg=1000200400 if ar else 1000060120,kf_reference_pdg=1000060120,reference_q_value=.016 if shifter else None))
    return spec,interaction


@pytest.fixture
def explicit_tensor(monkeypatch):
    q0=jnp.array([0.,.3,.6]);q3=jnp.array([0.,.5,1.])
    tensor=Tensor(q0,q3,jnp.ones((3,3,5))*(.2+.1*q0[:,None,None]))
    reads=[]
    def loader(path,profile,**kwargs):
        reads.append((path,profile,kwargs));return SimpleNamespace(tensor=tensor)
    monkeypatch.setattr(child,'load_tensor',loader)
    return tensor,reads


def compile_test(spec,interaction,observable=POINT_OBSERVABLE,**kwargs):
    return compile_susav2_mec(spec,interaction=interaction,observable=observable,measure=child.MEASURE if observable==POINT_OBSERVABLE else child.PROJECTION_MEASURE,**kwargs)


def test_live_point_operators_and_exact_child(explicit_tensor,monkeypatch):
    spec,interaction=declaration(1000180400);model=compile_test(spec,interaction)
    x=jnp.array([[1.,.8,.85],[1.,.75,.82]]);p=spec['parameters']
    result=model.evaluate(p,x);raw=model.raw_prediction(p,x)
    assert np.all(result.value_status==Status.OK) and np.all(result.gradient_status==Status.OK)
    assert np.isnan(result.errors).all() and np.isnan(raw.errors).all()
    np.testing.assert_array_equal(raw.values,result.values)
    direct=model.prediction_kernel.__wrapped__(p,x)
    np.testing.assert_allclose(direct.values,result.values,rtol=1e-12)
    jac=model.jacobian(p,x)
    assert set(model.parameter_names)==set(p) and len(model.parameter_names)==6
    # A/12*(kFtarget/kFC12)^2, with no extra species or solid-angle factor.
    for key,sign in ((child.kf_key('SuSA',1000200400),1),(child.kf_key('SuSA',1000060120),-1)):
        np.testing.assert_allclose(jac[:,model.free_parameters.index(key)],sign*2*np.asarray(result.total)/p[key],rtol=1e-12)
    assert np.any(jac[:,model.free_parameters.index(child.CARBON_REMOVAL)]!=0)
    direction=jnp.linspace(-.03,.06,len(p));cot=jnp.array([.7,-.2])
    monkeypatch.setattr(jax,'jacfwd',lambda *a,**kw:(_ for _ in ()).throw(AssertionError('dense Jacobian called')))
    _,tangent=model.jvp(p,x,direction);_,adjoint=model.vjp(p,x,cot)
    np.testing.assert_allclose(tangent,jac@direction,rtol=1e-12,atol=1e-20)
    np.testing.assert_allclose(adjoint,jac.T@cot,rtol=1e-12,atol=1e-20)
    assert len(explicit_tensor[1])==1


@pytest.mark.parametrize('mutate,error',[
    (lambda s:s.update(configuration='SuSAv2'),NotImplementedError),
    (lambda s:s.update(schema_version=True),ValueError),
    (lambda s:s['selectors'].update(MECScaleAlg='genie::MECScaleVsW/Default'),ValueError),
    (lambda s:s['selectors'].update(FermiMomentumTable='Default'),NotImplementedError),
    (lambda s:s['profile'].update(target_pdg=1000180400),ValueError),
    (lambda s:s['profile'].update(kf_target_pdg=1000180400),ValueError),
    (lambda s:s['parameters'].update({'MEC-NC-XSecScale':1.}),ValueError),
    (lambda s:s['parameters'].update({'MECScaleVsW-Default-Weight':1.}),ValueError),
    (lambda s:s['assets'][0].update(sha256=ORIGINAL_WEAK_HASH),ValueError),
    (lambda s:s['assets'][0].update(policy='g21_verified_zero_tail'),ValueError),
    (lambda s:s['assets'][0].update(kind='MEC_FullAll'),ValueError),
    (lambda s:s['constants'].update(incident_mass=0.),ValueError),
])
def test_reject_before_asset_read(explicit_tensor,mutate,error):
    spec,interaction=declaration();mutate(spec)
    with pytest.raises(error):compile_test(spec,interaction)
    assert not explicit_tensor[1]


def test_weak_requires_diagnostic_and_flavor_constants(explicit_tensor):
    spec,interaction=declaration(1000180400,14)
    wrong=deepcopy(spec);wrong['selectors']['weak_asset_profile']='nominal_G21'
    with pytest.raises(ValueError):compile_test(wrong,interaction)
    wrong=deepcopy(spec);wrong['constants']['final_mass']=0.
    with pytest.raises(ValueError):compile_test(wrong,interaction)
    assert not explicit_tensor[1]
    model=compile_test(spec,interaction)
    assert model.raw_prediction(spec['parameters'],[[1.,.6,.85]]).value_status.item()<=1


@pytest.mark.parametrize('key',['QvalueShiftDefault','QvalueShift@Pdg=1000180400'])
def test_optional_shifter_and_fit_selection_preserve_closure(explicit_tensor,key):
    spec,interaction=declaration(1000180400,11,key)
    model=compile_test(spec,interaction,free_parameters=(key,))
    assert model.free_parameters==(key,) and len(model.parameter_names)==7
    assert model.jacobian(spec['parameters'],[[1.,.8,.85]]).item()!=0
    p=dict(spec['parameters']);p.pop(child.CARBON_REMOVAL)
    with pytest.raises(ValueError):model.evaluate(p,[[1.,.8,.85]])


def test_measure_interaction_and_selection(explicit_tensor):
    spec,interaction=declaration()
    with pytest.raises(ValueError):compile_susav2_mec(spec,interaction=interaction,observable=POINT_OBSERVABLE,measure=Measure(('Tl','costheta_l'),'nb/sr/GeV','per_nucleus'))
    for altered in (replace(interaction,current=Current.CC),replace(interaction,hit_pdg=2212),replace(interaction,process='QEL')):
        with pytest.raises(ValueError):compile_test(spec,altered)
    with pytest.raises(ValueError):compile_test(spec,interaction,free_parameters=('MEC-EM-XSecScale',)*2)
    assert not explicit_tensor[1]


def test_invalid_zero_undefined_and_component_gate(explicit_tensor):
    spec,interaction=declaration();model=compile_test(spec,interaction);p=spec['parameters']
    invalid=model.evaluate(p,[[1.,.8,1.2]])
    assert invalid.value_status.item()==Status.INVALID_INPUT and np.isnan(invalid.total).all()
    p0=dict(p);p0['MEC-EM-XSecScale']=0.
    zero=model.evaluate(p0,[[1.,.8,.85]])
    assert zero.value_status.item()==Status.PHYSICAL_ZERO
    assert np.isnan(complete_total(jnp.concatenate((zero.values,invalid.values)),jnp.concatenate((zero.value_status,invalid.value_status)))).all()
    # q0-shift=.3 is a live tensor knot, so an ordinary derivative is unavailable.
    boundary=[[1.,1.-.26-spec['constants']['final_mass'],.85]]
    assert model.raw_prediction(p,boundary).gradient_status.item()==Status.UNDEFINED_DERIVATIVE
    for x in ([[1.,.8,1.2]],boundary):
        with pytest.raises(ValueError):model.jvp(p,x,[1.]*len(p))


def test_coarse_failure_unqualified_and_refinement_are_distinct(explicit_tensor):
    spec,interaction=declaration();model=compile_test(spec,interaction,BIN_OBSERVABLE,numerics=Numerics(order=2))
    def prediction(value,status,gradient):
        return lambda p,x:Prediction(jnp.full((1,len(x)),value),jnp.full((1,len(x)),status),jnp.full((1,len(x)),gradient),jnp.full((1,len(x)),jnp.nan))
    x=[[1.,.1,.2,.4,.5]];p=spec['parameters']
    fine=prediction(1.,Status.OK,Status.UNQUALIFIED)
    failed=replace(model,prediction_kernel=fine,coarse_prediction_kernel=prediction(jnp.nan,Status.MISSING_ASSET,Status.MISSING_ASSET))
    assert failed.raw_prediction(p,x).gradient_status.item()==Status.UNQUALIFIED
    result=failed.evaluate(p,x)
    assert result.value_status.item()==Status.MISSING_ASSET and np.isnan(result.total).all()
    refined=replace(model,prediction_kernel=fine,coarse_prediction_kernel=prediction(.9,Status.OK,Status.OK))
    assert refined.evaluate(p,x).value_status.item()==Status.NONCONVERGED
    with pytest.raises(ValueError):refined.jacobian(p,x)
    undefined=replace(model,prediction_kernel=fine,coarse_prediction_kernel=prediction(1.,Status.OK,Status.UNDEFINED_DERIVATIVE))
    assert undefined.evaluate(p,x).gradient_status.item()==Status.UNDEFINED_DERIVATIVE
    with pytest.raises(ValueError):undefined.vjp(p,x,[1.])


def test_actual_asset_hash_failure(tmp_path):
    spec,interaction=declaration();bad=tmp_path/'bad.dat';bad.write_text('not a tensor')
    spec['assets'][0]['path']=str(bad)
    with pytest.raises(ValueError,match='hash mismatch'):compile_test(spec,interaction)

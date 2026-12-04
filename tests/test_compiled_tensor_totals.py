"""Total-adapter structure, required-child failures and shared-coordinate checks."""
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
from genie_diff_scanner.core.contracts import Current,Interaction,Target,Measure,Prediction,Status
from genie_diff_scanner.core import tensor_totals as adapter

COMMON={'EM-Q2-min':.02,'FermiMomentumTable::SuSA::p@Pdg=1000060120':.228,
        'FermiMomentumTable::SuSA::p@Pdg=1000200400':.241,'NSV-Q3Max':2.,
        'RFG-NucRemovalE@Pdg=1000060120':.02,'RFG-NucRemovalE@Pdg=1000180400':.028}


def declaration(role):
    qe=role!='mec_inclusive';hit=2212 if role=='qe_proton' else 2112 if qe else None
    interaction=Interaction(11,Current.EM,Target(1000180400,40,18),'QEL' if qe else 'MEC',hit)
    kind='QE_EM_proton' if hit==2212 else 'QE_EM_neutron' if qe else 'MEC_EM'
    spec=dict(schema_version=1,algorithm='genie::SuSAv2QELPXSec' if qe else 'genie::SuSAv2MECPXSec',configuration='SuSAv2' if qe else 'Default',reference_profile='Analytic contract test; no qualification',parameters=COMMON|{('QEL-EM-XSecScale' if qe else 'MEC-EM-XSecScale'):1.},selectors={'Model-Config':1,'FermiMomentumTable':'SuSA'} if qe else {'FermiMomentumTable':'SuSA','MECScaleAlg':None,'QvalueShifterAlg':None,'weak_asset_profile':'not_applicable'},assets=[dict(path='/explicit/tensor',kind=kind,sha256=adapter.ASSET_HASHES[kind] if qe else adapter.EM_HASH,policy='g21_verified_zero_tail' if qe else 'strict')],constants=dict(incident_mass=.0005109989461,final_mass=.0005109989461,alpha=1/137.03599976,fermi_constant=1.16639e-5),profile=dict(target_pdg=1000180400,probe_pdg=11,kf_target_pdg=1000200400,kf_reference_pdg=1000060120,reference_q_value=None))
    if qe:spec['constants'].update(hit_mass=.938272081 if hit==2212 else .939565413,recoil_mass=.938272081 if hit==2212 else .939565413);spec['profile'].update(hit_pdg=hit,qvalue_shifter=False)
    return spec,interaction


def compile_role(role,**kwargs):
    spec,interaction=declaration(role);qe=role!='mec_inclusive'
    return (adapter.compile_susav2_qe_total if qe else adapter.compile_susav2_mec_total)(spec,interaction=interaction,measure=(adapter.qe_total if qe else adapter.mec_total).MEASURE,**kwargs),spec


@pytest.fixture
def analytic_children(monkeypatch):
    reads=[];controls={'value_status':{},'gradient_status':{},'refinement':0.}
    tensor=Tensor(jnp.array([0.,.4]),jnp.array([0.,1.]),jnp.ones((2,2,5)))
    def load(*args,**kwargs):reads.append((args,kwargs));return SimpleNamespace(tensor=tensor)
    monkeypatch.setattr(adapter.qe_point,'load_tensor',load);monkeypatch.setattr(adapter.mec_point,'load_tensor',load)
    def integral(tensor,profile,p,energy,rule,**constants):
        role='mec_inclusive' if isinstance(profile,adapter.mec_point.Profile) else 'qe_proton' if profile.hit==2212 else 'qe_neutron'
        coefficient={'qe_proton':9.,'qe_neutron':11.,'mec_inclusive':40/12}[role]
        scale=p['MEC-EM-XSecScale' if role=='mec_inclusive' else 'QEL-EM-XSecScale']
        value=coefficient*energy*(scale+p['EM-Q2-min']+p['NSV-Q3Max'])+controls['refinement']/len(rule[0])
        value+=controls.get('gradient_refinement',0.)*(p['NSV-Q3Max']-2.)/len(rule[0])
        return Prediction(jnp.asarray([value]),jnp.asarray([controls['value_status'].get(role,Status.OK)]),jnp.asarray([controls['gradient_status'].get(role,Status.UNQUALIFIED)]),jnp.asarray([jnp.nan]))
    monkeypatch.setattr(adapter.qe_total,'integral',integral);monkeypatch.setattr(adapter.mec_total,'integral',integral)
    return reads,controls


def test_live_total_closure_status_and_fit_selection(analytic_children):
    model,spec=compile_role('qe_proton',free_parameters=('NSV-Q3Max',))
    p=spec['parameters'];rows=[[1.],[1.2]]
    assert len(model.parameter_names)==7 and model.free_parameters==('NSV-Q3Max',)
    raw=model.raw_prediction(p,rows);public=model.evaluate(p,rows)
    np.testing.assert_array_equal(raw.gradient_status,Status.UNQUALIFIED)
    np.testing.assert_array_equal(public.gradient_status,Status.OK)
    np.testing.assert_allclose(model.jacobian(p,rows),[[9.],[10.8]])
    assert np.isnan(raw.errors).all() and np.all(public.errors==0)
    assert len(analytic_children[0])==1
    with pytest.raises(ValueError):model.evaluate({k:v for k,v in p.items() if k!='NSV-Q3Max'},rows)


@pytest.mark.parametrize('role',adapter.REQUIRED_COMPONENTS)
@pytest.mark.parametrize('change', ['extra_parameter','missing_NSV','wrong_asset','wrong_units','wrong_record','optional_shifter','wrong_configuration','wrong_species'])
def test_reject_wrong_contract_before_asset(analytic_children,role,change):
    spec,interaction=declaration(role);qe=role!='mec_inclusive';measure=(adapter.qe_total if qe else adapter.mec_total).MEASURE
    if change=='extra_parameter':spec['parameters']['imaginary-control']=1.
    elif change=='missing_NSV':del spec['parameters']['NSV-Q3Max']
    elif change=='wrong_asset':spec['assets'][0]['sha256']='0'*64
    elif change=='wrong_units':measure=Measure((),'nb','per_nucleus',kind='integral')
    elif change=='wrong_record':spec['profile']['kf_target_pdg']=1000180400
    elif change=='optional_shifter':
        if qe:spec['profile']['qvalue_shifter']=True
        else:spec['selectors']['QvalueShifterAlg']='genie::QvalueShifter/Default'
    elif change=='wrong_configuration':spec['configuration']='Default' if qe else 'other'
    else:interaction=replace(interaction,hit_pdg=None if qe else 2212)
    with pytest.raises((ValueError,NotImplementedError)):
        (adapter.compile_susav2_qe_total if qe else adapter.compile_susav2_mec_total)(spec,interaction=interaction,measure=measure)
    assert not analytic_children[0]


def subset():
    pairs={name:compile_role(name) for name in adapter.REQUIRED_COMPONENTS}
    model=adapter.compile_qe_mec_subset({k:v[0] for k,v in pairs.items()})
    p=adapter.bind_subset_parameters(model,{k:v[1]['parameters'] for k,v in pairs.items()})
    return model,p,pairs


def test_three_rows_once_shared_union_and_matrix_free_products(analytic_children,monkeypatch):
    model,p,_=subset();rows=[[1.],[1.2]]
    result=model.evaluate(p,rows)
    np.testing.assert_allclose(result.values[:,0],np.asarray([9.,11.,40/12])*3.02)
    assert result.values.shape==(3,2) and len(model.parameter_names)==8
    assert model.measure==adapter.SUBSET_MEASURE
    jac=model.jacobian(p,rows);identity=adapter.consumer_identity('NSV-Q3Max')
    np.testing.assert_allclose(jac[:,model.free_parameters.index(identity)],np.asarray([1.,1.2])*(9+11+40/12))
    direction=jnp.linspace(-.03,.07,len(p));cot=jnp.asarray([.7,-.2])
    monkeypatch.setattr(jax,'jacfwd',lambda *a,**kw:(_ for _ in ()).throw(AssertionError('Dense Jacobian on product path')))
    monkeypatch.setattr(jax,'jacrev',lambda *a,**kw:(_ for _ in ()).throw(AssertionError('Dense Jacobian on product path')))
    _,tangent=model.jvp(p,rows,direction);_,adjoint=model.vjp(p,rows,cot)
    np.testing.assert_allclose(tangent,jac@direction,rtol=1e-12)
    np.testing.assert_allclose(adjoint,jac.T@cot,rtol=1e-12,atol=1e-14)


@pytest.mark.parametrize('status',[Status.INVALID_INPUT,Status.MISSING_ASSET,Status.NONCONVERGED])
@pytest.mark.parametrize('role',adapter.REQUIRED_COMPONENTS)
def test_each_required_value_failure_blocks_sum(analytic_children,status,role):
    analytic_children[1]['value_status'][role]=status
    analytic_children[1]['gradient_status'][role]=status
    model,p,_=subset();prediction=model.evaluate(p,[[1.]])
    assert prediction.value_status[adapter.REQUIRED_COMPONENTS.index(role),0]==status and np.isnan(prediction.total).all()
    with pytest.raises(ValueError):model.jacobian(p,[[1.]])


def test_genuine_gradient_failure_and_refinement_not_hidden(analytic_children):
    analytic_children[1]['gradient_status']['qe_neutron']=Status.UNDEFINED_DERIVATIVE
    model,p,_=subset();prediction=model.evaluate(p,[[1.]])
    assert np.isfinite(prediction.total).all() and prediction.gradient_status[1,0]==Status.UNDEFINED_DERIVATIVE
    with pytest.raises(ValueError):model.jvp(p,[[1.]],jnp.ones(8))
    analytic_children[1]['refinement']=1.
    other,spec=compile_role('mec_inclusive');assert other.evaluate(spec['parameters'],[[1.]]).value_status.item()==Status.NONCONVERGED
    with pytest.raises(ValueError):other.vjp(spec['parameters'],[[1.]],jnp.ones(1))


@pytest.mark.parametrize('mode',('jacobian','jvp','vjp'))
def test_derivative_refinement_can_fail_when_values_converge(analytic_children,mode):
    analytic_children[1]['gradient_refinement']=1.
    model,spec=compile_role('mec_inclusive');p=spec['parameters'];rows=[[1.]]
    assert model.evaluate(p,rows).value_status.item()==Status.OK
    args=() if mode=='jacobian' else (jnp.ones(7),) if mode=='jvp' else (jnp.ones(1),)
    with pytest.raises(ValueError,match='Derivative quadrature refinement'):
        getattr(model,mode)(p,rows,*args)


def test_missing_asset_never_becomes_a_valid_zero(analytic_children,monkeypatch):
    def missing(*_a,**_kw):raise FileNotFoundError('Explicit declared tensor is missing')
    monkeypatch.setattr(adapter.mec_point,'load_tensor',missing)
    with pytest.raises(FileNotFoundError):compile_role('mec_inclusive')


def test_inactive_row_keeps_its_conditional_branch_skipped(analytic_children,monkeypatch):
    visited=[]
    def conditional(tensor,profile,p,energy,rule,**constants):
        def active(_):
            jax.debug.callback(lambda e:visited.append(float(e)),energy)
            return energy
        value=jax.lax.cond(energy>.2,active,lambda _:jnp.asarray(0.),None)
        status=jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK)
        return Prediction(jnp.asarray([value]),jnp.asarray([status]),jnp.asarray([Status.UNQUALIFIED]),jnp.asarray([jnp.nan]))
    monkeypatch.setattr(adapter.mec_total,'integral',conditional)
    model,spec=compile_role('mec_inclusive')
    result=model.raw_prediction(spec['parameters'],[[.1],[1.]])
    jax.block_until_ready(result);jax.effects_barrier()
    np.testing.assert_array_equal(result.values,[[0.,1.]])
    assert visited==[1.], 'An inactive row evaluated the active branch'


def test_missing_duplicate_roles_shared_conflicts_and_policies(analytic_children):
    model,p,pairs=subset();components={k:v[0] for k,v in pairs.items()}
    with pytest.raises(ValueError):adapter.compile_qe_mec_subset({k:v for k,v in components.items() if k!='mec_inclusive'})
    wrong=dict(components);wrong['qe_neutron']=wrong['qe_proton']
    with pytest.raises(ValueError):adapter.compile_qe_mec_subset(wrong)
    values={k:deepcopy(v[1]['parameters']) for k,v in pairs.items()};values['mec_inclusive']['NSV-Q3Max']=2.1
    with pytest.raises(ValueError):adapter.bind_subset_parameters(model,values)
    wrong=dict(components);wrong['mec_inclusive']=replace(wrong['mec_inclusive'],numerics=Numerics(order=3))
    with pytest.raises(ValueError):adapter.compile_qe_mec_subset(wrong)

"""Checked general NewQEL manifest, native held-state bridge and operators."""
from copy import deepcopy
from pathlib import Path
import json
import hashlib

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
import pytest

from genie_diff_scanner.core.compiled import compile_model, Numerics
from genie_diff_scanner.core.contracts import Current, Interaction, Target, Status
from genie_diff_scanner.core.nuclear_qel import OBSERVABLE

ROOT = Path(__file__).resolve().parents[1]
SPEC = json.loads((ROOT/'config/new-qel-nuclear.json').read_text())
CHANNEL = Interaction(14,Current.CC,Target(1000060120,12,6),'QEL',2112)


def compile(spec=None, **options):
    return compile_model(SPEC if spec is None else spec,interaction=CHANNEL,
        observable=OBSERVABLE,asset_root=ROOT,**options)


def test_positive_components_are_explicit_and_preserve_combined_domain():
    fixture=ROOT/'audit/heading-closure-6-7-8-2026-11-15/heading06-general-nuclear/general-adapter-snapshots/v36/manifest.json'
    spec=json.loads(fixture.read_text())
    coordinate='nuclear::c3@LowA=8;HighA=16'
    combined=compile(spec,free_parameters=(coordinate,))
    invalid_for_components=dict(spec['parameters'],**{coordinate:-1e-8})
    # This is still a valid combined source law, with no numerical trace needed.
    combined._validate(invalid_for_components,[[.8]])
    spec['selectors']['effective_quadrature']='positive_components'
    component_model=compile(spec,free_parameters=(coordinate,))
    component_model._validate(spec['parameters'],[[.8]])
    with pytest.raises(NotImplementedError,match='positive nonempty'):
        component_model.evaluate(invalid_for_components,[[.8]])
    wrong_source=deepcopy(SPEC)
    wrong_source['selectors']['effective_quadrature']='positive_components'
    with pytest.raises(ValueError,match='EffectiveSF integral model'):
        compile(wrong_source)


@pytest.mark.parametrize('configuration,owner,coordinate', [
    ('RunningMA', 'MArunAxialFormFactorModel', 'QEL-E0'),
    ('ZExp', 'ZExpAxialFormFactorModel', 'QEL-Z_A1'),
])
def test_named_axial_provider_routes_into_lab_transfer(configuration, owner, coordinate):
    spec = deepcopy(SPEC)
    spec['configuration'] = configuration
    spec['selectors'].update(
        angular_quadrature='lab_transfer',
        FormFactorsAlg=f'genie::LwlynSmithFFCC/{configuration}',
        AxialFormFactorModel=f'genie::{owner}/Default',
    )
    spec['fine_rule']['angular'] = 128
    if configuration == 'RunningMA':
        spec['parameters']['axial::QEL-E0'] = .334
    else:
        del spec['parameters']['axial::QEL-Ma']
        spec['selectors'].update(AxialKmax=4, AxialQ4limit=True)
        baseline = {'QEL-T0': -.28, 'QEL-Tcut': .1764, 'QEL-Z_A1': 2.30,
                    'QEL-Z_A2': -.6, 'QEL-Z_A3': -3.8, 'QEL-Z_A4': 2.30}
        spec['parameters'].update({f'axial::{key}': value for key, value in baseline.items()})
    key = f'axial::{coordinate}'
    model = compile(spec, free_parameters=(key,))
    identity = next(field for field in model.parameter_registry if field.key == key)
    assert identity.consumer == f'genie::{owner}/Default'
    assert identity.source_read == coordinate
    assert identity.activity == 'active'


def held_fixture():
    rows = [json.loads(line) for line in (ROOT/'audit/full-port-execution-2026-10-31/nuclear-qel-angles/integrals-qualified-v2/baseline-1e-10.jsonl').read_text().splitlines()]
    row = next(r for r in rows[1:] if r['probe']==14 and r['binding_mode']=='UseNuclearModel' and r['a']==12)
    spec = deepcopy(SPEC)
    spec['selectors']['average_over_nucleons'] = False
    spec['coarse_rule']['angular'] = 48
    spec['fine_rule']['angular'] = 96
    spec['held_state'] = {key:row[source] for key,source in (
        ('momentum','momentum'),('removal','removal_input'),('nucleus_mass','nucleus_mass'),
        ('remnant_mass','remnant_mass'),('isobar_mass','isobar_mass'),('kf_initial','kf_initial'),
        ('kf_final','kf_final'),('pauli_kf','pauli_kf'))}
    return spec,row


def test_held_state_retains_native_value_and_selected_operator_identities():
    spec,row = held_fixture()
    keys = ('axial::QEL-Ma','QEL-CC-XSecScale')
    model = compile(spec,free_parameters=keys)
    points = [[row['energy']]]
    result = model.evaluate(spec['parameters'],points)
    assert result.value_status[0,0] == Status.OK
    np.testing.assert_allclose(result.total,row['value'],rtol=3e-5)
    assert result.gradient_status[0,0] == Status.UNQUALIFIED
    columns = model.jacobian(spec['parameters'],points)
    for step in (1e-4,3e-5):
        a,b = dict(spec['parameters']),dict(spec['parameters'])
        a[keys[0]] += step;b[keys[0]] -= step
        fd = (model.evaluate(a,points).total-model.evaluate(b,points).total)/(2*step)
        np.testing.assert_allclose(columns[:,0],fd,rtol=2e-7)
    np.testing.assert_allclose(model.jvp(spec['parameters'],points,[.3,.4])[1],columns@np.array([.3,.4]),rtol=2e-13)
    np.testing.assert_allclose(model.vjp(spec['parameters'],points,[.7])[1],np.array([.7])@columns,rtol=2e-13)
    assert 'NUCL-R0' in model.inactive_parameters
    assert 'nuclear::MomentumMax' in model.inactive_parameters


def test_nuclear_topology_and_inactive_derivatives_fail_before_tracing():
    spec = deepcopy(SPEC)
    spec['parameters']['nuclear::MomentumMax'] = 4.
    spec['nuclear_input']['integral']['registry']['MomentumMax'] = 4.
    model = compile(spec,free_parameters=('nuclear::MomentumMax',))
    with pytest.raises(ValueError,match='topology'):
        model.jacobian(spec['parameters'],[[.8]])
    held,_ = held_fixture()
    with pytest.raises(ValueError,match='active'):
        compile(held,free_parameters=('NUCL-R0',))


def test_empty_selection_and_failed_refinement_remain_checked():
    spec,row = held_fixture()
    empty = compile(spec,free_parameters=())
    assert empty.jacobian(spec['parameters'],[[row['energy']]]).shape == (1,0)
    assert empty.evaluate(spec['parameters'],[[row['energy']]]).gradient_status[0,0] == Status.OK
    spec['coarse_rule']['angular'] = 2
    spec['fine_rule']['angular'] = 3
    model = compile(spec,free_parameters=('QEL-CC-XSecScale',),numerics=Numerics(2,1e-12,1e-40))
    result = model.evaluate(spec['parameters'],[[row['energy']]])
    assert result.value_status[0,0] == Status.NONCONVERGED and np.isnan(result.total[0])
    with pytest.raises(ValueError,match='nonconverged'):
        model.jacobian(spec['parameters'],[[row['energy']]])


@pytest.mark.parametrize('change',[{'do_pauli':False},{'binding_mode':'OnShell'}])
def test_radius_independent_integrand_marks_vertex_radius_inactive(change):
    spec=deepcopy(SPEC)
    spec['selectors'].update(change)
    with pytest.raises(ValueError,match='active quadrature'):
        compile(spec,free_parameters=())
    spec['fine_rule']['angular'] += 16
    model=compile(spec,free_parameters=())
    assert 'NUCL-R0' in model.inactive_parameters
    with pytest.raises(ValueError,match='active'):
        compile(spec,free_parameters=('NUCL-R0',))


def test_analytic_mho_cdf_cannot_qualify_with_only_inactive_radial_refinement():
    spec=deepcopy(SPEC)
    spec['selectors']['vertex_quadrature']='pauli_cdf'
    with pytest.raises(ValueError,match='active quadrature'):
        compile(spec,free_parameters=())


def history_fixture():
    spec=deepcopy(SPEC)
    spec['selectors'].update(sampling_policy='finite_native_estimator',
        num_nucleon_throws=4,do_pauli=False)
    spec['prior_nuclear_state']={'momentum':[.04,0.,.1],'removal':.025}
    spec['coarse_rule']['angular']=64
    spec['fine_rule']['angular']=96
    spec['parameters']={k:v for k,v in spec['parameters'].items()
        if not k.startswith(('nuclear::','fermi::'))}
    spec['parameters']['sf.cutoff']=.005
    spec['nuclear_input']['integral']={
        'algorithm':{'name':'genie::SpectralFunc1d','config':'Default'},
        'registry':{'RFG-MomentumCutOff':.005,'UseRFGMomentumCutoff':True,
                    'UseRFGRemovalE':False},'children':[],
        'bindings':{'RFG-MomentumCutOff':'sf.cutoff'}}
    spec['nuclear_input']['table_bindings']=[]
    folder=ROOT/'audit/heading-closure-6-7-8-2026-11-15/heading06-general-nuclear/general-spectral-snapshots/v2'
    def asset(name):
        path=folder/name
        return {'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    spec['nuclear_input']['spectral_assets']={'SpectralFunc1d:Z=6':{
        'momentum':asset('benhar-sf1dk-12c.data'),'removal':asset('benhar-sf1dw-12c.data')}}
    return spec


def spectral2d_fixture():
    spec=deepcopy(SPEC)
    spec['selectors'].update(vertex_quadrature='legendre',momentum_partition='global')
    spec['parameters']={k:v for k,v in spec['parameters'].items()
        if not k.startswith(('nuclear::','fermi::'))}
    spec['nuclear_input']['integral']={
        'algorithm':{'name':'genie::SpectralFunc','config':'Default'},
        'registry':{'FermiMomentumTable':'Default'},'children':[],'bindings':{}}
    spec['nuclear_input']['table_bindings']=[]
    folder=ROOT/'audit/heading-closure-6-7-8-2026-11-15/heading06-general-nuclear/general-spectral2d-snapshots/v4'
    def asset(name):
        path=folder/name
        return {'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    spec['nuclear_input']['spectral_assets']={'SpectralFunc:A=12;Z=6':{
        'density':asset('benhar-sf-12c.data'),'topology':asset('topology-12.json')}}
    for axis,order in [('coarse',64),('fine',128)]:
        spec[axis+'_rule'].update(radius=2,momentum=48,orientation=2,angular=order)
    return spec


def test_spectral2d_invalid_ordinary_support_does_not_trace_unused_joint_rule(monkeypatch):
    from genie_diff_scanner.models import nuclear_spectral
    spec=spectral2d_fixture()
    model=compile(spec,free_parameters=('QEL-CC-XSecScale',))
    def forbidden(*args,**kwargs):
        raise AssertionError('Proven-invalid ordinary SF2D support must not build a joint rule')
    monkeypatch.setattr(nuclear_spectral,'joint_rule',forbidden)
    prediction=model.evaluate(spec['parameters'],[[.8],[12.]])
    assert prediction.value_status[0,0]==Status.INVALID_INPUT
    assert prediction.value_status[0,1]==Status.OK
    fixture=ROOT/'audit/heading-closure-6-7-8-2026-11-15/heading06-general-nuclear/general-spectral2d-v3/sf2d-c12-cutoff-q64.jsonl'
    native=json.loads(fixture.read_text().splitlines()[-1])['value']
    np.testing.assert_allclose(prediction.total[1],native,rtol=3e-13,atol=0.)


def test_finite_history_compiled_zero_acceptance_keeps_prior_response():
    from genie_diff_scanner.models import nuclear_qel_invariants as angular
    from genie_diff_scanner.models import nuclear_qel_com as com,nuclear_general as nuclear
    spec=history_fixture();model=compile(spec,free_parameters=('QEL-CC-XSecScale',))
    parameters=spec['parameters'];points=[[.8]]
    actual=model.evaluate(parameters,points)
    prior=spec['prior_nuclear_state'];medium=spec['medium']
    state=com.State(jnp.array(prior['momentum']),prior['removal'],
        medium['nucleus_mass'],medium['remnant_mass'],medium['isobar_mass'],0.,0.,0.)
    profile=com.Spec(nuclear.Target(12,6,True),14,'UseNuclearModel',False)
    ff={k.split('::')[-1]:v for k,v in parameters.items() if k.startswith(('elastic::','axial::'))
        or k in ('CabibboAngle','QEL-CC-XSecScale')}
    expected=angular.integral(ff,state,profile,.8,order=96)
    assert actual.value_status[0,0]==Status.OK
    np.testing.assert_allclose(actual.total,expected.total,rtol=2e-13)
    np.testing.assert_allclose(model.jacobian(parameters,points)[:,0],actual.total,rtol=2e-13)
    assert actual.gradient_status[0,0]==Status.UNQUALIFIED
    conditional=deepcopy(spec)
    conditional['selectors'].pop('sampling_policy');conditional['selectors'].pop('num_nucleon_throws')
    conditional.pop('prior_nuclear_state')
    failed=compile(conditional,free_parameters=()).evaluate(parameters,points)
    assert failed.value_status[0,0]==Status.INVALID_INPUT


@pytest.mark.parametrize('mutation',[
    lambda s:s.pop('prior_nuclear_state'),
    lambda s:s['selectors'].update(num_nucleon_throws=0),
    lambda s:s['prior_nuclear_state'].update(momentum=[0.,0.]),
    lambda s:s['prior_nuclear_state'].update(removal=float('nan')),
    lambda s:s['selectors'].update(sampling_policy='accepted_conditional_success'),
    lambda s:s['selectors'].update(average_over_nucleons=False),
])
def test_finite_history_requires_explicit_valid_state_and_ownership(mutation):
    spec=history_fixture();mutation(spec)
    with pytest.raises(ValueError):
        compile(spec,free_parameters=())


def test_compiled_off_asset_reset_preserves_finite_owner_and_checked_scale():
    spec=deepcopy(SPEC)
    spec['parameters']={key:value for key,value in spec['parameters'].items()
        if not key.startswith(('nuclear::','fermi::'))}
    spec['nuclear_input']['integral']={'algorithm':{'name':'genie::SpectralFunc','config':'Default'},
        'registry':{'FermiMomentumTable':'Default'},'children':[],'bindings':{}}
    spec['nuclear_input']['spectral_assets']={}
    spec['nuclear_input']['table_bindings']=[]
    spec['selectors'].update(binding_mode='OnShell',do_pauli=False,vertex_quadrature='legendre',
        momentum_partition='global',sampling_policy='finite_native_estimator',num_nucleon_throws=8)
    spec['prior_nuclear_state']={'momentum':[.2,.3,.4],'removal':.1}
    spec['coarse_rule']['angular']=32;spec['fine_rule']['angular']=64
    interaction=Interaction(14,Current.CC,Target(1000060130,13,6),'QEL',2112)
    model=compile_model(spec,interaction=interaction,observable=OBSERVABLE,asset_root=ROOT,
        free_parameters=('QEL-CC-XSecScale',))
    p=spec['parameters'];points=[[.8]]
    result=model.evaluate(p,points);jacobian=model.jacobian(p,points)
    assert result.value_status[0,0]==Status.OK and result.total[0]>0.
    np.testing.assert_allclose(jacobian[:,0],result.total/p['QEL-CC-XSecScale'],rtol=2e-13)
    _,jvp=model.jvp(p,points,[.4]);_,vjp=model.vjp(p,points,[.6])
    np.testing.assert_allclose(jvp,jacobian[:,0]*.4,rtol=2e-13)
    np.testing.assert_allclose(vjp,jacobian[0]*.6,rtol=2e-13)
    # Deterministic off-target failure always resets, so both the supplied
    # previous state and repetition count are irrelevant to this source path.
    other=deepcopy(spec);other['prior_nuclear_state']={'momentum':[0.,0.,0.],'removal':0.}
    other['selectors']['num_nucleon_throws']=1
    replay=compile_model(other,interaction=interaction,observable=OBSERVABLE,asset_root=ROOT,free_parameters=())
    np.testing.assert_array_equal(replay.evaluate(p,points).total,result.total)

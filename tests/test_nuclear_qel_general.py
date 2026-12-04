"""Cross-consumer contracts for the general NewQEL state expectation."""
from dataclasses import replace
from pathlib import Path
import json

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
import pytest

from genie_diff_scanner.core.contracts import Status, Prediction
from genie_diff_scanner.models import free_weak as weak
from genie_diff_scanner.models import nuclear_general as nuclear, nuclear_map as mapping
from genie_diff_scanner.models import nuclear_measure as measure
from genie_diff_scanner.models import nuclear_qel_general as general
from genie_diff_scanner.models import nuclear_qel_local as local
from genie_diff_scanner.models import nuclear_qel_com as com
from genie_diff_scanner.models import nuclear_qel_invariants as invariants
from genie_diff_scanner.models import nuclear_radial as radial

ROOT = Path(__file__).resolve().parents[1]


def fixture(mode='UseNuclearModel'):
    rows = [json.loads(line) for line in (ROOT/'audit/full-port-execution-2026-10-31/nuclear-qel-angles/integrals-qualified-v2/baseline-1e-10.jsonl').read_text().splitlines()]
    meta = rows[0]
    row = next(r for r in rows[1:] if r['probe']==14 and r['binding_mode']==mode and r['a']==12)
    medium = local.Medium(row['nucleus_mass'],row['remnant_mass'],row['isobar_mass'],meta['local_hbarc'],meta['pauli_hbarc'])
    parameters = {key:float(value['value']) for name in ('elastic_registry','axial_registry','registry')
                  for key,value in meta[name].items() if key in weak.cc_parameter_keys()}
    target = nuclear.Target(12,6,True)
    spec = com.Spec(target,14,mode)
    selection = mapping.Selection(mapping.Algorithm('genie::FGMBodekRitchie','Default'),'NuclearModel')
    child = mapping.resolve_child(selection, {'FermiMomentumTable':'Default',
        'MomentumMax':4.0005,'RFG-MomentumCutOff':.65,'RFG-UseParametrization':True,
        'RFG-NucRemovalE@Pdg=1000060120':.025}, target)
    return parameters, child, medium, spec, row


def test_integral_model_and_pauli_selection_remain_independent():
    _, child, medium, spec, _ = fixture('ValenciaStyleQValue')
    state = general.state(child,.2,.025,.3,1.3,medium,spec,pauli_local=True)
    assert state.kf_initial == pytest.approx(nuclear.parameterized_fermi_momentum(spec.target))
    final = nuclear.Target(12,6,False)
    assert state.pauli_kf == pytest.approx(nuclear.local_fermi_momentum(1.3,final,hbarc=medium.pauli_hbarc))
    assert state.pauli_kf != pytest.approx(state.kf_final,rel=1e-3)
    with pytest.raises(ValueError,match='independently resolved'):
        general.state(child,.2,.025,.3,1.3,medium,spec,pauli_local=False)


def test_cutoff_keeps_correlated_removal_law_after_zeroing_momentum():
    parameters, child, medium, spec, _ = fixture()
    states = measure.StateRule(jnp.array([.1,.5]),jnp.array([.02,.2]),
                               jnp.array([.25,.75]),jnp.asarray(1.),jnp.asarray(True))
    rule = general.Rule(2,2,2,32,2)
    result = general.fold_states(parameters,child,states,medium,spec,12.,0.,
                                  rule=rule,zero_momentum=True)
    def reference(removal):
        initial = general.state(child,0.,removal,0.,0.,medium,spec)
        return invariants.integral(parameters,initial,spec,12.,order=32).total
    expected = .25*reference(.02)+.75*reference(.2)
    np.testing.assert_allclose(result.total,expected,rtol=2e-14)
    assert not np.isclose(float(expected),float(reference(.155)),rtol=1e-5,atol=0.)
    assert result.value_status[0] == Status.OK and np.isnan(result.errors[0])


def test_general_local_route_agrees_with_existing_onshell_fold():
    parameters, _, medium, spec, _ = fixture('OnShell')
    selection = mapping.Selection(mapping.Algorithm('genie::LocalFGM','Default'),'NuclearModel')
    child = mapping.resolve_child(selection, {'FermiMomentumTable':'Default',
        'LFG-MomentumMax':.4005,'LFG-MomentumCutOff':.35037,'SRC-Fraction':.2,
        'LFG-MomentumDependentErmv':False,'LFG-ForcePositiveErmv':False,
        'RFG-NucRemovalE@Pdg=1000060120':.025}, spec.target)
    rule = general.Rule(3,3,3,8,3)
    new = jax.jit(lambda:general.fixed_radius(parameters,child,medium,spec,.8,1.3,rule=rule))()
    rp = radial.RadialParameters(1.4,.025)
    rs = radial.RadialSpec(child.spec,momentum_dependent=False,force_positive=False)
    old = jax.jit(lambda:local.fixed_radius(parameters,child.parameters.momentum,rp,medium,
        spec,rs,.8,1.3,momentum_order=3,orientation_order=3,angular_order=8,
        angular_method='shifted-transfer'))()
    np.testing.assert_allclose(new.total,old.total,rtol=2e-12)
    assert new.value_status[0] == Status.OK
    assert new.gradient_status[0] == Status.UNQUALIFIED


def test_empty_local_native_atom_has_nonzero_fold_and_live_removal():
    parameters, _, medium, spec, _ = fixture()
    selection = mapping.Selection(mapping.Algorithm('genie::LocalFGM','Default'),'NuclearModel')
    child = mapping.resolve_child(selection, {'FermiMomentumTable':'Default',
        'LFG-MomentumMax':1.0005,'LFG-MomentumCutOff':.65,'SRC-Fraction':0.,
        'LFG-MomentumDependentErmv':False,'LFG-ForcePositiveErmv':True,
        'RFG-NucRemovalE@Pdg=1000060120':.02}, spec.target)
    rule = general.Rule(2,4,4,48,4)
    def response(removal):
        updated = replace(child,parameters=child.parameters._replace(removal=removal))
        return general.fixed_radius(parameters,updated,medium,spec,.8,8.,rule=rule).total
    value, gradient = jax.jit(jax.value_and_grad(response))(.02)
    assert value > 0 and jnp.isfinite(gradient) and abs(gradient) > 1e-12
    for step in (1e-5,3e-6):
        np.testing.assert_allclose(gradient,(response(.02+step)-response(.02-step))/(2*step),rtol=2e-7)
    prediction=general.fixed_radius(parameters,child,medium,spec,.8,8.,rule=rule)
    assert prediction.value_status[0] == Status.OK
    assert prediction.gradient_status[0] == Status.UNQUALIFIED


@pytest.mark.parametrize('radius',[1.3,8.5])
def test_local_response_partition_preserves_occupied_and_empty_native_laws(radius):
    parameters, _, medium, spec, _ = fixture()
    child=mapping.resolve_child(
        mapping.Selection(mapping.Algorithm('genie::LocalFGM','Default'),'NuclearModel'),
        {'FermiMomentumTable':'Default','LFG-MomentumMax':.7055,
         'LFG-MomentumCutOff':.65037,'SRC-Fraction':0.,
         'LFG-MomentumDependentErmv':False,'LFG-ForcePositiveErmv':False,
         'LFG-UseMBDistForNegativeErmv':False,
         'RFG-NucRemovalE@Pdg=1000060120':.02},spec.target)
    rule=general.Rule(4,6,16,64,4)
    actual=jax.jit(lambda:general.fixed_radius(parameters,child,medium,spec,.8,radius,
        rule=rule,config=general.NativeConfig(momentum_partition='response')))()
    rs=radial.RadialSpec(child.spec,momentum_dependent=False,force_positive=False)
    expected=jax.jit(lambda:local.fixed_radius(parameters,child.parameters.momentum,
        radial.RadialParameters(4.,.02),medium,spec,rs,.8,radius,
        momentum_order=6,orientation_order=16,angular_order=64,
        angular_method='shifted-transfer',momentum_partition='kinematic'))()
    assert actual.value_status[0]==expected.value_status[0]==Status.OK
    assert actual.gradient_status[0]==Status.UNQUALIFIED
    np.testing.assert_allclose(actual.total,expected.total,rtol=2e-10,atol=0.)


def test_asymmetric_force_positive_valencia_response_contacts():
    params, _, c12, _, _ = fixture('ValenciaStyleQValue')
    medium = local.Medium(37.2155259, c12.remnant_mass, 37.2165193,
                          c12.local_hbarc, c12.pauli_hbarc)
    target = nuclear.Target(40,18,True)
    spec = com.Spec(target,14,'ValenciaStyleQValue')
    child=mapping.resolve_child(
        mapping.Selection(mapping.Algorithm('genie::LocalFGM','SpectralFunctionLikeWithCorrelation'),'NuclearModel'),
        {'FermiMomentumTable':'Default','LFG-MomentumMax':1.,
         'LFG-MomentumCutOff':.7,'SRC-Fraction':.12,
         'LFG-MomentumDependentErmv':True,'LFG-ForcePositiveErmv':True,
         'RFG-NucRemovalE@Pdg=1000180400':.01},target)
    config = general.NativeConfig(momentum_partition='response',angular_quadrature='lab_transfer')
    result = jax.jit(lambda:general.fixed_radius(params,child,medium,spec,.8,3.00891380343587,
                     rule=general.Rule(4,8,8,24,4,azimuth=16),config=config))()
    # Independently linked GENIE p16/c16/q24/phi16 support-split state sum.
    np.testing.assert_allclose(result.total,5.00992218351169e-10,rtol=3e-7,atol=0.)


def test_antineutrino_valencia_preserves_the_forward_pauli_contact():
    params, _, c12, _, _ = fixture('ValenciaStyleQValue')
    target = nuclear.Target(40,18,False)
    medium = local.Medium(37.2155259, c12.remnant_mass, 37.223519,
                          c12.local_hbarc, c12.pauli_hbarc)
    channel = com.Spec(target,-14,'ValenciaStyleQValue')
    child = mapping.resolve_child(
        mapping.Selection(mapping.Algorithm('genie::LocalFGM','SpectralFunctionLikeWithCorrelation'),'NuclearModel'),
        {'FermiMomentumTable':'Default','LFG-MomentumMax':1.,
         'LFG-MomentumCutOff':.7,'SRC-Fraction':.12,
         'LFG-MomentumDependentErmv':True,'LFG-ForcePositiveErmv':True,
         'RFG-NucRemovalE@Pdg=1000180400':.01},target)
    config = general.NativeConfig(momentum_partition='response',angular_quadrature='lab_transfer')
    result = jax.jit(lambda:general.fixed_radius(params,child,medium,channel,.8,3.00891380343587,
                     rule=general.Rule(4,8,8,24,4,azimuth=16),config=config))()
    # Linked GENIE p16/c16/q24/phi16 uses the actual Ar40→Cl40 Q value.
    np.testing.assert_allclose(result.total,1.1227992146827426e-10,rtol=2e-7,atol=0.)


def test_forcepositive_native_binding_preserves_the_forward_pauli_contact():
    params, _, c12, _, _ = fixture('UseNuclearModel')
    target = nuclear.Target(40,18,True)
    medium = local.Medium(37.2155259, c12.remnant_mass, 37.2165193,
                          c12.local_hbarc, c12.pauli_hbarc)
    channel = com.Spec(target,14,'UseNuclearModel')
    child = mapping.resolve_child(
        mapping.Selection(mapping.Algorithm('genie::LocalFGM','SpectralFunctionLikeWithCorrelation'),'NuclearModel'),
        {'FermiMomentumTable':'Default','LFG-MomentumMax':1.,
         'LFG-MomentumCutOff':.7,'SRC-Fraction':.12,
         'LFG-MomentumDependentErmv':True,'LFG-ForcePositiveErmv':True,
         'RFG-NucRemovalE@Pdg=1000180400':.01},target)
    config = general.NativeConfig(momentum_partition='response',angular_quadrature='lab_transfer')
    result = jax.jit(lambda:general.fixed_radius(params,child,medium,channel,.8,3.00891380343587,
                     rule=general.Rule(4,8,8,24,4,azimuth=16),config=config))()
    # Linked GENIE p16/c16/q24/phi16 retains momentum-dependent generated removal.
    np.testing.assert_allclose(result.total,4.4728079655625027e-10,rtol=2e-7,atol=0.)


def test_local_whole_radial_support_cannot_be_hidden_by_valid_quadrature_samples(monkeypatch):
    parameters, _, medium, spec, _ = fixture()
    def child(pmax,cutoff):
        return mapping.resolve_child(
            mapping.Selection(mapping.Algorithm('genie::LocalFGM','Default'),'NuclearModel'),
            {'FermiMomentumTable':'Default','LFG-MomentumMax':pmax,
             'LFG-MomentumCutOff':cutoff,'SRC-Fraction':.02,
             'LFG-MomentumDependentErmv':False,'LFG-ForcePositiveErmv':False,
             'LFG-UseMBDistForNegativeErmv':False,
             'RFG-NucRemovalE@Pdg=1000060120':.025},spec.target)
    # Even if every sampled state reports a valid rate, the original positive
    # law must be rejected when the source support contains a spacelike tail.
    monkeypatch.setattr(general,'fixed_radius',lambda *args,**kwargs:Prediction(
        jnp.array([1.]),jnp.array([Status.OK]),jnp.array([Status.UNQUALIFIED]),jnp.array([0.])))
    config=general.NativeConfig(vertex_method='uniform_volume')
    rule=general.Rule(2,2,2,2,2)
    unsafe=child(1.0005,.95037)
    value=general.integral(parameters,unsafe,medium,spec,.8,config=config,rule=rule)
    assert value.value_status[0]==Status.INVALID_INPUT
    safe=general.integral(parameters,child(.4005,.35037),medium,spec,.8,config=config,rule=rule)
    assert safe.value_status[0]==Status.OK
    reset=general.integral(parameters,unsafe,medium,spec,12.,config=config,rule=rule)
    assert reset.value_status[0]==Status.OK
    np.testing.assert_allclose(reset.total,1.,rtol=0.,atol=0.)


def test_held_state_requires_explicit_input_and_retains_native_value():
    parameters, child, medium, spec, row = fixture()
    config = general.NativeConfig(average_over_nucleons=False)
    with pytest.raises(ValueError,match='held native state'):
        general.integral(parameters,child,medium,spec,.8,config=config)
    initial = com.State(*(jnp.asarray(row[k]) for k in ('momentum','removal_input',
        'nucleus_mass','remnant_mass','isobar_mass','kf_initial','kf_final','pauli_kf')))
    prediction = general.integral(parameters,child,medium,spec,row['energy'],config=config,
        held_state=initial,rule=general.Rule(2,2,2,48,2))
    np.testing.assert_allclose(prediction.total,row['value'],rtol=3e-5)
    assert prediction.gradient_status[0] == Status.UNQUALIFIED


def test_mb_reversed_proposal_tail_is_invalid_before_ordinary_quadrature(monkeypatch):
    parameters, _, medium, spec, _ = fixture()
    def child(pmax,cutoff):
        return mapping.resolve_child(
            mapping.Selection(mapping.Algorithm('genie::LocalFGM','Default'),'NuclearModel'),
            {'FermiMomentumTable':'Default','LFG-MomentumMax':pmax,
             'LFG-MomentumCutOff':cutoff,'SRC-Fraction':.2,
             'LFG-MomentumDependentErmv':True,'LFG-ForcePositiveErmv':False,
             'LFG-UseMBDistForNegativeErmv':True,'SRC-Ermv-C':.12,'SRC-Ermv-sigma':.1,
             'RFG-NucRemovalE@Pdg=1000060120':.004},spec.target)
    # The native reversed MB proposal at large p has a positive interval of
    # spacelike hits. Successful quadrature samples must not hide that tail.
    monkeypatch.setattr(general,'fixed_radius',lambda *args,**kwargs:Prediction(
        jnp.array([1.]),jnp.array([Status.OK]),jnp.array([Status.UNQUALIFIED]),jnp.array([0.])))
    config=general.NativeConfig(vertex_method='uniform_volume')
    rule=general.Rule(2,2,2,2,2)
    unsafe=child(1.0005,.99037)
    ordinary=general.integral(parameters,unsafe,medium,spec,.8,config=config,rule=rule)
    assert ordinary.value_status[0]==Status.INVALID_INPUT
    safe=general.integral(parameters,child(.7005,.65037),medium,spec,.8,config=config,rule=rule)
    assert safe.value_status[0]==Status.OK
    reset=general.integral(parameters,unsafe,medium,spec,12.,config=config,rule=rule)
    assert reset.value_status[0]==Status.OK
    np.testing.assert_allclose(reset.total,1.,rtol=0.,atol=0.)


def test_invalid_positive_weight_state_is_not_conditioned_out():
    parameters, child, medium, spec, _ = fixture()
    states = measure.StateRule(jnp.array([.1,.2]),jnp.array([.02,jnp.nan]),
                               jnp.array([.25,.75]),jnp.asarray(1.),jnp.asarray(False))
    result = general.fold_states(parameters,child,states,medium,spec,.8,1.3,
                                  rule=general.Rule(2,2,2,4,2))
    assert result.value_status[0] == Status.INVALID_INPUT and np.isnan(result.total)


def test_checkpointed_state_slices_preserve_weights_live_columns_and_invalid_law():
    parameters,child,medium,spec,_ = fixture()
    rule=general.Rule(2,2,2,24,2)
    def observed(removal,part=None):
        states=measure.StateRule(jnp.array([.1,.5]),jnp.array([removal,.2]),
            jnp.array([.25,.75]),jnp.asarray(1.),jnp.asarray(True))
        return general.fold_states(parameters,child,states,medium,spec,12.,0.,
            rule=rule,zero_momentum=True,_state_slice=part).total
    complete=jax.jit(jax.value_and_grad(observed))(.02)
    pieces=[jax.jit(jax.value_and_grad(lambda x:observed(x,part)))(.02)
            for part in ((0,1),(1,2))]
    np.testing.assert_allclose(np.sum(pieces,axis=0),complete,rtol=2e-13)
    assert pieces[0][0] > 0 and pieces[1][0] > 0
    invalid=measure.StateRule(jnp.array([.1,.2]),jnp.array([.02,jnp.nan]),
        jnp.array([.25,.75]),jnp.asarray(1.),jnp.asarray(False))
    result=general.fold_states(parameters,child,invalid,medium,spec,12.,0.,
        rule=rule,zero_momentum=True,_state_slice=(0,1))
    assert result.value_status[0] == Status.INVALID_INPUT


def test_generated_positive_histogram_tail_cannot_hide_beyond_quadrature_nodes():
    parameters,child,medium,spec,_=fixture()
    child=mapping.with_xml(child,{'RFG-MomentumCutOff':.95037})
    states=measure.conditional_rule(child,0.,mass=weak.NEUTRON_MASS,order=2)
    for p,w in zip(states.momentum,states.removal):
        initial=general.state(child,p,w,0.,0.,medium,spec)
        assert com.bind(initial,spec,weak.NEUTRON_MASS).valid
    rule=general.Rule(2,2,2,8,2)
    result=jax.jit(lambda:general.fixed_radius(parameters,child,medium,spec,.8,0.,rule=rule))()
    assert result.value_status[0]==Status.INVALID_INPUT and jnp.isnan(result.total)
    # NewQEL overwrites sampled momentum before binding above its cutoff.
    # The same original law is then usable and retains its removal offset.
    cutoff=jax.jit(lambda:general.fixed_radius(parameters,child,medium,spec,12.,0.,
        rule=rule,zero_momentum=True))()
    assert cutoff.value_status[0]==Status.OK and cutoff.total>0


def test_local_constant_positive_tail_is_checked_between_quadrature_nodes():
    parameters,_,medium,spec,_=fixture()
    child=mapping.resolve_child(
        mapping.Selection(mapping.Algorithm('genie::LocalFGM','Default'),'NuclearModel'),
        {'FermiMomentumTable':'Default','LFG-MomentumMax':1.0005,
         'LFG-MomentumCutOff':.95037,'SRC-Fraction':.02,
         'LFG-MomentumDependentErmv':False,'LFG-ForcePositiveErmv':False,
         'RFG-NucRemovalE@Pdg=1000060120':.025},spec.target)
    states=measure.conditional_rule(child,1.3,mass=weak.NEUTRON_MASS,order=2)
    for p,w in zip(states.momentum,states.removal):
        initial=general.state(child,p,w,0.,1.3,medium,spec)
        assert com.bind(initial,spec,weak.NEUTRON_MASS).valid
    rule=general.Rule(2,2,2,8,2)
    result=jax.jit(lambda:general.fixed_radius(parameters,child,medium,spec,.8,1.3,rule=rule))()
    assert result.value_status[0]==Status.INVALID_INPUT and jnp.isnan(result.total)
    # Resetting momentum before binding removes the offending tail while
    # retaining the same generated removal law.
    cutoff=jax.jit(lambda:general.fixed_radius(parameters,child,medium,spec,12.,0.,
        rule=rule,zero_momentum=True))()
    assert cutoff.value_status[0]==Status.OK and cutoff.total>0


def test_cdf_checkpoint_groups_retain_every_response_interval():
    parameters,child,medium,spec,_=fixture()
    states=measure.StateRule(jnp.array([.1,.2,.3,.5]),jnp.array([.02,.08,.2,.3]),
        jnp.array([.1,.2,.3,.4]),jnp.asarray(1.),jnp.asarray(True))
    config=general.NativeConfig(vertex_quadrature='pauli_cdf',momentum_partition='response')
    rule=general.Rule(2,2,2,24,2)
    def evaluate(part=None):
        return general.fold_states(parameters,child,states,medium,spec,12.,0.,
            config=config,rule=rule,zero_momentum=True,_state_slice=part).total
    whole=evaluate();pieces=[evaluate((0,1)),evaluate((1,2))]
    np.testing.assert_allclose(sum(pieces),whole,rtol=2e-14)
    first=general.fold_states(parameters,child,states._replace(
        momentum=states.momentum[jnp.array([0,2])],removal=states.removal[jnp.array([0,2])],
        weights=states.weights[jnp.array([0,2])]),medium,spec,12.,0.,rule=rule,zero_momentum=True).total
    np.testing.assert_allclose(pieces[0],first,rtol=2e-14)


@pytest.mark.parametrize('failure',[Status.UNSUPPORTED,Status.MISSING_ASSET])
def test_missing_or_unsupported_child_status_survives_nan_payload(failure):
    def response(_):
        return Prediction(jnp.array([jnp.nan]),jnp.array([failure]),
                          jnp.array([failure]),jnp.array([jnp.nan]))
    result=general._average(jnp.array([1.]),jnp.array([0.]),response)
    assert result.value_status[0]==failure and result.gradient_status[0]==failure
    assert np.isnan(result.total)


def test_physical_cell_activation_cannot_claim_qualified_raw_derivative():
    def response(value):
        return Prediction(jnp.atleast_1d(value),jnp.array([Status.OK]),
                          jnp.array([Status.OK]),jnp.array([jnp.nan]))
    result=general._average(jnp.array([0.,1.]),jnp.array([7.,2.]),response)
    assert result.total==2. and result.value_status[0]==Status.OK
    assert result.gradient_status[0]==Status.UNQUALIFIED


def test_vertex_weighted_azimuth_preserves_constant_weight_integral():
    parameters,child,medium,spec,_=fixture()
    spec=replace(spec,do_pauli=False)
    initial=general.state(child,.16,.025,.3,1.3,medium,spec)
    class ConstantMeasure:
        def __init__(self,value):self.value=value
        def recoil_boundaries(self):return ()
        def __call__(self,momentum):return jnp.full_like(momentum,self.value)
    plain=invariants.integral(parameters,initial,spec,.8,order=24)
    def weighted(scale):
        return invariants.integral(parameters,initial,spec,.8,order=24,
            azimuth_measure=ConstantMeasure(scale),azimuth_order=24).total
    value,derivative=jax.jit(jax.value_and_grad(weighted))(.37)
    np.testing.assert_allclose(value,.37*plain.total,rtol=2e-13)
    np.testing.assert_allclose(derivative,plain.total,rtol=2e-13)
    with pytest.raises(ValueError,match='no-Pauli'):
        invariants.integral(parameters,initial,replace(spec,do_pauli=True),.8,
            azimuth_measure=ConstantMeasure(1.))
    invalid=invariants.integral(parameters,initial,spec,.8,order=12,
        azimuth_measure=ConstantMeasure(jnp.nan),azimuth_order=8)
    assert invalid.value_status[0]==Status.INVALID_INPUT and jnp.isnan(invalid.total)


def test_cdf_invalid_vertex_law_cannot_become_a_physical_zero():
    parameters,child,medium,spec,_=fixture()
    config=general.NativeConfig(vertex_quadrature='pauli_cdf')
    rule=general.Rule(2,2,2,4,2,4)
    evaluate=jax.jit(lambda r0,energy:general.integral(parameters,child,medium,spec,energy,
        controls=general.Controls(r0,10.),config=config,rule=rule))
    for radius,energy in ((-.1,.8),(0.,.01),(jnp.nan,.8)):
        result=evaluate(radius,energy)
        assert result.value_status[0]==Status.INVALID_INPUT and jnp.isnan(result.total)


def test_absent_recoil_species_keeps_local_zero_and_named_table_semantics():
    parameters,_,medium,_,_=fixture()
    target=nuclear.Target(6,6,False)
    child=mapping.resolve_child(mapping.Selection(mapping.Algorithm('genie::FGMBodekRitchie','Default'),'NuclearModel'),
        {'FermiMomentumTable':'Default','MomentumMax':4.0005,'RFG-MomentumCutOff':.65037,
         'RFG-UseParametrization':True},target)
    spec=com.Spec(target,-14,'ValenciaStyleQValue')
    local_state=general.state(child,.1,.02,.3,1.4,medium,spec)
    assert local_state.kf_initial>0 and local_state.kf_final==0 and local_state.pauli_kf==0
    table={1000060120:(.22,.25)}
    table_state=general.state(child,.1,.02,.3,1.4,medium,spec,pauli_local=False,pauli_table=table)
    assert table_state.pauli_kf==.25
    value,gradient=jax.value_and_grad(lambda r:nuclear.local_fermi_momentum(r,target,neutron=True))(1.4)
    assert value==0 and gradient==0
    # No impossible opposite Target is constructed by the owning CDF route.
    # This is a synthetic medium control of the exact zero-species identity,
    # not qualification of an unavailable stock pure-proton isotope asset.
    spec=replace(spec,binding_mode='UseNuclearModel')
    rule=general.Rule(2,2,2,8,2,4)
    config=general.NativeConfig(vertex_quadrature='pauli_cdf')
    def total(r):
        return general.integral(parameters,child,medium,spec,.8,
            controls=general.Controls(r,10.),config=config,rule=rule).total
    value,gradient=jax.jit(jax.value_and_grad(total))(1.4)
    assert value>0 and gradient==0
    np.testing.assert_array_equal(total(1.4),total(2.))

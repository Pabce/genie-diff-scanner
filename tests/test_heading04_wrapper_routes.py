"""Checked resolved native wrappers preserve component labels and failure gates."""
import jax
import numpy as np
import pytest

from genie_diff_scanner.core import Current, Interaction, Status, Target, compile_model, compile_sum
from genie_diff_scanner.models import free_weak, maid_helicity, maid_xsec, nuclear_nieves_provider
from test_heading04_standalone_basics import ROOT, _evtlib, _norm
from test_nuclear_nieves_coulomb import fixture as nieves_fixture


@pytest.fixture(autouse=True)
def x64():
    with jax.enable_x64():
        yield


def _linear(c0=.4, c1=.6):
    evtlib, norm = _evtlib(), _norm()
    return dict(schema_version=1, algorithm='genie::XSecLinearCombinations', configuration='Default',
                reference_profile='Explicit native linear total with diagnostic event-library graph', assets=[],
                parameters={'LinearCoefficients-0': c0, 'LinearCoefficients-1': c1,
                            'norm:NormScale': norm['parameters']['NormScale']}, normalise=True,
                children=[{'manifest': evtlib, 'observable': 'total', 'native_channel': None, 'bindings': {}},
                          {'manifest': norm, 'observable': 'total', 'native_channel': None,
                           'bindings': {'NormScale': 'norm:NormScale'}}])


def test_linear_total_returns_ordered_children_and_all_checked_operators():
    spec = _linear()
    p = spec['parameters']
    typed = Interaction(12, Current.CC, Target(1000060120, 12, 6), 'DIS')
    model = compile_model(spec, interaction=typed, observable='total', asset_root=ROOT)
    points = [[.35], [1.25]]
    assert model.component_labels == ('CrossSection-0', 'CrossSection-1')
    prediction = model.evaluate(p, points)
    assert prediction.values.shape == (2, 2)
    jac = model.jacobian(p, points)
    rate = prediction.values[0] / p['LinearCoefficients-0']
    norm = prediction.values[1] / p['LinearCoefficients-1']
    np.testing.assert_allclose(jac[:, 0], rate-prediction.total, rtol=2e-15)
    np.testing.assert_allclose(jac[:, 1], norm-prediction.total, rtol=2e-15)
    direction, cotangent = np.array([.3, .5, -.2]), np.array([.1, .9])
    np.testing.assert_allclose(model.jvp(p, points, direction)[1], jac@direction, rtol=2e-15)
    np.testing.assert_allclose(model.vjp(p, points, cotangent)[1], cotangent@jac, rtol=2e-15)
    combined = compile_sum({'linear': model}, required_components=('linear',))
    assert combined.component_labels == (('linear', 'CrossSection-0'), ('linear', 'CrossSection-1'))
    bound = {('linear', key): p[key] for key in model.parameter_names}
    np.testing.assert_allclose(combined.jacobian(bound, points), jac, rtol=2e-15)
    np.testing.assert_array_equal(combined.evaluate(bound, points).values, prediction.values)


def test_actual_missing_linear_child_blocks_empty_selected_and_zero_weights():
    spec = _linear(0., 1.)
    p = spec['parameters']
    typed = Interaction(12, Current.CC, Target(1000080160, 16, 8), 'DIS')
    points = [[.35]]
    for selected in ((), ('LinearCoefficients-1',)):
        model = compile_model(spec, interaction=typed, observable='total', asset_root=ROOT, free_parameters=selected)
        prediction = model.evaluate(p, points)
        assert int(prediction.value_status[0, 0]) == Status.MISSING_ASSET
        assert np.isnan(prediction.total).all()
        for op, args in [(model.jacobian, ()), (model.jvp, ([1.]*len(selected),)), (model.vjp, ([1.],))]:
            with pytest.raises(ValueError, match='required native linear child'):
                op(p, points, *args)


def test_ordinary_maid_keeps_two_pole_mass_consumers_and_active_cut():
    resonance = 'P33(1232)'
    res = ('DeltaMass', 'DeltaWidth', f'PiBR@{resonance}', f'TwoPiBR@{resonance}', f'EtaBR@{resonance}', 'DeltaXr')
    helicity = dict(zip(maid_helicity.P33_SCALARS, (1.232, .71, 300., -6.37, -12.4, .01, -.021, .12, .23, .16, .23, 4.9)))
    p = {'RES-EM-XSecScale': 1., 'Wcut': 1.7, 'PionMass': .13957018, 'EtaNMass': .547862,
         **dict(zip(res, (1.232, .13, 1., 0., 0., .57))), **{'helicity:'+k: v for k, v in helicity.items()}}
    spec = dict(schema_version=1, algorithm='genie::MAIDRESPXSec', configuration='Default',
                reference_profile='Explicit ordinary MAID P33 proton fixture', parameters=p, assets=[],
                constants={**maid_xsec.Constants(1/137.03599976, .938272081, .939565413)._asdict(), 'lepton_mass': .0005109989461},
                resonance_keys=res,
                selectors={'HelicityAmplAlg': 'genie::MAIDHelicityAmplModelEMp/Default', 'AmplitudeSource': 'MAID2007',
                           'UseRSFallbackForMissingResonances': False, 'ApplyRSNativeWCut': False,
                           'assume_free_nucleon': True, 'BreitWignerMode': 'MAIDW2'})
    interaction = Interaction(11, Current.EM, Target(2212, 1, 1, 'nucleon'), 'RES', 2212, resonance)
    model = compile_model(spec, interaction=interaction, observable='d2Sigma_dW_dQ2',
                          free_parameters=('RES-EM-XSecScale', 'Wcut', 'DeltaMass', 'helicity:DeltaMass'))
    names = [leaf.consumer for leaf in model.parameter_registry if leaf.key == 'DeltaMass']
    assert len(names) == len(set(names)) == 2
    x = [[4., 1.232, .3]]
    value = float(model.evaluate(p, x).total[0])
    assert value > 0
    np.testing.assert_allclose(model.jacobian(p, x)[0, :2], [value, 0.], rtol=2e-15)
    assert int(model.evaluate({**p, 'Wcut': 1.232}, x).gradient_status[0, 0]) == Status.UNDEFINED_DERIVATIVE


def test_nieves_fixed_state_preserves_com_measure_and_owning_scale():
    meta, row, p, state, legacy = nieves_fixture()
    state = {name: np.asarray(value).tolist() for name, value in state._asdict().items()}
    constants = dict(potential=0., radius=row['radius'], hbarc=meta['pauli_hbarc'],
                     initial_mass=free_weak.NEUTRON_MASS, final_mass=free_weak.PROTON_MASS,
                     lepton_mass=free_weak.LEPTON_MASSES[14], gf=free_weak.FERMI_CONSTANT,
                     pion_mass=free_weak.CHARGED_PION_MASS, q2_min=free_weak.NATIVE_Q2_MIN)
    spec = dict(schema_version=1, algorithm='genie::NievesQELCCPXSec', configuration='Dipole',
                reference_profile='Fixed-state Nieves Ar40 portable profile', parameters=p, assets=[],
                fixed_state=state, constants=constants,
                selectors={'FormFactorsAlg': 'genie::LwlynSmithFFCC/Dipole',
                           'ElasticFormFactorsModel': 'genie::BBA07ELFormFactorsModel/Default',
                           'AxialFormFactorModel': 'genie::DipoleAxialFormFactorModel/Default',
                           'empty_target_provider': 'genie::LocalFGM/Default', 'PrintDebugData': False,
                           'QvalueShifterAlg': None, 'do_rpa': True, 'do_coulomb': True, 'do_pauli': True,
                           'binding_mode': legacy.binding_mode})
    interaction = Interaction(14, Current.CC, Target(1000180400, 40, 18), 'QEL', 2112)
    name = 'QEL-CC-XSecScale'
    model = compile_model(spec, interaction=interaction, observable='fixed_state_d2Sigma_dcostheta_star_dphi_star',
                          free_parameters=(name,))
    points = [[row[k] for k in ('energy', 'cosine', 'phi')]]
    assert model.measure == nuclear_nieves_provider.MEASURE
    value = float(model.evaluate(p, points).total[0])
    assert value > 0
    np.testing.assert_allclose(model.jacobian(p, points), [[value/p[name]]], rtol=2e-13)

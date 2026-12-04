"""Common physical Rosenbluth projections and native fixed-state LS angular kernels."""
import numpy as np

from genie_diff_scanner.core import Current, Interaction, Numerics, Status, Target, compile_model, load_model_manifest
from genie_diff_scanner.models import free_elastic, free_weak, nuclear_qel_angular_integral
from test_heading04_standalone_basics import ELASTIC, ROOT
from test_nuclear_qel_angular_integral import fixture as angular_fixture
from test_nuclear_qel_com import fixture as com_fixture


def test_rosenbluth_common_angular_and_finite_elastic_bin_with_moving_cut():
    from jax import enable_x64

    original = load_model_manifest(ROOT/'config/free-elastic-bba07.json')
    key = 'EM-Q2-min'
    p = {**original['parameters'], key: .04}
    spec = {**original, 'parameters': p,
            'parameter_consumers': {**original['parameter_consumers'], key: 'genie::KPhaseSpace'}}
    e = 1.1
    c = spec['constants']
    mass, ml = c['proton_mass_GeV'], c['electron_mass_GeV']
    points = [[e, .82]]
    bounds = [[e, 0., e, -.8, 1.]]
    with enable_x64():
        angular = compile_model(spec, interaction=ELASTIC, observable='elastic_angular_density', free_parameters=(key,))
        projected = compile_model(spec, interaction=ELASTIC, observable='elastic_outgoing_bin', free_parameters=(key,))
        density = compile_model(spec, interaction=ELASTIC, observable='dSigma_dQ2', free_parameters=())
        assert angular.measure.coordinates == ('costheta_l',)
        assert projected.measure.kind == 'integral'
        expected = free_elastic.rosenbluth_elastic_measure('BBA07', p, *points[0], mass, proton=True,
                   alpha=c['alpha'], scale=p['QEL-EM-XSecScale'], q2_min=p[key], lepton_mass=ml)
        np.testing.assert_allclose(angular.evaluate(p, points).total, expected.dsigma_dcosine, rtol=2e-13)
        boundary = density.evaluate(p, [[e, p[key]]]).total
        np.testing.assert_allclose(projected.jacobian(p, bounds)[:, 0], -boundary, rtol=3e-7)
        np.testing.assert_allclose(projected.vjp(p, bounds, [1.])[1], -boundary, rtol=3e-7)
        q2 = float(free_elastic.q2_from_cosine(*points[0], mass, ml))
        assert int(angular.evaluate({**p, key: q2}, points).gradient_status[0, 0]) == Status.UNDEFINED_DERIVATIVE


def _ls_manifest(p, state, binding):
    held = {key: np.asarray(value).tolist() for key, value in state._asdict().items()}
    return dict(schema_version=1, algorithm='genie::LwlynSmithQELCCPXSec', configuration='Dipole',
                reference_profile='Explicit fixed nuclear state LS COM', parameters=p, assets=[], fixed_state=held,
                selectors={'FormFactorsAlg': 'genie::LwlynSmithFFCC/Dipole',
                           'ElasticFormFactorsModel': 'genie::BBA07ELFormFactorsModel/Default',
                           'AxialFormFactorModel': 'genie::DipoleAxialFormFactorModel/Default',
                           'do_pauli': True, 'binding_mode': binding},
                constants={'initial_mass': free_weak.NEUTRON_MASS, 'final_mass': free_weak.PROTON_MASS,
                           'lepton_mass': free_weak.LEPTON_MASSES[14], 'gf': free_weak.FERMI_CONSTANT,
                           'pion_mass': free_weak.CHARGED_PION_MASS, 'q2_min': free_weak.NATIVE_Q2_MIN})


def test_fixed_ls_com_common_point_replays_native_and_actual_invalid_state():
    p, state, row = com_fixture()
    spec = _ls_manifest(p, state, row['binding_mode'])
    interaction = Interaction(14, Current.CC, Target(1000060120, 12, 6), 'QEL', 2112)
    key = 'QEL-CC-XSecScale'
    observable = 'fixed_state_d2Sigma_dcostheta_star_dphi_star'
    model = compile_model(spec, interaction=interaction, observable=observable, free_parameters=(key,))
    points = [[row[k] for k in ('energy', 'cosine', 'phi')]]
    value, tangent = model.jvp(p, points, [1.])
    np.testing.assert_allclose(value, row['value'], rtol=2e-12)
    np.testing.assert_allclose(tangent, value/p[key], rtol=2e-13)
    bad = {**spec, 'fixed_state': {**spec['fixed_state'], 'nucleus_mass': -1.}}
    invalid = compile_model(bad, interaction=interaction, observable=observable, free_parameters=())
    assert int(invalid.evaluate(p, points).value_status[0, 0]) == Status.INVALID_INPUT


def test_fixed_ls_com_common_angle_integral_and_selected_transpose():
    p, state, profile = angular_fixture()
    spec = _ls_manifest(p, state, profile.binding_mode)
    interaction = Interaction(14, Current.CC, Target(1000060120, 12, 6), 'QEL', 2112)
    key = 'QEL-CC-XSecScale'
    n = Numerics(order=20, relative_tolerance=3e-6)
    model = compile_model(spec, interaction=interaction, observable='fixed_state_angular_total',
                          free_parameters=(key,), numerics=n)
    value = model.evaluate(p, [[.8]]).total
    expected = nuclear_qel_angular_integral.integral(p, state, profile, .8, order=40, phi_order=40).total
    assert model.measure.normalization == 'per_nucleus'
    np.testing.assert_allclose(value, expected, rtol=2e-13)
    np.testing.assert_allclose(model.vjp(p, [[.8]], [1.])[1], value/p[key], rtol=3e-12)

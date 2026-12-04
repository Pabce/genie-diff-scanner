import json
from dataclasses import replace
import hashlib
from pathlib import Path
from genie_diff_scanner.genie_paths import genie_data_root

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from genie_diff_scanner.core.compiled import Numerics, compile_model
from genie_diff_scanner.core.contracts import Current, Interaction, Status, Target
from genie_diff_scanner.core.susav2 import ASSET_HASHES, POINT_OBSERVABLE
from genie_diff_scanner.models import qel_form_factors
from genie_diff_scanner.models import nuclear_general, nuclear_qel_com, nuclear_qel_invariants
from genie_diff_scanner.models import elastic_outgoing, nuclear_elastic, nuclear_elastic_fold, nuclear_map, nuclear_qel_legacy
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre

jax.config.update('jax_enable_x64', True)

ROOT = Path(__file__).resolve().parents[1]
PARAMETERS = json.loads((ROOT/'audit/full-port-execution-2026-10-31/qel-form-factors/qualified-v1/fixtures.json')
                        .read_text())['parameters']


def rosenbluth_manifest():
    parameters = {key: value for key, value in PARAMETERS['LwlynSmithCC'].items()
                  if key.startswith(('BBA07-', 'AnomMagnMoment-'))}
    parameters['QEL-EM-XSecScale'] = 1.
    return {'schema_version': 1, 'algorithm': 'genie::RosenbluthPXSec', 'configuration': 'Default',
            'reference_profile': 'G21 C12 local suppression', 'parameters': parameters, 'assets': [],
            'constants': {'pdg_mass': .938272081, 'lepton_mass': .0005109989461,
                          'q2_min': .02, 'alpha': .0072973525664, 'hbarc': .1973269804},
            'selectors': {'state_representation': 'hit_four_vector', 'XSec-Integrator': 'genie::QELXSec/Default',
                          'NuclearSuppression': 'local', 'assume_free_nucleon': False,
                          'ElasticFormFactorsModel': 'genie::BBA07ELFormFactorsModel/Default',
                          'UseElFFTransverseEnhancement': False, 'EM-Q2-min-source': 'native_fallback'}}


REACTION = Interaction(11, Current.EM, Target(1000060120, 12, 6), 'QEL', 2212)
STATE = [1.2, .1, .03, -.08, .91, 1.2]


def test_fixed_state_native_clone_drops_assume_free_for_total_only():
    spec = rosenbluth_manifest()
    parameters = spec['parameters']
    normal = compile_model(spec, interaction=REACTION, observable='total')
    spec['selectors']['assume_free_nucleon'] = True
    copied = compile_model(spec, interaction=REACTION, observable='total')
    np.testing.assert_allclose(normal.evaluate(parameters, [STATE]).total, copied.evaluate(parameters, [STATE]).total)
    assert copied.measure.normalization == 'per_nucleus'

    spec['parameters'] = {k: v for k, v in parameters.items() if k != 'QEL-EM-XSecScale'}
    point = compile_model(spec, interaction=REACTION, observable='dSigma_dQ2')
    assert point.measure.normalization == 'per_nucleon'
    assert 'QEL-EM-XSecScale' not in point.parameter_names
    assert point.evaluate(spec['parameters'], [[*STATE, .12]]).total[0] > 0.


def test_live_xml_cutoff_and_operator_products():
    spec = rosenbluth_manifest()
    spec['selectors']['EM-Q2-min-source'] = 'Kinematics'
    p = spec['parameters']
    p['EM-Q2-min'] = .02
    checked = compile_model(spec, interaction=REACTION, observable='Q2_bin',
                            free_parameters=('EM-Q2-min', 'QEL-EM-XSecScale'),
                            numerics=Numerics(order=16, relative_tolerance=2e-6))
    points = [[*STATE, 0., .15]]
    jac = checked.jacobian(p, points)
    assert jac[0, 0] < 0 and jac[0, 1] > 0
    direction = jnp.array([.02, .4])
    _, jvp = checked.jvp(p, points, direction)
    _, vjp = checked.vjp(p, points, jnp.array([1.]))
    np.testing.assert_allclose(jvp, jac @ direction, rtol=3e-13)
    np.testing.assert_allclose(vjp, jac[0], rtol=3e-13)
    boundary = [[*STATE, 0., .02]]
    result = checked.evaluate(p, boundary)
    assert result.value_status[0, 0] == Status.PHYSICAL_ZERO
    assert result.gradient_status[0, 0] == Status.UNDEFINED_DERIVATIVE
    with pytest.raises(ValueError, match='Derivative unavailable'):
        checked.jacobian(p, boundary)


def test_provider_keeps_nc_parent_moment_separate_and_running_energy_live():
    profile = qel_form_factors.Provider('LwlynSmithNC', 'Galster', 'MArun')
    params = {'elastic': {'EL-Mv': .84, 'Galster-Gen-p': 5.6, 'AnomMagnMoment-P': 2.7, 'AnomMagnMoment-N': -1.9},
              'axial': {'QEL-Ma': 1.03, 'QEL-FA0': -1.267, 'QEL-E0': .3},
              'current': {'WeinbergAngle': .5, 'AnomMagnMoment-P': 2.8}}

    def axial_at(energy, target_a):
        return qel_form_factors.evaluate(profile, params, .2, .938, lab_energy=energy, target_a=target_a)

    np.testing.assert_allclose(axial_at(1., 2), axial_at(2., 2))
    assert axial_at(1., 12)[2] != axial_at(2., 12)[2]
    changed = {'current': {**params['current'], 'AnomMagnMoment-P': 3.1}}
    old, new = axial_at(1., 12), qel_form_factors.evaluate(profile, {**params, **changed}, .2, .938,
                                                         lab_energy=1., target_a=12)
    assert old[1] != new[1]
    np.testing.assert_array_equal(old[jnp.array([0, 2, 3])], new[jnp.array([0, 2, 3])])


def test_grouped_cc_provider_matches_retained_fixed_state_com_and_invariant_rules():
    spec = nuclear_qel_com.Spec(nuclear_general.Target(12, 6, True), 14, 'UseNuclearModel', False)
    state = nuclear_qel_com.State(jnp.array([.12, -.03, .08]), .02, 11.12, 10.26, 11.13, .16, .18, .19)
    defaults = PARAMETERS['LwlynSmithCC']
    rate = {'CabibboAngle': .227, 'QEL-CC-XSecScale': 1.}
    base = {**defaults, **rate}
    provider = qel_form_factors.Provider('LwlynSmithCC', 'BBA07', 'Dipole')
    tree = {**rate, 'form_factors': {group: {k: defaults[k] for k in keys}
                                    for group, keys in provider.parameter_keys().items()}}
    callback = qel_form_factors.nuclear_cc_provider(provider)
    default = nuclear_qel_com.differential(base, state, spec, 1.4, .2, .8)
    alternate = nuclear_qel_com.differential(tree, state, spec, 1.4, .2, .8, form_factors=callback)
    assert default.total > 0.
    np.testing.assert_allclose(alternate.total, default.total, rtol=3e-14)
    default = nuclear_qel_invariants.integral(base, state, spec, 1.4, order=12)
    alternate = nuclear_qel_invariants.integral(tree, state, spec, 1.4, order=12, form_factors=callback)
    assert default.total > 0.
    np.testing.assert_allclose(alternate.total, default.total, rtol=3e-14)


def test_free_ahrens_outgoing_two_body_bins_partition_total():
    p = dict(zip(('WeinbergAngle','EL-Axial-Eta','QEL-FA0','QEL-Ma','QEL-Mv',
                  'AnomMagnMoment-P','AnomMagnMoment-N'), (.50, .12, -1.267, 1.0, .84, 2.793, -1.913)))
    spec = {'schema_version': 1, 'algorithm': 'genie::AhrensNCELPXSec', 'configuration': 'Default',
            'reference_profile': 'Free neutron two-body NC', 'parameters': p, 'assets': [],
            'constants': {'proton_mass_GeV': .938272081, 'neutron_mass_GeV': .939565413,
                          'fermi_constant_GeV_minus2': 1.16639e-5, 'q2_min_GeV2': 1e-4}}
    interaction = Interaction(-14, Current.NC, Target(2112, 1, 0, 'nucleon'), 'QEL', 2112)
    total = compile_model(spec, interaction=interaction, observable='total')
    angular = compile_model(spec, interaction=interaction, observable='lepton_energy_angle_bin')
    rectangles = [[1.2, 0., 1.2, -1., .2], [1.2, 0., 1.2, .2, 1.]]
    values = angular.evaluate(p, rectangles).total
    assert jnp.all(values > 0.)
    np.testing.assert_allclose(jnp.sum(values), total.evaluate(p, [[1.2]]).total[0], rtol=3e-13)


def test_free_cc_named_running_and_zexp_child_routes():
    spec = json.loads((ROOT/'config/free-ccqe-com.json').read_text())
    interaction = Interaction(14, Current.CC, Target(2112, 1, 0, 'nucleon'), 'QEL', 2112)
    base = compile_model(spec, interaction=interaction, observable='native_legacy_dSigma_dQ2')
    sample = [[1.5, .25]]
    value = base.evaluate(spec['parameters'], sample).total
    running = {**spec, 'configuration': 'RunningMA', 'parameters': {**spec['parameters'], 'QEL-E0': .34},
               'selectors': {**spec['selectors'], 'FormFactorsAlg': 'genie::LwlynSmithFFCC/RunningMA',
                             'AxialFormFactorModel': 'genie::MArunAxialFormFactorModel/Default'}}
    routed = compile_model(running, interaction=interaction, observable='native_legacy_dSigma_dQ2')
    assert 'QEL-E0' not in routed.free_parameters
    np.testing.assert_array_equal(routed.evaluate(running['parameters'], sample).total, value)

    zeta = dict(running, configuration='ZExp')
    p = {k: v for k, v in spec['parameters'].items() if k != 'QEL-Ma'}
    p.update({'QEL-T0': -.28, 'QEL-Tcut': .1764, 'QEL-Z_A1': 2.3, 'QEL-Z_A2': -.6})
    zeta['parameters'] = p
    zeta['selectors'] = {**spec['selectors'], 'FormFactorsAlg': 'genie::LwlynSmithFFCC/ZExp',
                         'AxialFormFactorModel': 'genie::ZExpAxialFormFactorModel/Default',
                         'QEL-Kmax': 2, 'QEL-Q4limit': False}
    routed = compile_model(zeta, interaction=interaction, observable='native_legacy_dSigma_dQ2',
                           free_parameters=('QEL-Z_A1',))
    assert routed.evaluate(p, sample).total[0] > 0.
    assert routed.jacobian(p, sample)[0, 0] != 0.


def test_moving_hit_lab_energy_bins_partition_exact_recoil_support():
    spec = rosenbluth_manifest()
    params = spec['parameters']
    projection = compile_model(spec, interaction=REACTION, observable='lepton_energy_bin',
                               free_parameters=('QEL-EM-XSecScale',))
    full, lower, upper = projection.evaluate(params, [[*STATE, 0., 1.4], [*STATE, 0., .8],
                                                       [*STATE, .8, 1.4]]).total
    assert lower > 0 and upper > 0
    np.testing.assert_allclose(full, lower+upper, rtol=5e-8)
    points = [[*STATE, .25, .8]]
    expected = projection.evaluate(params, points).total
    assert expected[0] > 0
    np.testing.assert_allclose(projection.jacobian(params, points)[:, 0], expected, rtol=2e-13)


def test_old_ls_owner_selects_held_state_or_ground_state_momentum_average():
    species = nuclear_general.Target(12, 6, True)
    source = nuclear_map.Selection(nuclear_map.Algorithm('genie::FGMBodekRitchie', 'Default'), 'NuclearModel')
    registry = {'FermiMomentumTable': 'Default', 'MomentumMax': .2505, 'RFG-MomentumCutOff': .25,
                'RFG-UseParametrization': True, 'RFG-NucRemovalE@Pdg=1000060120': .03}
    child = nuclear_map.resolve_child(source, registry, species)
    config = qel_form_factors.Provider('LwlynSmithCC', 'Galster', 'Dipole')
    forms = qel_form_factors.nuclear_cc_provider(config)
    params = {'CabibboAngle': .227, 'QEL-CC-XSecScale': 1., 'form_factors': {
        'elastic': {'EL-Mv': .84, 'Galster-Gen-p': 5.6, 'AnomMagnMoment-P': 2.793, 'AnomMagnMoment-N': -1.913},
        'axial': {'QEL-FA0': -1.267, 'QEL-Ma': 1.03}}}
    profile = nuclear_elastic.Profile(species, 14, 'local', .939565413, .1056583745, .0001,
                                      1.16639e-5, cc_recoil_mass=.938272081)
    state = nuclear_elastic.from_lab(1.2, (.08, 0., -.1, .91), .6, lepton_mass=0.)
    options = {'nucleus_mass': 11.12, 'remnant_mass': 10.26, 'vertex_r0': 1.2,
               'vertex_method': 'uniform_volume', 'momentum_average': True, 'integral_model_is_lfg': False,
               'radius_order': 2, 'momentum_order': 2, 'direction_order': 2, 'q2_order': 8, 'form_factors': forms}
    expected = nuclear_elastic.integral(params, state, profile, gauss_legendre(8), form_factors=forms)
    result = nuclear_qel_legacy.old_owner_total(params, state, profile, child, cutoff_energy=.5, **options)
    np.testing.assert_allclose(result.value, expected.value, rtol=2e-13)
    averaged = nuclear_qel_legacy.old_owner_total(params, state, profile, child, cutoff_energy=2., **options)
    assert averaged.value_status == Status.OK and averaged.value > 0.
    assert float(averaged.value) != pytest.approx(float(result.value), rel=1e-4, abs=1e-18)


def test_old_ls_sf1d_history_retains_prior_direction_and_leaves_held_branch_unchanged():
    from genie_diff_scanner.models import nuclear_spectral1d_sampler as sampler
    from test_nuclear_spectral1d import synthetic

    species = nuclear_general.Target(12,6,True)
    source = nuclear_map.Selection(nuclear_map.Algorithm('genie::SpectralFunc1d','Default'),'IntegralNuclearModel')
    child = nuclear_map.resolve_child(source,{'FermiMomentumTable':'Default','UseRFGRemovalE':True,
        'UseRFGMomentumCutoff':True,'RFG-MomentumCutOff':1000.,'RFG-NucRemovalE@Pdg=1000060120':.03},species)
    assets = sampler.prepare(synthetic())
    forms = qel_form_factors.nuclear_cc_provider(qel_form_factors.Provider('LwlynSmithCC','Galster','Dipole'))
    params = {'CabibboAngle':.227,'QEL-CC-XSecScale':1.,'form_factors':{'elastic':{'EL-Mv':.84,
        'Galster-Gen-p':5.6,'AnomMagnMoment-P':2.793,'AnomMagnMoment-N':-1.913},
        'axial':{'QEL-FA0':-1.267,'QEL-Ma':1.03}}}
    profile = nuclear_elastic.Profile(species,14,'table',.939565413,.1056583745,.0001,
                                      1.16639e-5,cc_recoil_mass=.938272081)
    ma,mr,beam = 11.1748631,10.2540193,1.2
    state = nuclear_elastic.from_lab(beam,(0.,0.,0.,.939565413),0.,lepton_mass=0.)
    prior = jnp.asarray([.13,-.08,.21])
    prior_energy = ma-jnp.hypot(mr,jnp.linalg.norm(prior))
    prior_state = nuclear_elastic.from_lab(beam,jnp.r_[prior,prior_energy],0.,lepton_mass=0.)
    factors = {'form_factors':forms,'fermi_momentum':.23,'final_fermi_momentum':.22}
    options = {'nucleus_mass':ma,'remnant_mass':mr,'vertex_r0':1.2,'vertex_method':'uniform_volume',
               'momentum_average':True,'integral_model_is_lfg':False,
               'radius_order':2,'momentum_order':2,'direction_order':4,'q2_order':12,'assets':assets,**factors}
    prior_rate = nuclear_elastic.integral(params,prior_state,profile,gauss_legendre(12),**factors)
    accepted = nuclear_qel_legacy.old_owner_total(params,state,profile,child,cutoff_energy=2.,**options)
    predicted = nuclear_qel_legacy.old_owner_total(params,state,profile,child,cutoff_energy=2.,
                                                   spectral_prior_momentum=prior,**options)
    proposal = float(sampler.proposal_acceptance(assets,child.parameters,child.spec).probability)
    failure = (1.-proposal)**1001
    stale = sum(failure**draw for draw in range(1,2001))/2000
    assert .001<stale<.9
    assert predicted.value_status == Status.OK
    np.testing.assert_allclose(predicted.value,(1.-stale)*accepted.value+stale*prior_rate.value,rtol=2e-12)
    exhausted = replace(child,parameters=child.parameters._replace(cutoff=.005))
    stale_only = nuclear_qel_legacy.old_owner_total(params,state,profile,exhausted,cutoff_energy=2.,
                                                   spectral_prior_momentum=prior,**options)
    np.testing.assert_allclose(stale_only.value,prior_rate.value,rtol=3e-14)
    invalid_stale = nuclear_qel_legacy.old_owner_total(params,state,profile,exhausted,cutoff_energy=2.,
                                                       spectral_prior_momentum=jnp.array([0.,0.,1.5]),**options)
    assert invalid_stale.value_status == Status.INVALID_INPUT
    held = nuclear_qel_legacy.old_owner_total(params,state,profile,child,cutoff_energy=.5,
                                              spectral_prior_momentum=prior,**options)
    expected_held = nuclear_elastic.integral(params,state,profile,gauss_legendre(12),**factors)
    np.testing.assert_allclose(held.value,expected_held.value,rtol=3e-14)
    mix = nuclear_qel_legacy._weighted(
        nuclear_elastic.Result(jnp.array([0.,2.]),jnp.array([1,0]),jnp.array([1,0])),jnp.array([.5,.5]))
    assert mix.value==1. and mix.value_status==mix.gradient_status==Status.OK


def test_moving_ahrens_massless_energy_angle_partition():
    params = dict(zip(('WeinbergAngle','EL-Axial-Eta','QEL-FA0','QEL-Ma','QEL-Mv',
                       'AnomMagnMoment-P','AnomMagnMoment-N'), (.50, .12, -1.267, 1.0, .84, 2.793, -1.913)))
    spec = rosenbluth_manifest()
    spec.update(algorithm='genie::AhrensNCELPXSec', parameters=params)
    for key in ('ElasticFormFactorsModel','UseElFFTransverseEnhancement','EM-Q2-min-source'):
        spec['selectors'].pop(key)
    spec['constants'].pop('alpha')
    spec['constants'].update(gf=1.16639e-5, q2_min=1e-4, lepton_mass=0.)
    reaction = Interaction(14, Current.NC, REACTION.target, 'QEL', 2212)
    unit = compile_model(spec, interaction=reaction, observable='lepton_energy_bin')
    axis = compile_model(spec, interaction=reaction, observable='lepton_energy_angle_bin')
    energy_bins = [[*STATE, .2, 1.22]]
    rectangles = [[*STATE, .2, 1.22, -1., .6], [*STATE, .2, 1.22, .6, 1.]]
    values = axis.evaluate(params, rectangles).total
    assert jnp.all(values > 0)
    np.testing.assert_allclose(jnp.sum(values), unit.evaluate(params, energy_bins).total[0], rtol=4e-9)


def test_generated_ahrens_measure_retains_zero_pauli_states_without_renormalizing():
    p = dict(zip(('WeinbergAngle','EL-Axial-Eta','QEL-FA0','QEL-Ma','QEL-Mv',
                  'AnomMagnMoment-P','AnomMagnMoment-N'), (.50, .12, -1.267, 1.0, .84, 2.793, -1.913)))
    species = nuclear_general.Target(12, 6, True)
    source = nuclear_map.Selection(nuclear_map.Algorithm('genie::FGMBodekRitchie', 'Default'), 'NuclearModel')
    registry = {'FermiMomentumTable': 'Default', 'MomentumMax': .2505, 'RFG-MomentumCutOff': .25,
                'RFG-UseParametrization': True, 'RFG-NucRemovalE@Pdg=1000060120': .03}
    child = nuclear_map.resolve_child(source, registry, species)
    profile = nuclear_elastic.Profile(species, 14, 'none', .939565413, 0., 1e-4, 1.16639e-5, assume_free=True)
    medium = nuclear_elastic_fold.Medium(11.12, 10.26, .938272081, 1.8756)
    options = dict(rule=nuclear_elastic_fold.Rule(2,2,2,8,2), method='uniform_volume')
    ordinary = nuclear_elastic_fold.expectation(p, 1.2, profile, child, medium, **options)
    blocked = nuclear_elastic_fold.expectation(p, 1.2, profile, child, medium,
                                              pauli_momentum=lambda _: 10., **options)
    assert ordinary.total > 0. and ordinary.gradient_status[0] == Status.UNQUALIFIED
    assert blocked.total == 0. and blocked.value_status[0] == Status.PHYSICAL_ZERO


def test_moving_muon_angle_projection_retains_both_elastic_support_roots():
    spec = rosenbluth_manifest()
    mass = .1056583745
    spec['constants']['lepton_mass'] = mass
    params = spec['parameters']
    reaction = Interaction(13, Current.EM, REACTION.target, 'QEL', 2212)
    energy_only = compile_model(spec, interaction=reaction, observable='lepton_energy_bin')
    angular = compile_model(spec, interaction=reaction, observable='lepton_energy_angle_bin',
                            free_parameters=('QEL-EM-XSecScale',))
    bounds = [*STATE, 0., 1.4]
    stationary = [1.2, 0., 0., 0., .938272081, 1.2, 0., 1.4]
    intervals = [[*item, low, high] for item in (bounds, stationary)
                 for low, high in ((-1., .6), (.6, 1.))]
    values = angular.evaluate(params, intervals).total
    assert jnp.all(values > 0.)
    np.testing.assert_allclose(jnp.sum(values.reshape(2, 2), axis=1),
                               energy_only.evaluate(params, [bounds, stationary]).total, rtol=4e-8)
    np.testing.assert_allclose(angular.jacobian(params, intervals)[:, 0], values, rtol=2e-13)

    energy = STATE[0]
    geometry = elastic_outgoing.geometry(energy, STATE[1:5], mass, mass, .938272081)
    phi = np.linspace(0., 2*np.pi, 20000, endpoint=False)
    for q2 in (.04, .18, .4):
        cstar = (geometry.transfer_center-q2)/geometry.transfer_slope
        outgoing = np.asarray(geometry.energy_center + geometry.energy_parallel*cstar +
                              geometry.energy_transverse*jnp.sqrt(1-cstar**2)*np.cos(phi))
        numerator = energy*outgoing-q2/2-mass**2
        cosine = numerator/np.sqrt((energy**2-mass**2)*(outgoing**2-mass**2))
        lower, upper, coslo, coshi = .2, 1.2, .5, .9
        reference = np.mean((outgoing >= lower) & (outgoing <= upper) & (cosine >= coslo) & (cosine <= coshi))
        fraction, _ = elastic_outgoing.massive_energy_angle_bin(geometry, energy, mass, lower, upper, coslo, coshi)
        assert float(fraction(q2)) == pytest.approx(reference, abs=1.5e-4)


def test_actual_g21_hybrid_free_override_and_nuclear_default_choose_native_charts():
    campaign = ROOT/'audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe'
    observed = json.loads((campaign/'hybrid-routes-pilot-receipt.json').read_text())['receipts']
    named = next(item for item in observed if item['configuration'] == 'SuSAv2-QEL')
    routes = {key: value.split('/', 1) for key, value in named['native_sources'].items()
              if key.startswith('XSecAlg@Interaction=')}
    default = named['native_sources']['DefaultXSecAlg'].split('/', 1)
    weak_child = json.loads((ROOT/'config/free-ccqe-com.json').read_text())
    weak_id = [weak_child['algorithm'], weak_child['configuration']]
    em_id = ['genie::RosenbluthPXSec', 'Default']
    em_child = {'algorithm': em_id[0], 'configuration': em_id[1]}
    tensor_child = {'algorithm': default[0], 'configuration': default[1]}
    parent = {'schema_version': 1, 'algorithm': 'genie::HybridXSecAlgorithm', 'configuration': 'SuSAv2-QEL',
              'reference_profile': 'Native exact G21 Hybrid QE keys', 'parameters': weak_child['parameters'],
              'assets': [], 'ownership': 'factory', 'default_identity': default, 'routes': routes}
    rows = [
         {'identity': weak_id, 'manifest': weak_child, 'native_channel': None,
          'observables': {'dSigma_dQ2': 'native_legacy_dSigma_dQ2'}},
         {'identity': em_id, 'manifest': em_child, 'native_channel': None, 'observables': {}},
         {'identity': default, 'manifest': tensor_child, 'native_channel': None, 'observables': {}}]
    key = 'nu:14;tgt:1000000010;N:2112;proc:Weak[CC],QES;'
    native_free = next(row['hybrid_value'] for row in named['cases'] if row['key']=='XSecAlg@Interaction='+key)
    free = Interaction(14, Current.CC, Target(2112, 1, 0, 'nucleon'), 'QEL', 2112, key)
    standalone = compile_model({**parent, 'children': rows}, interaction=free, observable='dSigma_dQ2')
    assert native_free > 0
    np.testing.assert_allclose(standalone.evaluate(weak_child['parameters'], [[5., .22]]).total[0],
                               native_free, rtol=2e-12)
    wrong = [{**rows[0], 'observables': {'dSigma_dQ2': 'dSigma_dQ2'}}, *rows[1:]]
    with pytest.raises(ValueError, match='historical XSec'):
        compile_model({**parent, 'children': wrong}, interaction=free, observable='dSigma_dQ2')
    wrong_total = [{**rows[0], 'observables': {'total': 'support_split_total'}}, *rows[1:]]
    with pytest.raises(ValueError, match='COM profile is diagnostic'):
        compile_model({**parent, 'children': wrong_total}, interaction=free, observable='total')

    owns = json.loads((campaign/'hybrid-integral-routing-receipt.json').read_text())['cases']
    actual = next(item for item in owns if item['identity']['configuration']=='SuSAv2-QEL')
    key = 'nu:11;tgt:1000010010;N:2212;proc:EM,QES;'
    native_em = next(row['value'] for row in actual['observations'] if row['key']=='XSecAlg@Interaction='+key)
    resolved_em = rosenbluth_manifest()
    resolved_em['selectors'].update(state_representation='stationary_free',NuclearSuppression='none')
    p_em = resolved_em['parameters']
    charged = Interaction(11,Current.EM,Target(2212,1,1,'nucleon'),'QEL',2212,key)
    extended = [rows[0],{**rows[1],'manifest':resolved_em,'observables':{'total':'total'}},rows[2]]
    total_em = compile_model({**parent,'children':extended,'parameters':p_em},interaction=charged,
                              observable='total',free_parameters=('QEL-EM-XSecScale',))
    value,tangent = total_em.jvp(p_em,[[1.2]],[1.])
    np.testing.assert_allclose(value[0],native_em,rtol=4e-5)
    np.testing.assert_allclose(tangent[0],value[0]/p_em['QEL-EM-XSecScale'],rtol=3e-13)

    # Real selected tensor bytes and a nonzero native point from the named
    # child receipt keep the nuclear-default test independent of the free route.
    asset = genie_data_root()/'evgen/hadron_tensors/crpa_susav2/SuSAv2_1000060120_QE_Full.dat'
    if not asset.is_file():
        return
    fixture = ROOT/'audit/full-port-execution-2026-10-31/qel-susav2-general/point-pilot-v1/named.json'
    cases = json.loads(fixture.read_text())['cases']
    native = next(item for item in cases if item['row'][:3] == [1000060120, 14, 2112] and item['native'] > 0)
    key = 'nu:14;tgt:1000060120;N:2112;proc:Weak[CC],QES;'
    nuclear = replace(free, target=Target(1000060120, 12, 6), native_channel=key)
    tensor_child.update(schema_version=1, reference_profile='Resolved C12 SuSAv2 CC child',
        parameters=native['parameters'], selectors={'Model-Config': 1, 'FermiMomentumTable': 'SuSA'},
        assets=[{'path': str(asset), 'sha256': ASSET_HASHES['QE_Full'], 'policy': 'strict', 'kind': 'QE_Full'}],
        constants={'incident_mass': 0., 'final_mass': .1056583745, 'alpha': 1./137.03599976,
                   'fermi_constant': 1.16639e-5},
        profile={'target_pdg': 1000060120, 'probe_pdg': 14, 'hit_pdg': 2112, 'kf_target_pdg': 1000060120,
                 'kf_reference_pdg': 1000060120, 'qvalue_shifter': False, 'reference_q_value': None})
    rows[2]['observables'] = {POINT_OBSERVABLE: POINT_OBSERVABLE}
    compiled = compile_model({**parent, 'parameters': native['parameters'], 'children': rows},
                             interaction=nuclear, observable=POINT_OBSERVABLE)
    assert all(item.consumer == 'genie::SuSAv2QELPXSec/SuSAv2' for item in compiled.parameter_registry)
    np.testing.assert_allclose(compiled.evaluate(native['parameters'], [native['row'][3:]]).total[0],
                               native['native'], rtol=3e-10)


def test_stationary_free_tau_rosenbluth_keeps_two_outgoing_angle_branches():
    spec = rosenbluth_manifest()
    mass = spec['constants']['pdg_mass']
    tau = 1.77686
    spec['constants']['lepton_mass'] = tau
    spec['selectors'].update(state_representation='stationary_free', NuclearSuppression='none')
    reaction = Interaction(-15, Current.EM, Target(2212, 1, 1, 'nucleon'), 'QEL', 2212)
    opts = dict(interaction=reaction, free_parameters=('QEL-EM-XSecScale',))
    transfer = compile_model(spec, observable='dSigma_dQ2', **opts)
    angular = compile_model(spec, observable='dSigma_dcostheta', **opts)
    outgoing, jacobian, active, caustic = elastic_outgoing.stationary_energy_branches(5., .86, tau, mass)
    assert jnp.all(active) and not jnp.any(caustic)
    q2 = 2*mass*(5.-outgoing)
    p = spec['parameters']
    columns = transfer.evaluate(p, [[5., float(q)] for q in q2]).total
    assert jnp.all(columns > 0.)
    np.testing.assert_allclose(angular.evaluate(p, [[5., .86]]).total[0], jacobian@columns, rtol=3e-13)
    energy = compile_model(spec, observable='dSigma_dEprime', **opts)
    np.testing.assert_allclose(energy.evaluate(p, [[5., float(e)] for e in outgoing]).total,
                               2*mass*columns, rtol=3e-13)


def test_grouped_free_cc_zexp_children_keep_independent_xml_coordinates():
    spec = json.loads((ROOT/'config/free-ccqe-com.json').read_text())
    source = ROOT/'audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/provider-alternative-receipt.json'
    records = json.loads(source.read_text())['receipts']
    baseline = next(record for record in records if record['identity']['profile'] == 'zel-order2')
    elastic = baseline['parameters']['main']
    axial = {'QEL-T0': -.28, 'QEL-Tcut': .1764, 'QEL-FA0': -1.267, 'QEL-Z_A1': 2.3, 'QEL-Z_A2': -.6}
    p = {k: spec['parameters'][k] for k in ('CabibboAngle', 'QEL-CC-XSecScale')}
    p.update({f'elastic::{k}': float(v) for k, v in elastic.items()})
    p.update({f'axial::{k}': v for k, v in axial.items()})
    spec.update(configuration='Default', selectors={
        'form_factor_layout': 'grouped', 'FormFactorsAlg': 'genie::LwlynSmithFFCC/ZExp',
        'ElasticFormFactorsModel': 'genie::ZExpELFormFactorModel/Default',
        'AxialFormFactorModel': 'genie::ZExpAxialFormFactorModel/Default',
        'ElasticKmax': 2, 'ElasticQ4limit': True, 'AxialKmax': 2, 'AxialQ4limit': False,
        'UseElFFTransverseEnhancement': False, 'XSec-Integrator': 'genie::NewQELXSec/Default'}, parameters=p)
    reaction = Interaction(14, Current.CC, Target(2112, 1, 0, 'nucleon'), 'QEL', 2112)
    coordinates = ('elastic::QEL-T0', 'axial::QEL-T0')
    model = compile_model(spec, interaction=reaction, observable='dSigma_dQ2', free_parameters=coordinates)
    consumer = [(i.consumer, i.key) for i in model.parameter_registry if i.key == 'QEL-T0']
    assert consumer == [('genie::ZExpELFormFactorModel/Default', 'QEL-T0'),
                        ('genie::ZExpAxialFormFactorModel/Default', 'QEL-T0')]
    points = [[1.6, .21], [2.4, .76]]
    value = model.evaluate(p, points).total
    assert jnp.all(value > 0)
    jacobian = model.jacobian(p, points)
    assert jnp.all(jacobian != 0.)
    assert not np.allclose(jacobian[:, 0]/value, jacobian[:, 1]/value, rtol=1e-4)


def test_portable_generated_fold_routes_table_and_rate_xml_operator(tmp_path):
    path = tmp_path/'fermi.xml'
    path.write_text('<fermi_momentum_const><kf_table name="Default">'
        '<kf nucleus_pdgc="1000060120"><p>.22</p><n>.23</n></kf></kf_table></fermi_momentum_const>')
    asset_digest = hashlib.sha256(path.read_bytes()).hexdigest()
    parameters = dict(zip(('WeinbergAngle','EL-Axial-Eta','QEL-FA0','QEL-Ma','QEL-Mv',
                           'AnomMagnMoment-P','AnomMagnMoment-N'), (.50,.12,-1.267,1.0,.84,2.793,-1.913)))
    parameters.update({'nuclear.pmax': .2505, 'nuclear.cutoff': .25, 'nuclear.removal': .03, 'NUCL-R0':1.2, 'kf.neutron':.23})
    child = {'name':'genie::FGMBodekRitchie','config':'Default'}
    integral = {'algorithm':child, 'registry':{'FermiMomentumTable':'Default','MomentumMax':.2505,
        'RFG-MomentumCutOff':.25,'RFG-UseParametrization':False,'RFG-NucRemovalE@Pdg=1000060120':.03},
        'children':[], 'bindings':{'MomentumMax':'nuclear.pmax','RFG-MomentumCutOff':'nuclear.cutoff',
                                  'RFG-NucRemovalE@Pdg=1000060120':'nuclear.removal'}}
    data = {'schema_version':1,'integral':integral,
        'global': {'algorithm':child,'registry':{},'children':[],'bindings':{}},
        'fermi_table_default':'Default','pauli_fermi_table':'Default',
        'fermi_tables':{'Default':{'path':path.name,'sha256':asset_digest}},'spectral_assets':{},
        'table_bindings':[{'coordinate':'kf.neutron','table':'Default','pdg':1000060120,'species':'n'}]}
    opts = {'vertex':{'algorithm':'genie::VertexGenerator/Default','method':'uniform_volume','r0':1.2},
            'binding':{'algorithm':'genie::FermiMover/Default','KeepHitNuclOnMassShell':False,'MomentumDependentErmv':False},
            'medium':{'nucleus_mass':11.12,'remnant_mass':10.26,'other_mass':.938272081,
                      'deuteron_mass':1.8756,'hbarc':.1973269804}, 'pauli':None,
            'coarse_rule':{'radius':2,'momentum':2,'direction':3,'transfer':10,'removal':2},
            'fine_rule':{'radius':2,'momentum':2,'direction':3,'transfer':18,'removal':2}}
    manifest = {'schema_version':1,'algorithm':'genie::AhrensNCELPXSec','configuration':'Default',
        'reference_profile':'explicit generated BR rate fixture','parameters':parameters,'assets':[],
        'constants':{'pdg_mass':.939565413,'lepton_mass':0.,'q2_min':1e-4,'hbarc':.1973269804,'gf':1.16639e-5},
        'selectors':{'state_representation':'fermi_mover','NuclearSuppression':'table','assume_free_nucleon':False,
                     'XSec-Integrator':'genie::QELXSec/Default'},'nuclear_input':data,'fold':opts}
    reaction = Interaction(-14, Current.NC, REACTION.target, 'QEL', 2112)
    using = {'interaction':reaction,'observable':'generated_state_total','asset_root':tmp_path,
             'numerics':Numerics(order=16,relative_tolerance=3e-5,absolute_tolerance=1e-26)}
    model = compile_model(manifest, free_parameters=('QEL-Ma',), **using)
    fallback = {'name':'genie::LocalFGM','config':'Default'}
    mapped = {**data,'integral':{'algorithm':{'name':'genie::NuclearModelMap','config':'Default'},
        'registry':{'NuclearModel':fallback,'NuclearModel@Pdg=1000060130':child},
        'children':[{'algorithm':fallback,'registry':{}},{'algorithm':child,'registry':integral['registry']}],
        'bindings':integral['bindings']}}
    map_model = compile_model({**manifest,'nuclear_input':mapped},free_parameters=('QEL-Ma',),**using)
    table_model = compile_model(manifest,free_parameters=('kf.neutron',),**using)
    em = rosenbluth_manifest()
    em['selectors'].update(state_representation='fermi_mover', NuclearSuppression='table',
                           **{'EM-Q2-min-source':'Kinematics'})
    em['parameters'].update({name:parameters[name] for name in
                            ('nuclear.pmax','nuclear.cutoff','nuclear.removal','NUCL-R0','kf.neutron')})
    em['parameters']['EM-Q2-min'] = .02
    em.update(nuclear_input=data, fold=opts)
    reaction_em = replace(reaction, probe_pdg=11, current=Current.EM, process='QEL')
    density = compile_model(em,interaction=reaction_em,observable='dSigma_dEprime',asset_root=tmp_path,
                            free_parameters=('EM-Q2-min',))
    outgoing = jnp.asarray([[.18,.115]])
    mass = em['constants']['lepton_mass']
    e, ep = outgoing[0]
    span = 2*jnp.sqrt((e-mass)*(e+mass))*jnp.sqrt((ep-mass)*(ep+mass))
    for equal in (2*(e*ep-mass*mass)-span, 2*(e*ep-mass*mass)+span):
        tied = {**em['parameters'],'EM-Q2-min':equal}
        assert density.boundary_kernel(tied,outgoing,('EM-Q2-min',))[0]
        assert not density.boundary_kernel(tied,outgoing,('QEL-EM-XSecScale',))[0]
        assert not density.boundary_kernel({**tied,'EM-Q2-min':equal+1e-7},outgoing,('EM-Q2-min',))[0]
    projected_fold={**opts,
        'coarse_rule':{**opts['coarse_rule'],'momentum':8,'direction':12,'transfer':24},
        'fine_rule':{**opts['fine_rule'],'momentum':12,'direction':18,'transfer':32}}
    projected=compile_model({**manifest,'fold':projected_fold},interaction=reaction,
        observable='lepton_energy_bin',asset_root=tmp_path,free_parameters=('nuclear.pmax','kf.neutron'),
        numerics=Numerics(order=16,relative_tolerance=3e-5,absolute_tolerance=1e-26))
    path.unlink()
    points = [[1.2]]
    kf = parameters['kf.neutron']
    step = 1e-6
    lower = table_model.evaluate({**parameters,'kf.neutron':kf-step},points).total[0]
    upper = table_model.evaluate({**parameters,'kf.neutron':kf+step},points).total[0]
    np.testing.assert_allclose(table_model.jacobian(parameters,points)[0,0],(upper-lower)/(2*step),rtol=5e-6)
    fill = 229*(parameters['nuclear.pmax']/249)
    boundary = table_model.evaluate({**parameters,'kf.neutron':fill},points)
    assert boundary.gradient_status[0,0] == Status.UNDEFINED_DERIVATIVE
    value, tangent = model.jvp(parameters, points, [1.])
    assert value[0] > 0 and tangent[0] != 0.
    np.testing.assert_array_equal(map_model.evaluate(parameters,points).total,value)
    np.testing.assert_allclose(model.vjp(parameters, points, [1.])[1], tangent, rtol=3e-12)
    assert 'nuclear.removal' in model.inactive_parameters
    assert model.evaluate({**parameters,'kf.neutron':.225},points).total[0] != value[0]

    outgoing=[[1.2,.42,.8]]
    selected=projected.free_parameters
    direction=jnp.array([.35,-.2])
    jac=projected.jacobian(parameters,outgoing)[0]
    assert jnp.all(jnp.isfinite(jac)) and jnp.all(jac!=0.)
    _,product=projected.jvp(parameters,outgoing,direction)
    _,transpose=projected.vjp(parameters,outgoing,[.4])
    np.testing.assert_allclose(product[0],jac@direction,rtol=3e-12)
    np.testing.assert_allclose(transpose,.4*jac,rtol=3e-12)
    step=1.3e-6
    sides=[{**parameters,**{key:parameters[key]+sign*step*d for key,d in zip(selected,direction,strict=True)}}
           for sign in (-1.,1.)]
    fd=(projected.evaluate(sides[1],outgoing).total-projected.evaluate(sides[0],outgoing).total)/(2*step)
    np.testing.assert_allclose(product,fd,rtol=3e-6)



def test_collinear_invariant_scalar_xml_operator_has_finite_limit():
    spec = nuclear_qel_com.Spec(nuclear_general.Target(12,6,True),14,'UseNuclearModel',False)
    state = nuclear_qel_com.State(jnp.zeros(3),.02,11.12,10.26,11.13,.16,.18,.19)
    defaults = {**PARAMETERS['LwlynSmithCC'],'CabibboAngle':.227,'QEL-CC-XSecScale':1.}
    opts = {'order':32}
    args = (defaults,state,spec,12.)
    raw = nuclear_qel_invariants.integral(*args,**opts)
    held = nuclear_qel_invariants.integral(*args,**opts,fixed_collinear=True)
    assert raw.gradient_status[0] == Status.UNDEFINED_DERIVATIVE
    assert held.gradient_status[0] == Status.OK
    np.testing.assert_allclose(held.total,raw.total,rtol=2e-15)
    invalid = state._replace(momentum=jnp.array([.12,0.,0.]))
    assert nuclear_qel_invariants.integral(defaults,invalid,spec,12.,**opts,fixed_collinear=True).value_status[0] == Status.INVALID_INPUT

    def response(x):
        return nuclear_qel_invariants.integral({**defaults,'QEL-Ma':x[0]},state._replace(removal=x[1]),
            spec,12.,**opts,fixed_collinear=True).total

    point = jnp.array([defaults['QEL-Ma'],state.removal])
    direction = jnp.array([.3,-.4])
    tangent = jax.jvp(response,(point,),(direction,))[1]
    cotangent = jax.vjp(response,point)[1](jnp.ones(()))[0]
    assert bool(jnp.all(jnp.isfinite(cotangent))) and abs(float(tangent)) > 0.
    np.testing.assert_allclose(cotangent@direction,tangent,rtol=3e-13)
    for step in (1e-5,3e-6):
        fd = (response(point+step*direction)-response(point-step*direction))/(2*step)
        np.testing.assert_allclose(fd,tangent,rtol=5e-8)


def test_portable_legacy_ls_owner_separates_held_and_averaged_q2(tmp_path):
    from genie_diff_scanner.core.free_ccqe import CONSTANTS
    path = tmp_path/'fermi.xml'
    path.write_text('<fermi_momentum_const><kf_table name="Default">'
        '<kf nucleus_pdgc="1000060120"><p>.22</p><n>.23</n></kf></kf_table></fermi_momentum_const>')
    verified = {'path':path.name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    child = {'name':'genie::FGMBodekRitchie','config':'Default'}
    native_keys = {'MomentumMax':.2505,'RFG-MomentumCutOff':.25,'RFG-NucRemovalE@Pdg=1000060120':.02}
    bindings = {key:'BR.'+key for key in native_keys}
    data = {'schema_version':1,'integral':{'algorithm':child,'registry':{'FermiMomentumTable':'Default',
        'RFG-UseParametrization':False,**native_keys},'children':[],'bindings':bindings},
        'global':{'algorithm':child,'registry':{},'children':[],'bindings':{}},'fermi_table_default':'Default',
        'pauli_fermi_table':'Default','fermi_tables':{'Default':verified},'spectral_assets':{}}
    data['table_bindings'] = [
        {'coordinate':'default_neutron_kf','table':'Default','pdg':1000060120,'species':'n'},
        {'coordinate':'default_proton_kf','table':'Default','pdg':1000060120,'species':'p'}]
    parameters = {'CabibboAngle':.227,'QEL-CC-XSecScale':1.,'elastic::EL-Mv':.84,'elastic::Galster-Gen-p':5.6,
        'elastic::AnomMagnMoment-P':2.793,'elastic::AnomMagnMoment-N':-1.913,
        'axial::QEL-Ma':1.03,'axial::QEL-FA0':-1.267,'NUCL-R0':1.4,'default_neutron_kf':.23,'default_proton_kf':.22,'IntegralNuclearInfluenceCutoffEnergy':10.,
        **{bindings[key]:value for key,value in native_keys.items()}}
    constants = dict(zip(CONSTANTS,(.938272081,.939565413,.0005109989461,.1056583745,1.77686,
                                   .13957018,1.16639e-5,1e-4)))
    constants['hbarc'] = .1973269804
    selectors = {'NuclearSuppression':'table','form_factor_layout':'grouped',
        'IntegralAverageOverNucleonMomentum':True,'vertex_method':'uniform_volume',
        'XSec-Integrator':'genie::QELXSec/Default','FormFactorsAlg':'genie::LwlynSmithFFCC/Dipole',
        'ElasticFormFactorsModel':'genie::GalsterELFormFactorsModel/Default','isIsoscalarNucleon':True,
        'AxialFormFactorModel':'genie::DipoleAxialFormFactorModel/Default','UseElFFTransverseEnhancement':False}
    order = {'radius_order':2,'momentum_order':3,'direction_order':4,'q2_order':12}
    manifest = {'schema_version':1,'algorithm':'genie::LwlynSmithQELCCPXSec','configuration':'DipoleAndOldIntegrator',
        'reference_profile':'explicit legacy portable fixture','assets':[],'parameters':parameters,'selectors':selectors,
        'constants':constants,'medium':{'nucleus_mass':11.1748631,'remnant_mass':10.2540193},'nuclear_input':data,
        'coarse_rule':order,'fine_rule':{**order,'q2_order':24}}
    reaction = Interaction(14,Current.CC,REACTION.target,'QEL',2112)
    options = {'interaction':reaction,'asset_root':tmp_path,'free_parameters':('axial::QEL-Ma',),
               'numerics':Numerics(order=12,relative_tolerance=4e-5,absolute_tolerance=1e-25)}
    point = compile_model(manifest,observable='legacy_qel_fixed_state_dSigma_dQ2',**options)
    total = compile_model(manifest,observable='legacy_qel_nuclear_expectation',**options)
    states = [[1.2,0.,0.,0.,.939565413,0.],[20.,0.,0.,0.,.939565413,0.]]
    registered = dict(zip(total.parameter_names,total.parameter_registry,strict=True))
    assert registered['default_neutron_kf'].activity == 'active'
    cutoff = compile_model(manifest,observable='legacy_qel_nuclear_expectation',
        **{**options,'free_parameters':('IntegralNuclearInfluenceCutoffEnergy',)})
    missing = {**manifest,'nuclear_input':{**data,'table_bindings':data['table_bindings'][:1]}}
    missing['parameters'] = {k:v for k,v in parameters.items() if k!='default_proton_kf'}
    with pytest.raises(ValueError,match='Every consumed historical LS Fermi table XML cell'):
        compile_model(missing,observable='legacy_qel_nuclear_expectation',**options)
    radial_only = {**manifest,'fine_rule':{**order,'radius_order':3}}
    with pytest.raises(ValueError,match='active historical LS quadrature axis'):
        compile_model(radial_only,observable='legacy_qel_nuclear_expectation',**options)
    path.unlink()
    assert point.evaluate(parameters,[[*states[0],.24]]).total[0] > 0.
    values, tangents = total.jvp(parameters,states,[1.])
    assert bool(jnp.all(values > 0.)) and bool(jnp.all(tangents != 0.))
    updated = {**parameters,'IntegralNuclearInfluenceCutoffEnergy':1.}
    held_both = total.evaluate(updated,states).total
    np.testing.assert_allclose(held_both[1],values[1],rtol=3e-14)
    assert abs(float(held_both[0]/values[0]-1.)) > 1e-4
    beam,*hit,radius=states[0]
    rest=float(nuclear_elastic.from_lab(beam,hit,radius,lepton_mass=0.).rest_energy)
    tie = {**parameters,'IntegralNuclearInfluenceCutoffEnergy':rest}
    assert total.evaluate(tie,states[:1]).gradient_status[0,0] == Status.OK
    assert cutoff.evaluate(tie,states[:1]).gradient_status[0,0] == Status.UNDEFINED_DERIVATIVE


def test_grouped_free_cc_bba03_join_rejects_point_derivative():
    path = ROOT/'audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/free-cc-provider-receipt.json'
    case = next(row for row in json.loads(path.read_text())['cases'] if row['identity']['profile'] == 'bba03-join')
    spec = case['manifest']
    key = 'elastic::BBA03-Q2Max'
    probe = case['identity']['rows'][0][0]
    hit = 2112 if probe>0 else 2212
    interaction = Interaction(probe,Current.CC,Target(hit,1,int(hit==2212),'nucleon'),'QEL',hit)
    compiled = compile_model(spec,interaction=interaction,observable='native_legacy_dSigma_dQ2',free_parameters=(key,))
    parameters = spec['parameters']
    outside = [[8.,parameters[key]+.1]]
    tie = [[8.,parameters[key]]]
    assert compiled.evaluate(parameters,tie).value_status[0,0] == Status.OK
    assert compiled.evaluate(parameters,tie).gradient_status[0,0] == Status.UNDEFINED_DERIVATIVE
    assert abs(float(compiled.jacobian(parameters,outside)[0,0])) > 0.
    with pytest.raises(ValueError,match='Derivative unavailable'):
        compiled.jacobian(parameters,tie)


def test_spectral_fermi_mover_lightcone_uses_full_active_triangle_support():
    from genie_diff_scanner.models import nuclear_elastic_fold, nuclear_spectral
    # The high-p, high-removal corner has zero vertex density. Its triangle
    # still carries positive mass in any sufficiently small neighborhood.
    grid = nuclear_spectral.Grid(jnp.array([0.,.5]),jnp.array([0.,.5]),
        jnp.array([[1.,1.],[1.,0.]]),jnp.array([[True]]))
    medium = nuclear_elastic_fold.Medium(11.,10.2,.938,1.8756)
    check = nuclear_elastic_fold.spectral_binding_support
    assert bool(check(grid,medium,.939,keep_on_shell=False,momentum_dependent=False)[0])
    assert not bool(check(grid,medium,.939,keep_on_shell=False,momentum_dependent=True)[0])
    assert bool(check(grid,medium,.939,keep_on_shell=True,momentum_dependent=False)[0])
    touching = nuclear_spectral.Grid(jnp.array([0.,.5]), jnp.array([0.,.5]), grid.density, grid.diagonals)
    valid, boundary = check(touching,nuclear_elastic_fold.Medium(1.125,.375,.938,1.8756),.939,
                            keep_on_shell=False,momentum_dependent=False)
    assert bool(valid) and bool(boundary)


def test_generated_em_direction_threshold_inverts_native_massive_limit():
    from scipy.optimize import brentq
    from genie_diff_scanner.models import free_elastic, nuclear_elastic
    for mass,lepton,cutoff in ((.89,.0005109989461,.02),(.95,.1056583745,.12),
                                (.91,1.77686,3.4),(.91,1.77686,.02)):
        recoil=.939565413
        minimum=max(lepton,((recoil+lepton)**2-mass**2)/(2*mass))
        def high(energy):
            return float(free_elastic.native_em_q2_limits(energy,mass,lepton,cutoff,recoil_mass=recoil)[1])
        reference=minimum if high(minimum)>=cutoff else brentq(lambda e:high(e)-cutoff,minimum,20.,xtol=5e-16)
        exact=nuclear_elastic.electromagnetic_transfer_threshold(mass,recoil,lepton,cutoff)
        np.testing.assert_allclose(exact,reference,rtol=7e-13,atol=1e-14)
        assert high(float(exact)+1e-6) >= cutoff
        if reference!=minimum:
            assert high(float(exact)-1e-6) < cutoff


def test_outgoing_energy_density_exact_azimuth_and_collinear_rules():
    from genie_diff_scanner.models.elastic_outgoing import EnergyProjection, energy_density_rule
    from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
    rule = gauss_legendre(12)
    geometry = EnergyProjection(.6,.5,1.1,.22,.17,True,True)
    edges = jnp.array([.1,.32,.61,1.1])
    result = jax.jit(lambda e:energy_density_rule(geometry,e,edges,rule))(1.18)
    assert not bool(result.singular)
    np.testing.assert_allclose(np.sum(result.weights),.5/np.hypot(.22,.17),rtol=3e-15)
    assert np.all((result.transfer >= edges[:-1,None]) & (result.transfer <= edges[1:,None]))
    assert np.sum(energy_density_rule(geometry,1.5,edges,rule).weights) == 0.

    collinear = geometry._replace(energy_transverse=0.)
    result = energy_density_rule(collinear,1.1+.22*.4,edges,rule)
    np.testing.assert_allclose(result.transfer[0,0],.6-.5*.4,rtol=3e-15)
    np.testing.assert_allclose(np.sum(result.weights),.5/.22,rtol=3e-15)
    singular = energy_density_rule(collinear._replace(energy_parallel=0.),1.1,edges,rule)
    assert bool(singular.singular) and np.sum(singular.weights) == 0.


def test_generated_fermi_mover_binding_checks_unsampled_histogram_tails():
    from genie_diff_scanner.models import nuclear_elastic_fold as fold, nuclear_map, nuclear_radial
    target = nuclear_general.Target(12,6,True)
    medium = fold.Medium(11.1748631,10.2540193,.938272081,1.8756129)
    hit = .939565413
    br_id = nuclear_map.Algorithm('genie::FGMBodekRitchie','Default')
    br = nuclear_map.resolve_child(nuclear_map.Selection(br_id,'NuclearModel'),
        {'FermiMomentumTable':'SuSA','MomentumMax':4.0005,'RFG-MomentumCutOff':1.05,'RFG-UseParametrization':False},target)
    table = {target.pdg:(.228,.228)}
    assert not bool(fold.nonlocal_binding_support(br,medium,hit,table=table)[0])
    assert bool(fold.nonlocal_binding_support(br,medium,hit,table=table,keep_on_shell=True)[0])

    local_id = nuclear_map.Algorithm('genie::LocalFGM','Default')
    selected = nuclear_map.Selection(local_id,'NuclearModel')
    settings = {'FermiMomentumTable':'Default','LFG-MomentumMax':1.1005,'LFG-MomentumCutOff':.65,'SRC-Fraction':.18,
        'LFG-MomentumDependentErmv':True,'LFG-ForcePositiveErmv':False,
        'LFG-UseMBDistForNegativeErmv':True,'RFG-NucRemovalE@Pdg=1000060120':0.}
    mb = nuclear_map.resolve_child(selected,settings,target)
    radial = nuclear_radial.RadialSpec(mb.spec,method='uniform_volume',momentum_dependent=True)
    assert bool(fold.local_binding_support(mb,medium,hit,1.4,radial)[0])
    assert not bool(fold.local_binding_support(mb,medium,hit,1.4,radial,momentum_dependent=True)[0])
    gated = nuclear_map.resolve_child(selected,{**settings,'LFG-ForcePositiveErmv':True},target)
    force_positive = replace(radial,force_positive=True)
    assert bool(fold.local_binding_support(gated,medium,hit,1.4,force_positive,momentum_dependent=True)[0])


def test_spectral1d_binding_cubic_maximum_includes_interior_critical_point():
    from genie_diff_scanner.models.nuclear_elastic_fold import _polynomial_maximum
    # Intervals where a simple endpoint-only check would miss a positive tail.
    coefficients = jnp.array([[-1.,5.,-4.,-.01],[-1.,3.,-3.,0.]])
    value = jax.jit(_polynomial_maximum)(coefficients,jnp.zeros(2),jnp.ones(2))
    assert value[0] > .55 and value[1] < 0.


def test_effective_massless_nc_forward_join_moves_with_binding():
    from genie_diff_scanner.models import nuclear_effective, nuclear_elastic_fold as fold
    target=nuclear_general.Target(12,6,True)
    params=nuclear_effective.Parameters(1.0005,.65037,.42,.32,.5,2.,1.,.5,.01,.0125,.7)
    spec=nuclear_effective.Spec(nuclear_general.HistogramSpec.at(params.pmax))
    from types import SimpleNamespace
    medium=fold.Medium(11.1748631,10.2540193,.938272081,1.8756129)
    mass=.939565413
    profile=nuclear_elastic.Profile(target,14,'table',mass,0.,.0001,1.1663787e-5)

    def join(binding):
        state=SimpleNamespace(parameters=params._replace(binding=binding),spec=spec)
        return fold.effective_massless_nc_joins(state,medium,profile,1.65,momentum_dependent=False)[0]

    roots=join(params.binding)
    assert roots[0]==0. and .3<roots[1]<.65
    energy=nuclear_effective.initial_energies(params,roots[1],mass,medium.other_mass,
        medium.nucleus_mass,medium.deuteron_mass)[1]
    hit_mass=jnp.sqrt((energy-roots[1])*(energy+roots[1]))
    beam=1.65*(energy-roots[1])/hit_mass
    threshold=nuclear_elastic.weak_transfer_threshold(hit_mass,mass,0.,profile.q2_min)
    np.testing.assert_allclose(beam,threshold,rtol=3e-14)
    tangent=jax.jacfwd(join)(params.binding)
    step=1e-6
    finite_difference=(join(params.binding+step)-join(params.binding-step))/(2*step)
    assert tangent[1]!=0.
    np.testing.assert_allclose(tangent,finite_difference,rtol=1e-8)


def test_energy_density_polar_contacts_obey_lab_conservation_and_move_with_cutoff():
    beam, outgoing, lepton, recoil = .18, .115, .000511, .93957
    momentum, cutoff, upper = .25, .08, .9
    hit_energy = 11.1748631-np.hypot(10.2540193,momentum)
    hit_mass = np.sqrt(hit_energy**2-momentum**2)

    def contacts(q2):
        return elastic_outgoing.energy_density_direction_joins(
            beam,outgoing,hit_energy,momentum,hit_mass,lepton,recoil,q2,upper)

    energies = np.asarray(contacts(cutoff))
    np.testing.assert_array_equal(energies[[0,-1]],[-1.,upper])
    assert np.all(np.diff(energies)>0.)
    beam_p = np.sqrt(beam**2-lepton**2)
    outgoing_p = np.sqrt(outgoing**2-lepton**2)
    for c in energies[[1,4]]:
        s = hit_mass**2+lepton**2+2*(beam*hit_energy-beam_p*momentum*c)
        total_p2 = momentum**2+beam_p**2+2*beam_p*momentum*c
        required = (beam+hit_energy)*outgoing-(s+lepton**2-recoil**2)/2.
        np.testing.assert_allclose(required**2,total_p2*outgoing_p**2,rtol=3e-14)
    lab_cosine = (beam*outgoing-lepton**2-cutoff/2)/(beam_p*outgoing_p)
    qz = beam_p-outgoing_p*lab_cosine
    qt2 = outgoing_p**2*(1-lab_cosine**2)
    for c in energies[2:4]:
        needed = hit_energy*(beam-outgoing)+(hit_mass**2-recoil**2-cutoff)/2.-momentum*c*qz
        np.testing.assert_allclose(needed**2,momentum**2*(1-c*c)*qt2,rtol=4e-14)
    jacobian = np.asarray(jax.jacfwd(contacts)(cutoff))
    np.testing.assert_array_equal(jacobian[[0,1,4,5]],0.)
    assert np.all(jacobian[2:4]!=0.)
    for step in (1e-7,3e-8):
        fd = (contacts(cutoff+step)-contacts(cutoff-step))/(2*step)
        np.testing.assert_allclose(jacobian,fd,rtol=2e-8)


def test_z_expansion_q4_normalization_pole_is_rejected_at_an_exact_matrix_tie():
    from genie_diff_scanner.models.elastic_form_factors import z_coefficients, z_coordinate
    coefficients = jnp.array([.42])
    assert float(z_coordinate(0.,-16.,9.)) == -.25
    assert bool(jnp.all(jnp.isnan(z_coefficients(coefficients,1.,-16.,9.,q4_limit=True))))
    unconstrained = z_coefficients(coefficients,1.,-16.,9.,q4_limit=False)
    np.testing.assert_allclose(jnp.polyval(unconstrained[::-1],-.25),1.,rtol=3e-15)
    for t0 in (-16.1,-15.9):
        constrained = z_coefficients(coefficients,1.,t0,9.,q4_limit=True)
        assert bool(jnp.all(jnp.isfinite(constrained)))
        np.testing.assert_allclose(jnp.polyval(constrained[::-1],z_coordinate(0.,t0,9.)),1.,rtol=2e-12)


def test_ground_remnant_density_momentum_joins_solve_mass_shell_contacts():
    beam, outgoing, lepton, recoil = .18, .115, .000511, .93957
    nucleus, remnant, cutoff = 11.1748631, 10.2540193, .08
    omega = beam-outgoing
    lab_max = 2*(beam*outgoing-lepton**2+np.sqrt((beam**2-lepton**2)*(outgoing**2-lepton**2)))

    def joins(q2):
        return elastic_outgoing.ground_remnant_energy_density_momentum_joins(
            beam,outgoing,lepton,recoil,nucleus,remnant,q2)

    results = np.asarray(joins(cutoff))
    assert all(results>0.)
    for p,q2 in zip(results[:4],[cutoff,lab_max,cutoff,lab_max],strict=True):
        energy = nucleus-np.hypot(remnant,p)
        needed = energy*omega+(energy**2-p**2-recoil**2-q2)/2.
        np.testing.assert_allclose(needed**2,p*p*(omega**2+q2),rtol=3e-12)
    np.testing.assert_allclose(nucleus-np.hypot(remnant,results[-1])+omega,recoil,rtol=2e-15)
    derivative = jax.jacfwd(joins)(cutoff)
    np.testing.assert_array_equal(derivative[np.array([1,3,4])],0.)
    for step in (1e-7,3e-8):
        fd = (joins(cutoff+step)-joins(cutoff-step))/(2*step)
        np.testing.assert_allclose(derivative,fd,rtol=2e-8)


def test_on_shell_density_joins_recoil_sphere_and_pauli_cut():
    beam, outgoing, mass, floor = .8, .61, .939565, .02
    omega = beam-outgoing

    def joins(q2):
        return elastic_outgoing.on_shell_energy_density_momentum_joins(
            beam,outgoing,0.,mass,mass,q2)

    values=np.asarray(joins(floor))
    assert values[0]>0. and values[1]>0. and values[2]==0.
    for p,q2 in zip(values[:2],(floor,4*beam*outgoing),strict=True):
        lhs=np.hypot(mass,p)*omega-q2/2
        np.testing.assert_allclose(lhs*lhs,p*p*(omega*omega+q2),rtol=2e-14)
    derivative=jax.jacfwd(joins)(floor)
    for step in (1e-7,3e-8):
        np.testing.assert_allclose(derivative,(joins(floor+step)-joins(floor-step))/(2*step),rtol=2e-8)
    kf,p_ref=.23,.18
    edge=beam+np.hypot(mass,p_ref)-np.hypot(mass,kf)
    actual=elastic_outgoing.on_shell_pauli_momentum_join(beam,edge,mass,mass,kf)
    np.testing.assert_allclose(actual,p_ref,rtol=2e-14)
    assert beam+np.hypot(mass,actual*.99)-edge<np.hypot(mass,kf)
    assert beam+np.hypot(mass,actual*1.01)-edge>np.hypot(mass,kf)


def test_historical_tau_momentum_contact_matches_bound_invariant_threshold():
    beam, nucleus, remnant = 5.5, 52.0897769, 51.1614086
    species = nuclear_general.Target(56,26,True)
    profile = nuclear_elastic.Profile(species,16,'table',.939565413,1.77686,1e-4,1.16639e-5,
                                      cc_recoil_mass=.938272081)
    contacts = np.asarray(nuclear_qel_legacy.tau_momentum_joins(beam,nucleus,remnant,profile))
    occupied = contacts[(contacts>0.)&(contacts<.5)]
    assert len(occupied)==1
    p = occupied[0]
    energy = nucleus-np.hypot(remnant,p)
    invariant2 = energy**2-p**2+2*beam*(energy-p)
    np.testing.assert_allclose(invariant2,(profile.cc_recoil_mass+profile.lepton_mass)**2,rtol=2e-14)


def test_old_ls_sf2d_stale_weight_and_missing_target_reset():
    from genie_diff_scanner.models import nuclear_sampler_history, nuclear_spectral

    source=nuclear_map.Selection(nuclear_map.Algorithm('genie::SpectralFunc','Default'),'IntegralNuclearModel')
    species=nuclear_general.Target(12,6,True)
    child=nuclear_map.resolve_child(source,{'FermiMomentumTable':'Default'},species)
    assets=nuclear_spectral.Grid(jnp.array([.04,.041,.44]),jnp.array([.02,.022,.22]),
        jnp.array([[1.,0.,0.],[0.,0.,0.],[0.,0.,0.]]),jnp.ones((2,2),dtype=bool))
    forms=qel_form_factors.nuclear_cc_provider(qel_form_factors.Provider('LwlynSmithCC','Galster','Dipole'))
    params={'CabibboAngle':.227,'QEL-CC-XSecScale':1.,'form_factors':{'elastic':{'EL-Mv':.84,
        'Galster-Gen-p':5.6,'AnomMagnMoment-P':2.793,'AnomMagnMoment-N':-1.913},
        'axial':{'QEL-FA0':-1.267,'QEL-Ma':1.03}}}
    profile=nuclear_elastic.Profile(species,14,'table',.939565413,.1056583745,.0001,
                                    1.16639e-5,cc_recoil_mass=.938272081)
    ma,mr,beam=11.1748631,10.2540193,1.2
    state=nuclear_elastic.from_lab(beam,(0.,0.,0.,.939565413),0.,lepton_mass=0.)
    prior=jnp.asarray([.13,-.08,.21])
    prior_energy=ma-jnp.hypot(mr,jnp.linalg.norm(prior))
    prior_state=nuclear_elastic.from_lab(beam,jnp.r_[prior,prior_energy],0.,lepton_mass=0.)
    factors={'form_factors':forms,'fermi_momentum':.23,'final_fermi_momentum':.22}
    rule=gauss_legendre(12)
    options={'nucleus_mass':ma,'remnant_mass':mr,'vertex_r0':1.2,'vertex_method':'uniform_volume',
             'momentum_average':True,'integral_model_is_lfg':False,'cutoff_energy':2.,
             'radius_order':2,'momentum_order':2,'direction_order':4,'q2_order':12,**factors}
    success=nuclear_qel_legacy.old_owner_total(params,state,profile,child,assets=assets,**options)
    combined=nuclear_qel_legacy.old_owner_total(params,state,profile,child,assets=assets,
                                                spectral_prior_momentum=prior,**options)
    acceptance=float(nuclear_sampler_history.sf2d_proposal_acceptance(assets).probability)
    failure=(1.-acceptance)**1001
    stale=sum(failure**draw for draw in range(1,2001))/2000
    assert .01<stale<.9
    previous=nuclear_elastic.integral(params,prior_state,profile,rule,**factors)
    np.testing.assert_allclose(combined.value,(1.-stale)*success.value+stale*previous.value,rtol=2e-12)

    absent=nuclear_general.Target(40,18,True)
    reset=nuclear_map.resolve_child(source,{'FermiMomentumTable':'Default'},absent)
    reset_profile=replace(profile,target=absent)
    prediction=nuclear_qel_legacy.old_owner_total(params,state,reset_profile,reset,
        spectral_prior_momentum=jnp.array([0.,0.,5.]),**options)
    zero_hit=nuclear_elastic.from_lab(beam,(0.,0.,0.,ma-mr),0.,lepton_mass=0.)
    expected=nuclear_elastic.integral(params,zero_hit,reset_profile,rule,**factors)
    assert prediction.value_status==Status.OK
    np.testing.assert_allclose(prediction.value,expected.value,rtol=2e-13)


@pytest.mark.parametrize('name,registry',[('genie::SpectralFunc',{'FermiMomentumTable':'Default'}),
    ('genie::SpectralFunc1d',{'FermiMomentumTable':'Default','UseRFGRemovalE':True,
        'UseRFGMomentumCutoff':True,'RFG-MomentumCutOff':.005,'RFG-NucRemovalE@Pdg=1000180400':.21})])
def test_generated_spectral_missing_target_uses_zero_momentum_and_removal(name,registry):
    from genie_diff_scanner.models import nuclear_elastic_fold as fold

    species=nuclear_general.Target(40,18,True)
    source=nuclear_map.Selection(nuclear_map.Algorithm(name,'Default'),'NuclearModel')
    child=nuclear_map.resolve_child(source,registry,species)
    assert child.flags['native_missing_target_reset']
    mass,ma,mr=.9395654,37.215,36.31
    profile=nuclear_elastic.Profile(species,14,'none',mass,0.,.0001,1.16639e-5,assume_free=True)
    params={'EL-Axial-Eta':.12,'QEL-Ma':1.02,'QEL-Mv':.84,'QEL-FA0':-1.267,
            'AnomMagnMoment-P':2.793,'AnomMagnMoment-N':-1.913,'WeinbergAngle':.5016}
    medium=fold.Medium(ma,mr,.9382721,1.8756129)
    for on_shell,dependent,energy in ((False,False,ma-mr),(True,False,mass),(False,True,mass)):
        response=fold.expectation(params,1.4,profile,child,medium,
            rule=fold.Rule(2,2,2,16,2),vertex_r0=1.4,method='uniform_volume',
            keep_on_shell=on_shell,momentum_dependent=dependent)
        hit=nuclear_elastic.from_lab(1.4,(0.,0.,0.,energy),0.,lepton_mass=0.)
        expected=nuclear_elastic.integral(params,hit,profile,gauss_legendre(16))
        assert response.value_status[0]==Status.OK
        np.testing.assert_allclose(response.values[0],expected.value,rtol=3e-13)


def test_generated_sf1d_one_call_history_preserves_prior_removal_and_direction():
    from genie_diff_scanner.models import nuclear_spectral1d_sampler as sampler
    from test_nuclear_spectral1d import synthetic

    species=nuclear_general.Target(12,6,True)
    selection=nuclear_map.Selection(nuclear_map.Algorithm('genie::SpectralFunc1d','Default'),'NuclearModel')
    child=nuclear_map.resolve_child(selection,{'FermiMomentumTable':'Default','UseRFGRemovalE':True,
        'UseRFGMomentumCutoff':True,'RFG-MomentumCutOff':.005,'RFG-NucRemovalE@Pdg=1000060120':.02},species)
    mass,ma,mr=.9395654,11.1748631,10.2540193
    beam,prior=1.4,jnp.array([.12,-.08,.22,.036])
    profile=nuclear_elastic.Profile(species,14,'none',mass,0.,.0001,1.16639e-5,assume_free=True)
    params={'EL-Axial-Eta':.12,'QEL-Ma':1.02,'QEL-Mv':.84,'QEL-FA0':-1.267,
            'AnomMagnMoment-P':2.793,'AnomMagnMoment-N':-1.913,'WeinbergAngle':.5016}
    medium=nuclear_elastic_fold.Medium(ma,mr,.9382721,1.8756129)
    options={'assets':sampler.prepare(synthetic()),'rule':nuclear_elastic_fold.Rule(2,2,2,16,2),
             'vertex_r0':1.4,'method':'uniform_volume','momentum_dependent':True}
    out=nuclear_elastic_fold.expectation(params,beam,profile,child,medium,spectral_prior=prior,**options)
    energy=mass-prior[3]-jnp.dot(prior[:3],prior[:3])/(2*(ma-mass))
    hit=nuclear_elastic.from_lab(beam,jnp.r_[prior[:3],energy],0.,lepton_mass=0.)
    fixed=nuclear_elastic.integral(params,hit,profile,gauss_legendre(16))
    assert out.value_status[0]==Status.OK
    np.testing.assert_allclose(out.values[0],fixed.value,rtol=3e-13)
    conditional=nuclear_elastic_fold.expectation(params,beam,profile,child,medium,**options)
    assert conditional.value_status[0]==Status.INVALID_INPUT

    allowed=replace(child,parameters=child.parameters._replace(cutoff=1000.))
    # With the on-shell binding this isolates stale-vector mixing from the
    # removal coordinate and from the accepted support certificate.
    options.update(momentum_dependent=False,keep_on_shell=True)
    conditional=nuclear_elastic_fold.expectation(params,beam,profile,allowed,medium,**options)

    def rate(axial_mass):
        return nuclear_elastic_fold.expectation({**params,'QEL-Ma':axial_mass},beam,profile,
            allowed,medium,spectral_prior=prior,**options).values[0]

    probability=sampler.proposal_acceptance(options['assets'],allowed.parameters,allowed.spec).probability
    stale=(1.-probability)**1001
    energy=jnp.hypot(mass,jnp.linalg.norm(prior[:3]))
    hit=nuclear_elastic.from_lab(beam,jnp.r_[prior[:3],energy],0.,lepton_mass=0.)
    previous=nuclear_elastic.integral(params,hit,profile,gauss_legendre(16))
    np.testing.assert_allclose(rate(params['QEL-Ma']),
        stale*previous.value+(1.-stale)*conditional.values[0],rtol=3e-13)
    jacobian=jax.jacfwd(rate)(params['QEL-Ma'])
    np.testing.assert_allclose(jax.jacrev(rate)(params['QEL-Ma']),jacobian,rtol=2e-12)


def test_held_ahrens_live_cell_routes_to_suppression_only(tmp_path):
    table=tmp_path/'fermi.xml'
    table.write_text('<fermi_momentum_const><kf_table name="Default">'
        '<kf nucleus_pdgc="1000060120"><p>.22</p><n>.23</n></kf></kf_table></fermi_momentum_const>')
    key='FermiMomentumTable::Default::n@Pdg=1000060120'
    rate={'WeinbergAngle':.5,'EL-Axial-Eta':.12,'QEL-FA0':-1.267,'QEL-Ma':1.0,
          'QEL-Mv':.84,'AnomMagnMoment-P':2.793,'AnomMagnMoment-N':-1.913}
    constants={'pdg_mass':.939565413,'lepton_mass':0.,'q2_min':.0001,'hbarc':.1973269804,'gf':1.16639e-5}
    selectors={'state_representation':'hit_four_vector','NuclearSuppression':'table',
               'assume_free_nucleon':False,'XSec-Integrator':'genie::QELXSec/Default'}
    spec={'schema_version':1,'algorithm':'genie::AhrensNCELPXSec','configuration':'Default',
          'reference_profile':'held Default Fermi cell','assets':[{'path':table.name,
          'sha256':hashlib.sha256(table.read_bytes()).hexdigest()}],'constants':constants}
    interaction=Interaction(14,Current.NC,Target(1000060120,12,6),'QEL',2112)
    point=[[.9,0.,0.,0.,constants['pdg_mass'],.3,.035]]
    fixed=compile_model({**spec,'parameters':rate,'selectors':selectors},interaction=interaction,
        observable='dSigma_dQ2',asset_root=tmp_path,free_parameters=())
    parameters={**rate,key:.23}
    live=compile_model({**spec,'parameters':parameters,
        'selectors':{**selectors,'FermiMomentumTableCoordinate':key}},interaction=interaction,
        observable='dSigma_dQ2',asset_root=tmp_path,free_parameters=(key,))
    np.testing.assert_allclose(live.evaluate(parameters,point).total,fixed.evaluate(rate,point).total,rtol=1e-14)
    assert float(live.jacobian(parameters,point)[0,0]) != 0.

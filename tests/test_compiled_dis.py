"""Compiled DIS structure, raw status and operator contracts."""
import copy
from dataclasses import replace
import json
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from genie_diff_scanner.core.contracts import Current, Interaction, Status, Target
from genie_diff_scanner.core.dis import compile_dis
from genie_diff_scanner.models.dis_projection import from_xy

jax.config.update('jax_enable_x64', True)
ROOT = Path(__file__).resolve().parents[1]
CARBON = Target(1000060120, 12, 6)
GRV = os.environ.get('GENIE_DIFF_SCANNER_TEST_GRV98')
DIRECT = 'dSigma_dxdy'
OUTGOING = 'd2Sigma_dEprime_dcostheta'


def fixture(name='dis-qpm.json'):
    return json.loads((ROOT/'config'/name).read_text())


def binding(current=Current.CC, *, charm=False):
    return Interaction(11 if current == Current.EM else 14, current, CARBON, 'DIS', 2212,
                       'charm' if charm else None)


def compile_fixture(spec, *, interaction=None, observable=DIRECT, free_parameters=None):
    if GRV is None:
        pytest.skip('Set GENIE_DIFF_SCANNER_TEST_GRV98 to the explicit hash-locked GRV98 asset')
    spec = copy.deepcopy(spec)
    spec['assets']['grv98_lo']['path'] = GRV
    return compile_dis(spec, interaction=interaction or binding(), observable=observable,
                       free_parameters=free_parameters)


def test_manifest_rejects_unbound_alias_totals_and_inactive_selection():
    spec = fixture('dis-qpm-shared-bypdf.json')
    with pytest.raises(NotImplementedError):
        compile_dis(spec, interaction=binding(), observable='total')
    spec['aliases'] = {}
    with pytest.raises(ValueError, match='aliases'):
        compile_dis(spec, interaction=binding(), observable=DIRECT)
    spec = fixture()
    with pytest.raises(ValueError, match='structurally active'):
        compile_dis(spec, interaction=binding(), observable=DIRECT, free_parameters=['xsec:DIS-NC-XSecScale'])
    spec['selectors']['assume_free_nucleon'] = 1
    with pytest.raises(ValueError, match='discrete'):
        compile_dis(spec, interaction=binding(), observable=DIRECT)


@pytest.mark.parametrize('observable', (DIRECT, OUTGOING))
@pytest.mark.parametrize('manifest,quark,charm', (
    ('dis-qpm.json', [4, True], False),
    ('dis-charm-grv.json', [3, True], True),
))
def test_explicit_hit_quark_profiles_have_named_checked_coordinates(observable, manifest, quark, charm):
    spec = fixture(manifest)
    spec['selectors']['hit_quark'] = quark
    model = compile_fixture(spec, interaction=binding(charm=charm), observable=observable)
    assert model.observable == observable
    spec['selectors']['hit_quark'] = [quark[0], 1]
    with pytest.raises(ValueError, match='quark/sea'):
        compile_dis(spec, interaction=binding(charm=charm), observable=observable)


def test_alias_single_coordinate_and_selected_operators():
    spec = fixture('dis-qpm-shared-bypdf.json')
    key = 'pdf:BY-X0'
    full = compile_fixture(spec)
    selected = compile_fixture(spec, free_parameters=[key])
    p, points = spec['parameters'], [[10.,.21,.53], [100.,.063,.65]]
    assert ('pdf','BY-X0',key) in full.consumer_bindings
    assert ('charm_pdf','BY-X0',key) in full.consumer_bindings
    assert 'charm_pdf:BY-X0' not in full.parameter_names
    jac = full.jacobian(p,points)
    col = full.free_parameters.index(key)
    np.testing.assert_allclose(selected.jacobian(p,points)[:,0],jac[:,col],rtol=1e-12)
    direction = jnp.ones((1,))
    cotangent = jnp.asarray([.4,-.7])
    _, push = selected.jvp(p,points,direction)
    _, pull = selected.vjp(p,points,cotangent)
    np.testing.assert_allclose(push, jac[:,col],rtol=1e-12)
    np.testing.assert_allclose(pull, [cotangent@jac[:,col]],rtol=1e-12)
    reselected = replace(selected, free_parameters=('xsec:DIS-NC-XSecScale',))
    for operation, args in ((reselected.jacobian, ()),
                            (reselected.jvp, (direction,)), (reselected.vjp, (cotangent,))):
        with pytest.raises(ValueError, match='structurally active'):
            operation(p, points, *args)


def test_exact_final_clamp_tie_is_not_a_physical_zero_derivative():
    spec = fixture()
    spec['stationary_kinematics'].update(lepton_mass=.0005109989461,incident_mass=.0005109989461)
    model = compile_fixture(spec, interaction=binding(Current.EM))
    assert model.requires_checked_composition
    p, point = spec['parameters'], [[10.,.21,.53]]
    assert model.evaluate(p,point).value_status[0,0] == Status.OK
    tie = {**p,'xsec:DIS-EM-XSecScale':0.}
    status = model.evaluate(tie,point)
    assert status.values[0,0] == 0 and status.value_status[0,0] == Status.PHYSICAL_ZERO
    assert status.gradient_status[0,0] == Status.UNDEFINED_DERIVATIVE
    with pytest.raises(ValueError,match='Derivative unavailable'):
        model.jacobian(tie,point)
    negative = {**p,'xsec:DIS-EM-XSecScale':-1.}
    result = model.evaluate(negative,point)
    assert result.value_status[0,0] == result.gradient_status[0,0] == Status.PHYSICAL_ZERO
    np.testing.assert_array_equal(model.jacobian(negative,point),0.)


def test_exact_pre_clamp_and_inactive_channel_status():
    spec = fixture()
    model = compile_fixture(spec)
    p = {k:(0. if ':CKM-' in k else v) for k,v in spec['parameters'].items()}
    status = model.evaluate(p,[[10.,.21,.53]])
    assert status.value_status[0,0] == Status.PHYSICAL_ZERO
    assert status.gradient_status[0,0] == Status.UNDEFINED_DERIVATIVE
    charm = fixture('dis-charm-grv.json')
    charm['stationary_kinematics'].update(lepton_mass=0.,incident_mass=0.)
    neutral = compile_fixture(charm, interaction=binding(Current.NC,charm=True))
    p = charm['parameters']
    result = neutral.evaluate(p,[[10.,.21,.53]])
    assert result.value_status[0,0] == result.gradient_status[0,0] == Status.PHYSICAL_ZERO
    assert neutral.free_parameters == ()


def test_outgoing_status_precedence_and_map():
    spec = fixture()
    model = compile_fixture(spec,observable=OUTGOING)
    p = spec['parameters']
    mass=spec['stationary_kinematics']['hit_mass']
    ml=spec['stationary_kinematics']['lepton_mass']
    ep,c = map(float,from_xy(10.,.21,.53,mass=mass,lepton_mass=ml,incident_mass=0.))
    result = model.raw_prediction(p,[[10.,ep,c],[10.,ml,0.],[10.,11.,0.],[10.,ep,1.01]])
    assert model.measure.units == 'GeV^-3'
    np.testing.assert_array_equal(result.value_status[0],[Status.OK,Status.INVALID_INPUT,
                                                           Status.PHYSICAL_ZERO,Status.INVALID_INPUT])
    assert result.gradient_status[0,2] == Status.PHYSICAL_ZERO
    invalid = {**p,'structure:PDF-Q2min':-1.}
    assert model.evaluate(invalid,[[10.,11.,0.]]).value_status[0,0] == Status.INVALID_INPUT


def test_support_edge_and_assume_free_consumer_activity():
    spec = fixture()
    spec['stationary_kinematics']['hit_mass'] = 1.
    spec['phase_space']['weak_q2_min'] = 1.
    spec['selectors']['assume_free_nucleon'] = True
    spec['selectors']['Charm-Prod-Off'] = True
    model = compile_fixture(spec)
    assert model.measure.normalization == 'per_nucleon'
    assert 'xsec:DIS-CC-XSecScale' not in model.free_parameters
    assert 'charm:Charm-Mass' not in model.free_parameters
    assert 'structure:Charm-Mass' not in model.free_parameters
    p = spec['parameters']
    actual = model.evaluate(p,[[8.,.125,.5],[8.,.12,.5],[8.,.13,.5]])
    np.testing.assert_array_equal(actual.value_status[0],[Status.OK,Status.PHYSICAL_ZERO,Status.OK])
    np.testing.assert_array_equal(actual.gradient_status[0],[Status.UNDEFINED_DERIVATIVE,
                                                              Status.PHYSICAL_ZERO,Status.OK])

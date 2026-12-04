"""Check real standalone value/derivative failures at the common entry point."""
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from genie_diff_scanner.core import Current, Interaction, Status, Target, compile_model, compile_sum, load_model_manifest
from genie_diff_scanner.models import free_weak


ROOT = Path(__file__).resolve().parents[1]
PROTON = Target(2212, 1, 1, 'nucleon')
CARBON = Target(1000060120, 12, 6)
ELASTIC = Interaction(11, Current.EM, PROTON, 'QEL', 2212)


@pytest.fixture(autouse=True)
def x64():
    with jax.enable_x64():
        yield


def _evtlib():
    return dict(schema_version=1, algorithm='genie::evtlib::EvtLibPXSec', configuration='Default',
                reference_profile='Synthetic ROOT6.40 EvtLib graph export', parameters={},
                assets=[{'path': 'audit/full-port-execution-2026-10-31/event-library/assets-v1/portable-graphs.json',
                         'sha256': '4ab1560b8e04c38da29d3aff2cb9604cbd25b52da1636a52975042cbbaf7edbf'}],
                constants={'graph_unit_GeV_minus2': 1e-38/(1.973269804e-14)**2})


def _ahrens():
    return dict(schema_version=1, algorithm='genie::AhrensNCELPXSec', configuration='Default',
                reference_profile='G21_11a_00_000/AhrensNCELPXSec stationary free p/n', assets=[],
                parameters=dict(zip(free_weak.AHRENS_KEYS, (.501716712132, .12, -1.267, .99, .84, 2.793, -1.913042))),
                constants={'proton_mass_GeV': free_weak.PROTON_MASS, 'neutron_mass_GeV': free_weak.NEUTRON_MASS,
                           'fermi_constant_GeV_minus2': free_weak.FERMI_CONSTANT, 'q2_min_GeV2': free_weak.NATIVE_Q2_MIN})


def _norm():
    return dict(schema_version=1, algorithm='genie::NormXSec', configuration='Default',
                reference_profile='NormXSec normalization channel', parameters={'NormScale': 1.3}, assets=[])


def test_rosenbluth_live_cut_total_derivative_matches_the_boundary_density():
    original = load_model_manifest(ROOT/'config/free-elastic-bba07.json')
    p = {**original['parameters'], 'EM-Q2-min': .02}
    spec = {**original, 'parameters': p,
            'parameter_consumers': {**original['parameter_consumers'], 'EM-Q2-min': 'genie::KPhaseSpace'}}
    total = compile_model(spec, interaction=ELASTIC, observable='support_split_total', free_parameters=['EM-Q2-min'])
    density = compile_model(spec, interaction=ELASTIC, observable='dSigma_dQ2', free_parameters=['EM-Q2-min'])
    fixed = compile_model(spec, interaction=ELASTIC, observable='dSigma_dQ2', free_parameters=['QEL-EM-XSecScale'])
    energies = [[.8], [1.5]]
    ties = [[row[0], p['EM-Q2-min']] for row in energies]
    value = density.evaluate(p, ties)
    assert np.all(value.gradient_status == Status.UNDEFINED_DERIVATIVE)
    assert np.all(fixed.evaluate(p, ties).gradient_status == Status.OK)
    for op, args in [(density.jacobian, ()), (density.jvp, ([1.],)), (density.vjp, ([1., 1.],))]:
        with pytest.raises(ValueError, match='required component'):
            op(p, ties, *args)
    jac = total.jacobian(p, energies)
    _, tangent = total.jvp(p, energies, [.6])
    _, pull = total.vjp(p, energies, [.1, .9])
    np.testing.assert_allclose(jac[:, 0], -value.total, rtol=2e-7)
    np.testing.assert_allclose(tangent, jac[:, 0] * .6, rtol=2e-12)
    np.testing.assert_allclose(pull, jnp.asarray([.1, .9]) @ jac, rtol=2e-12)


def test_ahrens_active_consumer_and_full_selected_empty():
    spec = _ahrens()
    interaction = Interaction(-14, Current.NC, PROTON, 'QEL', 2212)
    p = spec['parameters']
    x = [[2., .25], [.9, .1]]
    full = compile_model(spec, interaction=interaction, observable='dSigma_dQ2')
    selected = compile_model(spec, interaction=interaction, observable='dSigma_dQ2', free_parameters=['EL-Axial-Eta'])
    empty = compile_model(spec, interaction=interaction, observable='dSigma_dQ2', free_parameters=())
    assert {row.consumer for row in full.parameter_registry} == {'genie::AhrensNCELPXSec/Default'}
    jac = full.jacobian(p, x)
    np.testing.assert_allclose(selected.jacobian(p, x)[:, 0], jac[:, full.free_parameters.index('EL-Axial-Eta')], rtol=1e-13)
    assert empty.jacobian(p, x).shape == (2, 0)
    np.testing.assert_array_equal(empty.jvp(p, x, [])[1], [0, 0])
    assert empty.vjp(p, x, [1., .5])[1].shape == (0,)
    bad = {**p, 'QEL-Ma': 0.}
    for op, args in [(empty.jacobian, ()), (empty.jvp, ([],)), (empty.vjp, ([1., 1.],))]:
        with pytest.raises(ValueError, match='required component'):
            op(bad, x, *args)


def test_event_library_required_missing_graph_and_empty_operators():
    interaction = Interaction(12, Current.CC, CARBON, 'DIS')
    model = compile_model(_evtlib(), interaction=interaction, observable='total', asset_root=ROOT)
    energies = [[.35], [1.], [5.5]]
    result = model.evaluate({}, energies)
    assert np.all(result.total > 0)
    assert model.jacobian({}, energies).shape == (3, 0)
    np.testing.assert_array_equal(model.jvp({}, energies, [])[0], result.total)
    assert model.vjp({}, energies, [0., 1., 2.])[1].shape == (0,)
    oxygen = Target(1000080160, 16, 8)
    interaction = Interaction(12, Current.CC, oxygen, 'DIS')
    missing = compile_model(_evtlib(), interaction=interaction, observable='total', asset_root=ROOT)
    norm = compile_model(_norm(), interaction=interaction, observable='total')
    combined = compile_sum({'library': missing, 'normalization': norm},
                           required_components=['library', 'normalization'], free_parameters=())
    actual = combined.evaluate({('normalization', 'NormScale'): 1.3}, energies)
    assert np.all(actual.value_status[0] == Status.MISSING_ASSET)
    assert np.all(actual.value_status[1] == Status.OK)
    assert np.isnan(actual.total).all()
    for op, args in [(combined.jacobian, ()), (combined.jvp, ([],)), (combined.vjp, ([1., 1., 1.],))]:
        with pytest.raises(ValueError, match='required component'):
            op({('normalization', 'NormScale'): 1.3}, energies, *args)


def test_norm_retains_native_nuclear_A_and_constant_operator():
    p = _norm()['parameters']
    for target, native_a in [(CARBON, 12), (PROTON, 0), (Target(1000010010, 1, 1), 1)]:
        interaction = Interaction(14, Current.CC, target, 'Normalization')
        model = compile_model(_norm(), interaction=interaction, observable='total')
        points = [[.1], [2.]]
        np.testing.assert_allclose(model.evaluate(p, points).total, native_a * p['NormScale'] * 1e-11, rtol=1e-14)
        np.testing.assert_allclose(model.jacobian(p, points), native_a * 1e-11, rtol=1e-14)

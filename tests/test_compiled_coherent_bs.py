"""Common non-FM Berger–Sehgal manifest, status and operator contracts."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path

import jax
jax.config.update('jax_enable_x64', True)
import numpy as np
import pytest

from genie_diff_scanner.core.compiled import compile_model
from genie_diff_scanner.core.coherent_bs import CAP, CoherentBSNumerics, POINT_OBSERVABLE, TOTAL_OBSERVABLE
from genie_diff_scanner.core.composition import compile_sum
from genie_diff_scanner.core.checked_composition import CheckedCompiledSum
from genie_diff_scanner.core.contracts import Current, Interaction, Status, Target, load_model_manifest

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / 'config/coherent-bs-carbon.json'
SPEC = json.loads(PATH.read_text())
C12 = Target(1000060120, 12, 6)


def interaction(current=Current.CC, target=C12, probe=14):
    return Interaction(probe, current, target, 'COH')


def compile(observable=POINT_OBSERVABLE, current=Current.CC, **options):
    return compile_model(load_model_manifest(PATH), interaction=interaction(current),
                         observable=observable, **options)


def defaults(model):
    return {key: SPEC['parameters'][key] for key in model.parameter_names}


def test_density_raw_and_checked_statuses_and_selected_operators():
    model = compile(free_parameters=('COH-Ma', 'COH-Ro'))
    p = defaults(model)
    assert CAP not in p and model.measure.coordinates == ('Q2', 'y')
    assert model.measure.units == 'GeV^-4' and model.measure.normalization == 'per_nucleus'
    # The first point is in the carbon table response, so Ro is locally inactive.
    points = [[1., .02, .3], [5., .2, .4], [.01, .02, .3], [-1., .02, .3]]
    raw = model.raw_prediction(p, points)
    checked = model.evaluate(p, points)
    np.testing.assert_array_equal(checked.value_status, [[0, 0, 1, 2]])
    np.testing.assert_array_equal(checked.gradient_status, [[0, 0, 1, 2]])
    np.testing.assert_array_equal(raw.gradient_status, [[7, 7, 7, 2]])
    assert np.all(np.isnan(raw.errors)) and np.all(np.isnan(checked.errors))
    jac = model.jacobian(p, points[:3])
    assert jac[0, 1] == 0 and jac[1, 1] != 0
    np.testing.assert_array_equal(jac[2], [0., 0.])
    direction, cotangent = np.array([.2, -.3]), np.array([.2, -.5, .7])
    np.testing.assert_allclose(model.jvp(p, points[:3], direction)[1], jac @ direction, rtol=2e-12)
    np.testing.assert_allclose(model.vjp(p, points[:3], cotangent)[1], jac.T @ cotangent, rtol=2e-12)
    with pytest.raises(ValueError, match='Derivative unavailable'):
        model.jacobian(p, points)


def test_nc_configured_cabibbo_is_inactive_and_empty_selection_works():
    model = compile(current=Current.NC, free_parameters=())
    p = defaults(model)
    assert model.inactive_parameters == ('CabibboAngle',) and 'CabibboAngle' in p
    x = [[3., .1, .4]]
    np.testing.assert_array_equal(model.evaluate(p, x).total,
                                  model.evaluate(dict(p, CabibboAngle=2.3), x).total)
    assert model.jacobian(p, x).shape == (1, 0)
    np.testing.assert_array_equal(model.jvp(p, x, [])[1], [0.])
    assert model.vjp(p, x, [1.])[1].shape == (0,)
    with pytest.raises(ValueError, match='active'):
        compile(current=Current.NC, free_parameters=('CabibboAngle',))


def test_manifest_profile_and_missing_asset_fail_closed(tmp_path):
    def attempt(spec, i=interaction(), obs=POINT_OBSERVABLE, **options):
        return compile_model(spec, interaction=i, observable=obs, **options)

    for key, value in (('COH-UseRSPionXSec', 1), ('XSec-Integrator', 'unsupported')):
        wrong = deepcopy(SPEC)
        wrong['selectors'][key] = value
        with pytest.raises(NotImplementedError):
            attempt(wrong)
    wrong = deepcopy(SPEC)
    wrong['constants']['target_masses_GeV']['1000060120'] += .1
    with pytest.raises(NotImplementedError):
        attempt(wrong)
    wrong = deepcopy(SPEC)
    wrong['assets'][0]['path'] = str(tmp_path/'absent.json')
    with pytest.raises(FileNotFoundError):
        attempt(wrong)
    impostor = tmp_path/'impostor.json'
    impostor.write_text('{}')
    wrong['assets'][0]['path'] = str(impostor)
    with pytest.raises(ValueError, match='hash'):
        attempt(wrong)
    with pytest.raises(NotImplementedError):
        attempt(SPEC, interaction(target=Target(1000180400, 40, 18)), TOTAL_OBSERVABLE)
    with pytest.raises(ValueError, match='no hit species'):
        attempt(SPEC, replace(interaction(), hit_pdg=2212))
    with pytest.raises(ValueError, match='active'):
        compile(free_parameters=(CAP,))


def test_total_uses_accepted_pair_and_refinement_failure_is_visible():
    model = compile(TOTAL_OBSERVABLE, numerics=CoherentBSNumerics(
        order=2, fine_order=3, relative_tolerance=1e-13, absolute_tolerance=1e-35))
    p = defaults(model)
    assert model.parameter_names[-1] == CAP and model.measure.kind == 'total'
    raw = model.raw_prediction(p, [[3.]])
    checked = model.evaluate(p, [[3.]])
    assert raw.value_status[0, 0] == Status.OK and raw.gradient_status[0, 0] == Status.UNQUALIFIED
    assert checked.value_status[0, 0] == Status.NONCONVERGED and np.isnan(checked.total[0])
    assert np.isfinite(checked.errors[0, 0])
    with pytest.raises(ValueError, match='Derivative unavailable'):
        model.jacobian(p, [[3.]])
    sums = compile_sum({'coh': model}, required_components=('coh',))
    assert isinstance(sums, CheckedCompiledSum)
    bound = {('coh', key): v for key,v in p.items()}
    np.testing.assert_array_equal(sums.evaluate(bound, [[3.]]).value_status, checked.value_status)
    standard = compile(TOTAL_OBSERVABLE)
    assert (standard.numerics.order, standard.numerics.fine_order) == (12, 20)
    lower_nu = SPEC['constants']['point']['pion_mass'] + 3.*SPEC['constants']['point']['epsilon']
    colliding_cap = 4.*3.**2 - 4.*3.*lower_nu
    assert not standard.cap_domain_kernel(dict(p, **{CAP: colliding_cap}), np.array([[3.]]))[0]
    assert standard.cap_domain_kernel(p, np.array([[3.]]))[0]

"""Bounded checked HEDIS adapter contract tests."""
import json
from pathlib import Path

import jax
import numpy as np
import pytest

from genie_diff_scanner.core import Current, Interaction, Status, Target, compile_model
from genie_diff_scanner.core.hedis import BIN, DENSITY, channel_name

jax.config.update('jax_enable_x64', True)
ROOT = Path(__file__).resolve().parents[1]


def recipe(label):
    return json.loads((ROOT / 'config' / f'hedis-{label}.json').read_text())


def interaction(spec):
    binding, q = spec['interaction'], spec['quark']
    pdg = binding['target']
    return Interaction(binding['probe'], Current(binding['current']),
                       Target(pdg, pdg//10 % 1000, pdg//10000 % 1000),
                       'DIS', binding['hit'], channel_name(q['initial'], q['sea'], q['final']))


def test_manifest_rejects_unsealed_schemes_and_inactive_selection():
    spec = recipe('lo-density-cc')
    typed = interaction(spec)
    with pytest.raises(NotImplementedError, match='declared'):
        compile_model(spec, interaction=typed, observable='total')
    with pytest.raises(NotImplementedError, match='massless'):
        compile_model({**spec, 'profile': 'FONLL'}, interaction=typed, observable=DENSITY)
    with pytest.raises(ValueError, match='seventeen-control'):
        compile_model({**spec, 'parameters': {}}, interaction=typed, observable=DENSITY)
    with pytest.raises(ValueError, match='structurally active'):
        compile_model(spec, interaction=typed, observable=DENSITY, free_parameters=['Mcb'])
    changed = {**spec, 'assets': {**spec['assets'], 'member': 1}}
    with pytest.raises(ValueError, match='PDF identity'):
        compile_model(changed, interaction=typed, observable=DENSITY)


def test_density_invalid_zero_off_anchor_and_rho_status():
    spec = recipe('lo-density-nc')
    if not (ROOT / spec['assets']['member_path']).is_file():
        pytest.skip('Explicit pinned HEDIS PDF assets required')
    model = compile_model(spec, interaction=interaction(spec), observable=DENSITY)
    anchor = spec['anchors'][0]
    p = spec['parameters']
    rows = [anchor, [anchor[0], -.1, 200.], [anchor[0], .1, .01], [anchor[0], .11, 200.]]
    value = model.evaluate(p, rows)
    np.testing.assert_array_equal(value.value_status[0], [Status.OK, Status.INVALID_INPUT,
                                                        Status.PHYSICAL_ZERO, Status.UNQUALIFIED])
    assert np.isfinite(value.values[0, 3]) and np.isnan(value.total[3])
    assert model.raw_prediction(p, [anchor]).gradient_status[0, 0] == Status.UNQUALIFIED
    assert model.evaluate({**p, 'Rho': 0.}, [anchor]).gradient_status[0, 0] == Status.UNDEFINED_DERIVATIVE
    with pytest.raises(ValueError, match='Derivative unavailable'):
        model.jacobian(p, rows[-1:])


def test_bin_thin_unsupported_and_malformed_precedence():
    spec = recipe('lo-bin-cc')
    if not (ROOT / spec['assets']['member_path']).is_file():
        pytest.skip('Explicit pinned HEDIS PDF assets required')
    model = compile_model(spec, interaction=interaction(spec), observable=BIN)
    p = spec['parameters']
    rows = [[10000., 1.8, 1.9, 20., 400.], [10000., 1.8, 2., 20., 400.],
            [10000., 1.8, 6., 20., 1e6], [10000., 6., 1.8, 20., 400.]]
    raw = model.raw_prediction(p, rows)
    np.testing.assert_array_equal(raw.value_status[0], [Status.PHYSICAL_ZERO, Status.PHYSICAL_ZERO,
                                                      Status.UNSUPPORTED, Status.INVALID_INPUT])
    assert raw.gradient_status[0, 1] == Status.UNDEFINED_DERIVATIVE
    invalid = model.raw_prediction({**p, 'Q2Grid-Min': -1.}, rows[:1])
    assert invalid.value_status[0, 0] == Status.INVALID_INPUT


def test_followup_manifest_and_both_bin_edge_ties():
    spec = recipe('lo-bin-cc')
    typed = interaction(spec)
    with pytest.raises(ValueError, match='version-1'):
        compile_model({**spec, 'schema_version': True}, interaction=typed, observable=BIN)
    if not (ROOT / spec['assets']['member_path']).is_file():
        pytest.skip('Explicit pinned HEDIS PDF assets required')
    model = compile_model(spec, interaction=typed, observable=BIN)
    p = spec['parameters']
    raw = model.raw_prediction(p, [[10000., 2., 6., 20., 400.], [10000., 1.8, 2., 20., 400.]])
    np.testing.assert_array_equal(raw.gradient_status[0], [Status.UNDEFINED_DERIVATIVE]*2)
    assert raw.value_status[0, 0] == Status.UNQUALIFIED and raw.value_status[0, 1] == Status.PHYSICAL_ZERO


def test_followup_undefined_construction_precedes_empty_gradient():
    spec = recipe('nlo-density-nc')
    if not (ROOT / spec['assets']['member_path']).is_file():
        pytest.skip('Explicit pinned HEDIS PDF assets required')
    model = compile_model(spec, interaction=interaction(spec), observable=DENSITY)
    p = {**spec['parameters'], 'Rho': 0.}
    raw = model.raw_prediction(p, [[1e6, .1, .01]])
    assert raw.value_status[0, 0] == Status.PHYSICAL_ZERO
    assert raw.gradient_status[0, 0] == Status.UNDEFINED_DERIVATIVE

"""Checked MK bindings, native units, and raw numerical status contracts."""
from dataclasses import replace
import json
from pathlib import Path

import jax
import numpy as np
import pytest

from genie_diff_scanner.core import Current, Interaction, Status, Target, compile_model
from genie_diff_scanner.core.res_mk import ANGULAR, OUTGOING
from genie_diff_scanner.models.res_mk import LEPTON_MASSES

jax.config.update('jax_enable_x64', True)
ROOT = Path(__file__).resolve().parents[1]


def recipe(label='angular-ch2'):
    return json.loads((ROOT/'config'/f'compiled-mk-{label}.json').read_text())


def binding(spec):
    info = spec['interaction']
    hit = info['hit']
    return Interaction(info['probe'], Current(info['current']), Target(hit, 1, int(hit == 2212), 'nucleon'),
                       'SPP', hit, f"spp:{info['channel']}")


def test_exact_manifest_provider_and_inactive_controls():
    spec = recipe()
    typed = binding(spec)
    for key, value, message in (
        ('configuration', 'Default', 'NoPauliBlock'),
        ('providers', {**spec['providers'], 'CCAxial': 'genie::DipoleAxialFormFactorModel/Default'}, 'providers'),
        ('selectors', {**spec['selectors'], 'UseAuthorCode': True}, 'selectors'),
    ):
        with pytest.raises(NotImplementedError, match=message):
            compile_model({**spec, key: value}, interaction=typed, observable=ANGULAR)
    with pytest.raises(ValueError, match='branching'):
        compile_model({**spec, 'assets': {**spec['assets'], 'branching': [0.]*18}},
                      interaction=typed, observable=ANGULAR)
    with pytest.raises(ValueError, match='matching free-hit'):
        compile_model(spec, interaction=replace(typed, native_channel='spp:1'), observable=ANGULAR)
    with pytest.raises(ValueError, match='structurally active'):
        compile_model(spec, interaction=typed, observable=ANGULAR, free_parameters=('WeinbergAngle',))
    model = compile_model(spec, interaction=typed, observable=ANGULAR)
    assert len(model.parameter_names) == 29 and len(model.free_parameters) == 27
    assert set(model.inactive_parameters) == {'WeinbergAngle', 'RES-NC-XSecScale'}
    guard = replace(model, free_parameters=('WeinbergAngle',))
    with pytest.raises(ValueError, match='structurally active'):
        guard.jacobian(spec['parameters'], spec['anchors'])
    duplicated = replace(model, free_parameters=('FermiConstant', 'FermiConstant'))
    with pytest.raises(ValueError, match='structurally active'):
        duplicated.vjp(spec['parameters'], spec['anchors'], np.ones(len(spec['anchors'])))


def test_angular_open_support_and_exact_xml_switch_status():
    spec = recipe()
    model = compile_model(spec, interaction=binding(spec), observable=ANGULAR)
    anchor = spec['anchors'][1]
    p = spec['parameters']
    points = [anchor, [5., 1.44, .3, .2, 1.3], [5., 1.3, .3, .2, 1.3],
              [5., .9, .3, .2, 1.3], [5., 1.4, -.3, .2, 1.3]]
    raw = model.raw_prediction(p, points)
    checked = model.evaluate(p, points)
    np.testing.assert_array_equal(checked.value_status[0], [
        Status.OK, Status.UNQUALIFIED, Status.UNQUALIFIED, Status.PHYSICAL_ZERO, Status.INVALID_INPUT])
    np.testing.assert_array_equal(checked.gradient_status[0], [
        Status.OK, Status.UNQUALIFIED, Status.UNDEFINED_DERIVATIVE, Status.PHYSICAL_ZERO, Status.INVALID_INPUT])
    assert raw.gradient_status[0, 0] == Status.UNQUALIFIED
    assert np.isfinite(checked.values[0, 1]) and np.isnan(checked.total[1])
    with pytest.raises(ValueError, match='Derivative unavailable'):
        model.jacobian(p, points[2:3])


def test_outgoing_singular_projection_and_malformed_precedence():
    spec = recipe('outgoing-ch2')
    model = compile_model(spec, interaction=binding(spec), observable=OUTGOING)
    p = spec['parameters']
    ml = LEPTON_MASSES[14]
    rows = [[5., ml, .99], [5., ml/2, .99], [5., -.1, .99]]
    raw = model.raw_prediction(p, rows)
    np.testing.assert_array_equal(raw.value_status[0], [Status.UNSUPPORTED, Status.PHYSICAL_ZERO,
                                                      Status.INVALID_INPUT])
    bad = model.raw_prediction({**p, 'FermiConstant': -1.}, rows[:1])
    assert bad.value_status[0, 0] == Status.INVALID_INPUT


def test_empty_selection_still_validates_domain():
    spec = recipe()
    model = compile_model(spec, interaction=binding(spec), observable=ANGULAR, free_parameters=())
    p, x = spec['parameters'], spec['anchors'][:1]
    assert model.jacobian(p, x).shape == (1, 0)
    np.testing.assert_array_equal(model.jvp(p, x, [])[1], [0.])
    assert model.vjp(p, x, [1.])[1].shape == (0,)
    with pytest.raises(ValueError, match='Derivative unavailable'):
        model.jacobian(p, [[-1., 1.45, .3, .2, 1.3]])

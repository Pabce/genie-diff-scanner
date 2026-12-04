"""Checked Ahrens family bindings, support and operator eligibility."""
from dataclasses import replace
import json
from pathlib import Path

import jax
import numpy as np
import pytest

from genie_diff_scanner.core import Current, Interaction, Status, Target, compile_model, compile_sum, load_model_manifest
from genie_diff_scanner.core.dark_elastic import OBSERVABLE
from genie_diff_scanner.models import dark_elastic as model

jax.config.update('jax_enable_x64', True)
ROOT = Path(__file__).resolve().parents[1]


def recipe(profile='velocity0-chiral-p-dm', *, immutable=False):
    path = ROOT/'config'/f'compiled-dark-elastic-{profile}.json'
    return load_model_manifest(path) if immutable else json.loads(path.read_text())


def bind(spec, **options):
    hit, probe = spec['interaction']['hit'], spec['interaction']['probe']
    interaction = Interaction(probe, Current.EXOTIC, Target(hit, 1, int(hit == 2212), 'nucleon'),
                              'DarkMatterElastic', hit)
    return compile_model(spec, interaction=interaction, observable=OBSERVABLE, **options)


def test_profiles_activity_and_fail_closed_bindings():
    for mode, expected in (('velocity0', {'DMEL-Mp', 'DMEL-Mpi', 'DarkScalarCharge'}),
                           ('velocity2', {'DMEL-Mp', 'DMEL-Mpi', 'DMEL-Meta', 'DarkLeftCharge', 'DarkRightCharge'})):
        spec = recipe(f'{mode}-chiral-n-anti', immutable=True)
        compiled = bind(spec)
        assert compiled.requires_checked_composition and compiled.parameter_names == model.KEYS
        assert set(compiled.inactive_parameters) == expected
        assert set(compiled.free_parameters) == set(model.KEYS)-expected
        assert {p.key for p in compiled.parameter_registry if p.activity == 'inactive'} == expected
        for selection in (('DMEL-Mpi',), ('ZpCoupling', 'ZpCoupling')):
            with pytest.raises(ValueError, match='structurally active'):
                bind(spec, free_parameters=selection)
            with pytest.raises(ValueError, match='structurally active'):
                replace(compiled, free_parameters=selection).jacobian(spec['parameters'], spec['derivative_anchors'])
        with pytest.raises(ValueError, match='Exact version'):
            bind({**spec, 'schema_version': True})
        with pytest.raises(ValueError, match='velocity'):
            bind({**spec, 'selectors': {**spec['selectors'], 'assume_free_nucleon': False}})
        with pytest.raises(ValueError, match='PDG'):
            bind({**spec, 'constants': {**spec['constants'], 'dark_mass': .11}})


def test_status_support_and_open_zero_derivatives():
    spec = recipe()
    compiled = bind(spec)
    p = spec['parameters']
    nominal = spec['derivative_anchors'][0]
    _, upper = model.q2_limits(2., hit_mass=spec['constants']['hit_mass'], dark_mass=.1)
    x = [nominal, [2., .2], [2., .0001], [2., float(upper)], [2., 0.],
         [.05, .1], [2., -.1], [float('nan'), .2], [1e308, .2]]
    raw = compiled.raw_prediction(p, x)
    checked = compiled.evaluate(p, x)
    np.testing.assert_array_equal(checked.value_status[0], [
        Status.OK, Status.UNQUALIFIED, Status.UNQUALIFIED, checked.value_status[0, 3], Status.PHYSICAL_ZERO,
        Status.PHYSICAL_ZERO, Status.INVALID_INPUT, Status.INVALID_INPUT, Status.NONCONVERGED])
    np.testing.assert_array_equal(checked.gradient_status[0], [
        Status.OK, Status.UNQUALIFIED, Status.UNDEFINED_DERIVATIVE, Status.UNDEFINED_DERIVATIVE,
        Status.PHYSICAL_ZERO, Status.PHYSICAL_ZERO, Status.INVALID_INPUT, Status.INVALID_INPUT, Status.NONCONVERGED])
    assert checked.value_status[0, 3] in (Status.UNQUALIFIED, Status.PHYSICAL_ZERO)
    assert raw.gradient_status[0, 0] == Status.UNQUALIFIED
    np.testing.assert_array_equal(compiled.jacobian(p, x[4:6]), np.zeros((2, 17)))
    with pytest.raises(ValueError, match='Derivative unavailable'):
        compiled.jacobian(p, x[2:3])


def test_value_only_nominal_and_off_vector():
    nominal = recipe('velocity0-nominal-p-dm')
    compiled = bind(nominal)
    p = nominal['parameters']
    x = [[2., .1]]
    result = compiled.evaluate(p, x)
    assert result.value_status[0, 0] == Status.OK and result.gradient_status[0, 0] == Status.UNQUALIFIED
    assert np.isfinite(result.total[0])
    for update in ({'ZpCoupling': 0.}, {'ZpCoupling': .2}):
        changed = compiled.evaluate({**p, **update}, x)
        assert changed.value_status[0, 0] == Status.UNQUALIFIED
    with pytest.raises(ValueError, match='Derivative unavailable'):
        compiled.jacobian(p, x)


def test_manifest_is_copied_and_empty_operators_validate():
    spec = recipe()
    p = dict(spec['parameters'])
    x = [list(row) for row in spec['derivative_anchors']]
    compiled = bind(spec, free_parameters=())
    spec['parameters']['ZpCoupling'] = 0.
    spec['derivative_anchors'][0][1] = 3.
    assert compiled.jacobian(p, x).shape == (2, 0)
    np.testing.assert_array_equal(compiled.jvp(p, x, [])[1], [0., 0.])
    assert compiled.vjp(p, x, [.2, .3])[1].shape == (0,)
    with pytest.raises(ValueError, match='Derivative unavailable'):
        compiled.jacobian(p, [[2., .2]])


def test_checked_composition_preserves_unqualified_status():
    spec = recipe()
    compiled = bind(spec, free_parameters=('ZpCoupling',))
    summed = compile_sum({'elastic': compiled}, required_components=('elastic',),
                         parameter_bindings={'elastic': {key: key for key in model.KEYS}})
    x = [[2., .2]]
    result = summed.evaluate(spec['parameters'], x)
    assert result.value_status[0, 0] == Status.UNQUALIFIED and np.isnan(result.total[0])
    with pytest.raises(ValueError):
        summed.jacobian(spec['parameters'], x)

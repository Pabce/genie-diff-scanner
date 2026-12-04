"""Scoped checked DIS integration contract tests."""
import copy
import json
import os
from pathlib import Path

import jax
import numpy as np
import pytest

from genie_diff_scanner.core import Current, Interaction, Status, Target, compile_model
from genie_diff_scanner.core.dis_integrals import BIN, BIN_POINT, TOTAL, DISIntegralNumerics

jax.config.update('jax_enable_x64', True)
ROOT = Path(__file__).resolve().parents[1]
ASSET = os.environ.get('GENIE_DIFF_SCANNER_TEST_GRV98')
C12 = Target(1000060120, 12, 6)


def spec(label):
    return json.loads((ROOT / 'config' / f'dis-integral-{label}.json').read_text())


def interaction(current=Current.CC, *, charm=False):
    return Interaction(11 if current == Current.EM else 14, current, C12, 'DIS', 2212,
                       'charm' if charm else None)


def test_unsupported_selectors_and_invalid_rule_contract():
    fresh = spec('fresh-cc')
    fresh['selectors']['no_nuclear_correction'] = True
    with pytest.raises(NotImplementedError, match='owns its interaction flags'):
        compile_model(fresh, interaction=interaction(), observable=TOTAL)
    charm = spec('charm-bin')
    charm['selectors']['hit_quark'] = [3, 1]
    with pytest.raises(ValueError, match='quark/sea'):
        compile_model(charm, interaction=interaction(charm=True), observable=BIN)
    with pytest.raises(ValueError, match='refine'):
        DISIntegralNumerics((4, 4, 3), (6, 3, 3))
    with pytest.raises(ValueError, match='retained refinement'):
        DISIntegralNumerics((4, 4, 3), (6, 6, 3), relative_tolerance=4e-7)


def test_off_anchor_raw_status_and_invalid_precedence():
    if ASSET is None:
        pytest.skip('Set GENIE_DIFF_SCANNER_TEST_GRV98 to the explicit hash-locked GRV98 asset')
    recipe = spec('qpm-bin')
    recipe['assets']['grv98_lo']['path'] = ASSET
    rules = DISIntegralNumerics((2, 2, 1), (3, 3, 1))
    compiled = compile_model(recipe, interaction=interaction(), observable=BIN, numerics=rules)
    points = [BIN_POINT, [20., .9, .8, .03, .2], [20., .85, .85, .03, .2]]
    p = recipe['parameters']
    raw = compiled.raw_prediction(p, points)
    np.testing.assert_array_equal(raw.value_status[0],
                                  [Status.UNQUALIFIED, Status.INVALID_INPUT, Status.PHYSICAL_ZERO])
    assert np.isfinite(raw.values[0, 0]) and raw.values[0, 0] > 0
    checked = compiled.evaluate(p, points)
    np.testing.assert_array_equal(checked.gradient_status, raw.value_status)
    assert np.isnan(checked.total[0]) and checked.total[2] == 0
    invalid = {**p, 'structure:PDF-Q2min': -1.}
    assert compiled.raw_prediction(invalid, points[-1:]).value_status[0, 0] == Status.INVALID_INPUT
    with pytest.raises(ValueError, match='Derivative unavailable'):
        compiled.jacobian(p, points[:1])

    literal_floor = copy.deepcopy(recipe)
    literal_floor['parameters']['structure:PDF-Q2min'] = .8
    literal_floor['parameters']['pdf:PDF-Q2min'] = .8
    raw_default = compile_model(literal_floor, interaction=interaction(), observable=BIN, numerics=rules)
    assert raw_default.raw_prediction(literal_floor['parameters'], points[:1]).value_status[0, 0] == Status.UNQUALIFIED


def test_compiled_integral_consumer_activity():
    if ASSET is None:
        pytest.skip('Set GENIE_DIFF_SCANNER_TEST_GRV98 to the explicit hash-locked GRV98 asset')
    for label, current, count in (('fresh-cc', Current.CC, 21),
                                  ('fresh-nc', Current.NC, 16),
                                  ('fresh-em', Current.EM, 19)):
        recipe = spec(label)
        recipe['assets']['grv98_lo']['path'] = ASSET
        compiled = compile_model(recipe, interaction=interaction(current), observable=TOTAL)
        assert len(compiled.parameter_names) == 27
        assert len(compiled.free_parameters) == count
        assert 'xsec:DIS-NC-XSecScale' not in compiled.free_parameters
        assert ('charm:Charm-Mass' in compiled.free_parameters) == (current != Current.NC)

    aliased = spec('qpm-bin')
    base = json.loads((ROOT / 'config' / 'dis-qpm-shared-bypdf.json').read_text())
    for key in ('consumers', 'aliases', 'parameters'):
        aliased[key] = base[key]
    aliased['assets']['grv98_lo']['path'] = ASSET
    compiled = compile_model(aliased, interaction=interaction(), observable=BIN)
    assert ('pdf', 'BY-X0', 'pdf:BY-X0') in compiled.consumer_bindings
    assert ('charm_pdf', 'BY-X0', 'pdf:BY-X0') in compiled.consumer_bindings
    assert 'charm_pdf:BY-X0' not in compiled.parameter_names

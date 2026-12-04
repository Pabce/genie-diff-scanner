"""Common named RS+BRS total keeps shared BWNorm and per-child gates."""
import json
from pathlib import Path

import jax
import numpy as np
import pytest

from genie_diff_scanner.core import Current, Interaction, Status, Target, compile_model
from genie_diff_scanner.models import res_weak


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT/'audit/full-port-execution-2026-10-31/composition-res-linear/integral-standalone-v1/inputs.json'


@pytest.mark.parametrize('index', (0, 1))
def test_fresh_linear_res_native_integral_and_separately_checked_operators(index):
    f = json.loads(FIXTURE.read_text())['cases'][index]
    resonance, _, hit, probe, energy, *_ = f['rows'][0]
    interaction = Interaction(probe, Current(f['current']), Target(hit, 1, int(hit == 2212), 'nucleon'),
                              'RES', hit, f'resonance:{resonance}')
    p = {row['key']: row['nominal'] for row in f['manifest']}
    names = ('parent:LinearCoefficients-0', 'rs:Wcut')
    spec = dict(schema_version=1, algorithm='genie::XSecLinearCombinations', configuration='RESXSec',
                reference_profile='Native fresh RS and BRS owning integral with shared BWNorm', parameters=p,
                assets={}, source_recipe='fresh-shared-BWNorm', resonance=resonance, normalise=True,
                constants={**res_weak.Constants()._asdict(), **f['constants']}, charged_pion_mass=.13957018)
    with jax.enable_x64():
        model = compile_model(spec, interaction=interaction, observable='total', free_parameters=names)
        point = [[energy]]
        result = model.evaluate(p, point)
        assert result.values.shape == (2, 1)
        assert model.component_labels == ('CrossSection-0', 'CrossSection-1')
        np.testing.assert_allclose(result.total, f['value'][0], rtol=3e-10)
        keys = tuple(p)
        expected = np.asarray(f['jacobian'])[0, [keys.index(key) for key in names]]
        np.testing.assert_allclose(model.jacobian(p, point)[0], expected, rtol=2e-7, atol=1e-22)
        np.testing.assert_allclose(model.jvp(p, point, [.2, .3])[1], expected@np.array([.2, .3]), rtol=2e-7)
        np.testing.assert_allclose(model.vjp(p, point, [1.])[1], expected, rtol=2e-7, atol=1e-22)
        width = next(leaf for leaf in model.parameter_registry if leaf.consumer == 'genie::BWNorm')
        assert len(width.dependencies) == 2
        bad = {**p, 'parent:LinearCoefficients-0': -p['parent:LinearCoefficients-1']}
        np.testing.assert_array_equal(model.evaluate(bad, point).value_status, [[Status.INVALID_INPUT], [Status.INVALID_INPUT]])

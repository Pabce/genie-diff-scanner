"""Sealed cached and uncached KNO bins replay through the common compiler."""
import json
from pathlib import Path
from genie_diff_scanner.genie_paths import genie_data_root

import jax
import numpy as np
import pytest

from genie_diff_scanner.core import Current, Interaction, Status, Target, compile_model


ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT/'audit/full-port-execution-2026-10-31/dis-general'


@pytest.mark.parametrize('join_mode', ['cached', 'uncached'])
def test_kno_common_bin_replays_native_value_and_distinct_cut_derivative(join_mode):
    asset_root = genie_data_root()/'evgen/pdfs'
    if not (asset_root/'GRV98lo_patched.LHgrid').is_file():
        pytest.skip('Pinned external GRV98 grid required')
    pfile = ROOT/f'config/heading04-kno-{join_mode}-bin.json'
    spec = json.loads(pfile.read_text())
    fixture = json.loads((AUDIT/f'kno-{join_mode}-integral-standalone-v1/inputs.json').read_text())
    reaction = Interaction(11, Current.EM, Target(1000060120, 12, 6), 'DIS', 2212)
    p = spec['parameters']
    rows = [[fixture['energy'], *fixture['bounds']['q2_bounds'], *fixture['bounds']['w_bounds']]]
    with jax.enable_x64():
        model = compile_model(spec, interaction=reaction, observable='kno_Q2_W_bin',
                              free_parameters=('join:Wcut',), asset_root=asset_root)
        assert model.measure.normalization == 'per_nucleus'
        keys = dict(zip(model.parameter_names, model.parameter_registry))
        assert keys['join:Wcut'].identity != keys['hadronizer:Wcut'].identity
        value = model.evaluate(p, rows)
        np.testing.assert_array_equal(value.value_status, [[Status.OK]])
        np.testing.assert_allclose(value.total, fixture['native'], rtol=5e-10)
        _, tangent = model.jvp(p, rows, [1.])
        np.testing.assert_allclose(tangent, fixture['native_gradient']['join']['Wcut'], rtol=5e-5, atol=1e-15)
        changed = dict(p, **{'join:Wcut': 0.})
        assert int(model.evaluate(changed, rows).value_status[0, 0]) == Status.INVALID_INPUT

"""Native bounded Bertuzzo owning total through the common checked interface."""
import json
from pathlib import Path

import jax
import numpy as np
import pytest

from genie_diff_scanner.core import Current, Interaction, Status, Target, compile_model
from genie_diff_scanner.core.dark_neutrino import KEYS


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'audit/full-port-execution-2026-10-31/dark-neutrino/total-standalone-v1'


@pytest.mark.parametrize('index', (0, 3))
def test_literal_default_total_common_consumer_binding_and_native_operators(index):
    case = json.loads((BASE/f'inputs-{index}.json').read_text())['case']
    f = case['fixture']
    keys = (*KEYS, 'pdg:Dark-NeutrinoMass', 'integrator:Dark-NeutrinoMass') if f['separated'] else KEYS
    p = dict(zip(keys, f['vector']))
    header = f['native'][0]
    spec = dict(schema_version=1, algorithm='genie::BertuzzoDNuCOHPXSec', configuration='Default',
                reference_profile=f'Literal COHDNuXSec native {f["profile"]}', parameters=p, assets=[],
                selectors={'force_unitarity': f['force_unitarity'], 'mass_binding': 'separate' if f['separated'] else 'shared',
                           'XSec-Integrator': 'genie::COHDNuXSec/Default'},
                constants={**{key: header[key] for key in ('alpha_em', 'fm_unit', 'native_xsec_unit')},
                           'relative_tolerance': 1e-5})
    interaction = Interaction(14, Current.EXOTIC, Target(1000060120, 12, 6), 'DarkNeutrinoCoherent')
    points = [[row[2]] for row in f['rows'][:2]]
    observable = 'native_default_total'
    with jax.enable_x64():
        model = compile_model(spec, interaction=interaction, observable=observable)
        result = model.evaluate(p, points)
        np.testing.assert_allclose(result.total, case['expected'][:2], rtol=2e-10)
        selected = tuple(model.parameter_names.index(name) for name in model.free_parameters)
        jac = np.asarray(case['jacobian'])[:2, selected]
        scale = np.asarray(case['scales'])[list(selected)]
        got = model.jacobian(p, points)
        np.testing.assert_allclose((got-jac)*scale, 0., atol=2e-8*max(case['expected'][:2]))
        d, c = np.linspace(.01, .02, len(selected))*scale, np.array([.7, .3])
        np.testing.assert_allclose(model.jvp(p, points, d)[1], jac@d, rtol=2e-8)
        np.testing.assert_allclose(model.vjp(p, points, c)[1]*scale, (c@jac)*scale,
                                   rtol=2e-8, atol=2e-12*max(case['expected'][:2]))
        empty = compile_model(spec, interaction=interaction, observable=observable, free_parameters=())
        assert empty.jacobian(p, points).shape == (2, 0)
        invalid = {**p, 'Dark-MediatorMass': -1.}
        assert int(empty.evaluate(invalid, points).value_status[0, 0]) == Status.INVALID_INPUT
        with pytest.raises(ValueError, match='required component'):
            empty.vjp(invalid, points, [0., 0.])

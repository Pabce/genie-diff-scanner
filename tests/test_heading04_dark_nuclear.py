"""Native dark elastic stationary suppression via the common compiler."""
import json
from pathlib import Path

import jax
import numpy as np

from genie_diff_scanner.core import Current, Interaction, Target, compile_model


ROOT = Path(__file__).resolve().parents[1]


def test_dark_elastic_live_selected_fermi_table_cell():
    fixture = json.loads((ROOT/'audit/full-port-execution-2026-10-31/dark-elastic-nuclear/standalone-v1/inputs-0.json').read_text())['case']
    f = fixture['fixture']
    row, meta, native = f['rows'][0], *f['native'][:2]
    key = 'KF@1000180400:p'
    p = {**f['parameters'], key: f['table']['1000180400'][0]}
    constants = {k: meta[k] for k in ('dark_mass', 'mediator_mass', 'hbarc')}
    constants.update(hit_mass=native['hit_mass'], radius=row[5], q2_min=1e-4)
    spec = dict(schema_version=1, algorithm='genie::AhrensDMELPXSec', configuration='Velocity0',
                reference_profile='Argon stationary dark proton with native table suppression', parameters=p, assets=[],
                constants=constants, fermi_table=f['table'],
                selectors={'GlobalNuclearModelType': 'FermiTable', 'velocity-mode': 0,
                           'assume_free_nucleon': False, 'XSec-Integrator': 'genie::DMELXSec/Default'})
    reaction = Interaction(row[2], Current.EXOTIC, Target(1000180400, 40, 18), 'DarkMatterElastic', row[1])
    with jax.enable_x64():
        model = compile_model(spec, interaction=reaction, observable='dSigma_dQ2', free_parameters=(key,))
        assert model.measure.normalization == 'per_nucleus'
        value, tangent = model.jvp(p, [row[3:5]], [1.])
        np.testing.assert_allclose(value, fixture['expected'][0], rtol=2e-12)
        np.testing.assert_allclose(tangent, fixture['jacobian'][0][f['names'].index(key)], rtol=2e-12)
        np.testing.assert_allclose(model.vjp(p, [row[3:5]], [.3])[1], .3*tangent, rtol=2e-12)

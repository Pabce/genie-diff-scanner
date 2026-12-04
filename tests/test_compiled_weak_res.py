"""Public free weak-resonance bindings and raw status guards."""
import json
from pathlib import Path

import jax
import numpy as np
import pytest

from genie_diff_scanner.core import Current, Interaction, Status, Target, compile_model
from genie_diff_scanner.core.weak_res import DENSITY, TOTAL
from genie_diff_scanner.models import res_weak as rs

jax.config.update('jax_enable_x64', True)
ROOT = Path(__file__).resolve().parents[1]


def fixture(label='rs-density-cc'):
    return json.loads((ROOT/'config'/f'weak-res-{label}.json').read_text())


def binding(spec):
    info = spec['interaction']
    hit = info['hit']
    return Interaction(info['probe'], Current(info['current']), Target(hit, 1, int(hit == 2212), 'nucleon'),
                       'RES', hit, f"resonance:{spec['resonance']}")


def test_manifest_rejects_nuclear_substitution_inactive_and_invented_dipole_flags():
    recipe = fixture()
    interaction = binding(recipe)
    with pytest.raises(ValueError, match='version-1'):
        compile_model({**recipe, 'schema_version': True}, interaction=interaction, observable=DENSITY)
    with pytest.raises(NotImplementedError, match='declared'):
        compile_model(recipe, interaction=interaction, observable=TOTAL)
    with pytest.raises(ValueError, match='structurally active'):
        compile_model(recipe, interaction=interaction, observable=DENSITY, free_parameters=['MaxNWidthForN2Res'])
    dipole = fixture('brs-dipole-density-cc')
    dipole['selectors']['registry_overrides']['minibooneGA'] = True
    with pytest.raises(NotImplementedError, match='selectors'):
        compile_model(dipole, interaction=binding(dipole), observable=DENSITY)
    from dataclasses import replace
    carbon = Target(1000060120, 12, 6)
    with pytest.raises(ValueError, match='free-hit'):
        compile_model(recipe, interaction=replace(interaction, target=carbon), observable=DENSITY)


def test_density_zero_invalid_off_anchor_and_live_w_cut_tie():
    recipe = fixture()
    model = compile_model(recipe, interaction=binding(recipe), observable=DENSITY)
    p = recipe['parameters']
    anchor = recipe['anchors'][0]
    checked = model.evaluate(p, [anchor, [5., 1.21, .2], [5., 1.2, -1.],
                                 [5., 1.2, 100.], [5., p['Wcut'], .2]])
    np.testing.assert_array_equal(checked.value_status[0], [
        Status.OK, Status.UNQUALIFIED, Status.INVALID_INPUT, Status.PHYSICAL_ZERO, Status.PHYSICAL_ZERO])
    assert checked.gradient_status[0, -1] == Status.UNDEFINED_DERIVATIVE
    assert np.isfinite(checked.values[0, 1]) and np.isnan(checked.total[1])
    assert model.raw_prediction(p, [anchor]).gradient_status[0, 0] == Status.UNQUALIFIED
    stale = {**p, 'MaxNWidthForN0Res': 7.1}
    assert model.raw_prediction(stale, [anchor]).value_status[0, 0] == Status.UNSUPPORTED
    with pytest.raises(ValueError, match='Derivative unavailable'):
        model.jacobian(stale, [anchor])


def test_pion_normalization_knot_tie_keeps_finite_raw_value():
    recipe = fixture()
    model = compile_model(recipe, interaction=binding(recipe), observable=DENSITY)
    c = rs.Constants()
    p = recipe['parameters']
    r = recipe['resonance']
    count = rs.normalization_counts(p)[r]
    crossing = (c.proton_mass+c.neutron_mass)/2+c.neutral_pion_mass
    hi = c.masses[r]+p['MaxNWidthForN0Res']*c.widths[r]
    i = round((crossing-.001)*(count-1)/(hi-.001))
    at_crossing = (.001+(crossing-.001)*(count-1)/i-c.masses[r])/c.widths[r]
    changed = {**p, 'MaxNWidthForN0Res': at_crossing}
    assert rs.normalization_counts(changed)[r] == count
    raw = model.raw_prediction(changed, recipe['anchors'])
    assert raw.value_status[0, 0] == Status.UNQUALIFIED and np.isfinite(raw.values[0, 0])
    assert raw.gradient_status[0, 0] == Status.UNDEFINED_DERIVATIVE


def test_brs_exact_angular_endpoint_and_tau_sign_routing():
    brs = fixture('brs-density-cc')
    model = compile_model(brs, interaction=binding(brs), observable=DENSITY)
    e, w, _ = brs['anchors'][0]
    _, upper, _ = rs.weak_q2_limits(e, rs.Constants().neutron_mass, w, rs.LEPTON_MASSES[14], q2_min=0.)
    result = model.raw_prediction(brs['parameters'], [[e, w, float(upper)]])
    assert result.value_status[0, 0] == result.gradient_status[0, 0] == Status.UNSUPPORTED
    positive, negative = fixture('rs-density-tau'), fixture('rs-density-tau-anti')
    with pytest.raises(ValueError, match='signed'):
        compile_model({**positive, 'assets': negative['assets']},
                      interaction=binding(positive), observable=DENSITY)

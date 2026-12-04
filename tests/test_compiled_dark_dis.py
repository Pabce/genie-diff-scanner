"""Checked ordinary dark-DIS binding, floor and cut-status contracts."""
from dataclasses import replace
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from genie_diff_scanner.core.compiled import compile_model
from genie_diff_scanner.core.composition import compile_sum
from genie_diff_scanner.core.contracts import Current, Interaction, Status
from genie_diff_scanner.core import dark_dis

jax.config.update('jax_enable_x64', True)
ROOT = Path(__file__).resolve().parents[1]
PROTON = Interaction(dark_dis.DARK,Current.EXOTIC,dark_dis.CARBON,'DarkMatterDIS',2212)
POINT = [[2.,.3,.4]]
BIN = [dark_dis.BIN_ROW]


def spec(mode=0, *, require_asset=True):
    s = json.loads((ROOT/f'config/compiled-dark-dis-velocity{mode}.json').read_text())
    asset = s['assets']['grv98_lo']
    path = ROOT/asset['path']
    if require_asset and not path.is_file():
        pytest.skip('Explicit sealed GRV98 LO asset required')
    asset['path'] = str(path)
    return s


def build(observable=dark_dis.POINT, *, mode=0, interaction=PROTON, manifest=None, **kwargs):
    return compile_model(spec(mode) if manifest is None else manifest,
                         interaction=interaction, observable=observable, **kwargs)


def test_consumer_asset_and_native_profile_preflight(tmp_path):
    s = spec(require_asset=False)
    with pytest.raises(NotImplementedError, match='finite W/Q'):
        build('fresh_total',manifest=s)
    changed = {**s,'consumers':{**s['consumers'],'charm':'unknown'}}
    with pytest.raises(NotImplementedError,match='charm graph'):
        build(manifest=changed)
    with pytest.raises(NotImplementedError,match='retained'):
        build(dark_dis.BIN,mode=2,manifest=spec(2,require_asset=False))
    changed = {**s,'parameters':{**s['parameters'],dark_dis.SF_FLOOR:.91}}
    with pytest.raises(ValueError,match='strict masking'):
        build(manifest=changed)
    s['assets']['grv98_lo']['path'] = str(tmp_path/'missing')
    with pytest.raises(FileNotFoundError):
        build(manifest=s)


def test_inactive_controls_and_replaced_selection_guards():
    s = spec()
    model = build(manifest=s)
    assert len(model.parameter_names) == 28 and len(model.free_parameters) == 16
    assert dark_dis.SF_FLOOR in model.inactive_parameters
    assert dark_dis.CUT in model.free_parameters and dark_dis.PDF_FLOOR in model.free_parameters
    with pytest.raises(ValueError,match='active'):
        build(manifest=s,free_parameters=(dark_dis.SF_FLOOR,))
    for selection in ((dark_dis.SF_FLOOR,), (dark_dis.CUT,dark_dis.CUT), ('mass',)):
        altered = replace(model,free_parameters=selection,
                          prediction_kernel=lambda *_:pytest.fail('selection must precede prediction'))
        with pytest.raises(ValueError,match='unique active'):
            altered.jacobian(s['parameters'],POINT)


def test_antiprobe_veto_and_free_nuclear_contract():
    s = spec()
    anti = build(manifest=s,interaction=replace(PROTON,probe_pdg=-dark_dis.DARK))
    assert anti.parameter_names == anti.inactive_parameters and anti.free_parameters == ()
    p = s['parameters']
    assert anti.raw_prediction(p,POINT).gradient_status[0,0] == Status.UNQUALIFIED
    result = anti.evaluate(p,POINT)
    assert result.value_status[0,0] == result.gradient_status[0,0] == Status.PHYSICAL_ZERO
    assert anti.jacobian(p,POINT).shape == (1,0)
    np.testing.assert_array_equal(anti.jvp(p,POINT,[])[1],[0.])
    assert anti.vjp(p,POINT,[-1.])[1].shape == (0,)
    s['selectors']['assume_free_nucleon'] = True
    free = build(manifest=s)
    assert free.measure.normalization == 'per_nucleon'


def test_activity_contract_rejects_unmasking_without_changing_raw():
    s = spec()
    model = build(manifest=s)
    p = s['parameters']
    nominal = model.evaluate(p,POINT)
    assert nominal.gradient_status[0,0] == Status.OK
    for sf_floor in (.91,1.2):
        changed = {**p,dark_dis.SF_FLOOR:sf_floor}
        raw = model.raw_prediction(changed,POINT)
        assert raw.value_status[0,0] == Status.OK
        pred = model.evaluate(changed,POINT)
        np.testing.assert_array_equal(pred.values,raw.values)
        assert pred.value_status[0,0] == pred.gradient_status[0,0] == Status.UNSUPPORTED
        with pytest.raises(ValueError,match='Derivative unavailable'):
            model.jacobian(changed,POINT)
    invalid = model.evaluate({**p,dark_dis.SF_FLOOR:-1.},POINT)
    assert invalid.value_status[0,0] == Status.INVALID_INPUT


def test_point_cut_tie_is_selection_aware():
    s = spec()
    p = s['parameters']
    point = [[2.,.3,.4]]
    q2 = 2*.938272081*2*.3*.4
    params = {**p,dark_dis.CUT:q2}
    full = build(manifest=s)
    assert full.evaluate(params,point).gradient_status[0,0] == Status.UNDEFINED_DERIVATIVE
    partial = replace(full,free_parameters=('cross_section:ZpCoupling',))
    assert partial.evaluate(params,point).gradient_status[0,0] == Status.OK
    assert partial.jacobian(params,point).shape == (1,1)


def test_bin_duplicate_cut_and_checked_composition():
    s = spec()
    p = s['parameters']
    full = build(dark_dis.BIN,manifest=s)
    assert dark_dis.CUT in full.free_parameters
    raw = full.raw_prediction(p,BIN)
    checked = full.evaluate(p,BIN)
    assert raw.gradient_status[0,0] == Status.UNQUALIFIED
    assert checked.value_status[0,0] == Status.OK
    assert checked.gradient_status[0,0] == Status.UNDEFINED_DERIVATIVE
    with pytest.raises(ValueError,match='Derivative unavailable'):
        full.jacobian(p,BIN)
    combined = compile_sum({'dark':full},required_components=('dark',),
                           parameter_bindings={'dark':{key:key for key in full.parameter_names}})
    assert combined.evaluate(p,BIN).gradient_status[0,0] == Status.UNDEFINED_DERIVATIVE
    with pytest.raises(ValueError,match='Derivative unavailable'):
        combined.vjp(p,BIN,[0.])
    selected = replace(full,free_parameters=('cross_section:ZpCoupling',))
    assert selected.evaluate(p,BIN).gradient_status[0,0] == Status.OK
    off_chart = selected.evaluate(p,[[20.,1.41,1.8,.5,1.2]])
    assert off_chart.value_status[0,0] == Status.OK and off_chart.gradient_status[0,0] == Status.UNQUALIFIED


def test_off_vector_bin_values_do_not_acquire_derivative_eligibility():
    s = spec()
    p = s['parameters']
    selected = ('cross_section:ZpCoupling',)
    model = build(dark_dis.BIN,manifest=s,free_parameters=selected)
    assert model.evaluate(p,BIN).gradient_status[0,0] == Status.OK
    for key in ('structure:BY-A','structure:BY-B'):
        changed = {**p,key:p[key]+.001}
        raw = model.raw_prediction(changed,BIN)
        value = model.evaluate(changed,BIN)
        assert raw.value_status[0,0] == value.value_status[0,0] == Status.OK
        np.testing.assert_array_equal(value.values,raw.values)
        assert value.gradient_status[0,0] == Status.UNQUALIFIED
        with pytest.raises(ValueError,match='Derivative unavailable'):
            model.jacobian(changed,BIN)
    manifest = {**s,'parameters':changed}
    rebuilt = build(dark_dis.BIN,manifest=manifest,free_parameters=selected)
    assert rebuilt.evaluate(changed,BIN).gradient_status[0,0] == Status.UNQUALIFIED
    assert rebuilt.evaluate(p,BIN).gradient_status[0,0] == Status.OK

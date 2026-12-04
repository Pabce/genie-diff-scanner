"""Checked photon units, status and selection contracts."""
from dataclasses import replace
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from genie_diff_scanner.core.compiled import compile_model
from genie_diff_scanner.core.composition import compile_sum
from genie_diff_scanner.core.contracts import Current, Interaction, Status, Target
from genie_diff_scanner.core import photon

jax.config.update('jax_enable_x64', True)
ROOT = Path(__file__).resolve().parents[1]
C12 = Target(1000060120, 12, 6)
PION = Interaction(14, Current.CC, C12, 'PhotonResonance', 2212, 'outgoing_pdg=211')
CHARGED = Interaction(12, Current.CC, C12, 'PhotonResonance', 2112, 'outgoing_pdg=13')
COHERENT = Interaction(14, Current.CC, C12, 'PhotonCoherent')


def spec(kind, *, need_assets=True):
    manifest = json.loads((ROOT/f'config/photon-{kind}.json').read_text())
    if manifest['assets']:
        path = ROOT/manifest['assets']['directory']
        if need_assets and not path.is_dir():
            pytest.skip('PhotonRES requires the explicit sealed photon SF asset directory')
        manifest['assets']['directory'] = str(path)
    return manifest


def test_pinned_asset_and_manifest_are_required(tmp_path):
    manifest = spec('res-default', need_assets=False)
    manifest['assets']['directory'] = str(tmp_path)
    with pytest.raises(FileNotFoundError):
        compile_model(manifest, interaction=PION, observable=photon.RES_POINT)
    name = next(iter(manifest['assets']['sha256']))
    manifest['assets']['sha256'][name] = '0'*64
    with pytest.raises(ValueError, match='sealed asset'):
        compile_model(manifest, interaction=PION, observable=photon.RES_POINT)
    manifest = spec('coh')
    with pytest.raises(NotImplementedError):
        compile_model(manifest, interaction=replace(COHERENT, probe_pdg=11), observable=photon.COH_POINT)
    with pytest.raises(ValueError, match='active'):
        compile_model(manifest, interaction=COHERENT, observable=photon.COH_POINT, free_parameters=('mass_w',))


def test_res_count_status_and_inactive_wmin():
    manifest = spec('res-default')
    p = manifest['parameters']
    x = [[1e5,.2,.35]]
    model = compile_model(manifest, interaction=CHARGED, observable=photon.RES_POINT)
    assert model.parameter_names == ('Xsec-Wmin','Q2Grid-Min','XGrid-Min')
    assert model.free_parameters == ('Q2Grid-Min','XGrid-Min')
    assert model.inactive_parameters == ('Xsec-Wmin',)
    with pytest.raises(ValueError, match='active'):
        compile_model(manifest, interaction=CHARGED, observable=photon.RES_POINT, free_parameters=('Xsec-Wmin',))
    ordinary = model.evaluate(p, x)
    np.testing.assert_array_equal(model.raw_prediction(p,x).gradient_status, Status.UNQUALIFIED)
    assert ordinary.value_status[0,0] == ordinary.gradient_status[0,0] == Status.OK
    np.testing.assert_array_equal(model.evaluate({**p,'Xsec-Wmin':8.}, x).values, ordinary.values)
    manifest['selectors']['assume_free_nucleon'] = True
    free = compile_model(manifest, interaction=CHARGED, observable=photon.RES_POINT)
    assert free.measure.normalization == 'per_nucleon'
    np.testing.assert_allclose(6*free.evaluate(p,x).values, ordinary.values, rtol=2e-14)
    assert model.evaluate(p, [[-1.,.2,.35]]).value_status[0,0] == Status.INVALID_INPUT


def test_res_bin_cut_tie_and_uncertified_chart():
    manifest = spec('res-pion-bin')
    model = compile_model(manifest, interaction=PION, observable=photon.RES_BIN)
    p = manifest['parameters']
    e, m = 1e5, photon.HIT_MASSES[2212]
    point = [[e,-.5,.4,.3,.45]]
    assert model.evaluate(p, point).gradient_status[0,0] == Status.OK
    tied = {**p,'XGrid-Min':p['Xsec-Wmin']**2/(2*m*e+m*m)}
    pred = model.evaluate(tied, point)
    assert pred.value_status[0,0] == Status.OK
    assert pred.gradient_status[0,0] == Status.UNDEFINED_DERIVATIVE
    with pytest.raises(ValueError, match='Derivative unavailable'):
        model.jacobian(tied, point)
    different = model.evaluate(p, [[e,-.49,.4,.3,.45]])
    assert different.value_status[0,0] == Status.OK
    assert different.gradient_status[0,0] == Status.UNQUALIFIED
    raw = model.raw_prediction(p, [[e,.4,-.5,.3,.45]])
    assert raw.value_status[0,0] == Status.INVALID_INPUT


def test_coh_owning_empty_operator_and_checked_sum():
    model = compile_model(spec('coh'), interaction=COHERENT, observable=photon.COH_POINT)
    point = [[1e5,.2,.1,.1]]
    assert not model.parameter_names and not model.free_parameters
    raw = model.raw_prediction({}, point)
    assert raw.gradient_status[0,0] == Status.UNQUALIFIED and np.isnan(raw.errors[0,0])
    assert model.evaluate({}, point).gradient_status[0,0] == Status.OK
    assert model.jacobian({}, point).shape == (1,0)
    np.testing.assert_array_equal(model.jvp({}, point, [])[1], [0.])
    assert model.vjp({}, point, [-1.])[1].shape == (0,)
    wrapped = compile_sum({'coh':model}, required_components=('coh',))
    np.testing.assert_array_equal(wrapped.evaluate({}, point).values, raw.values)
    assert wrapped.jacobian({}, point).shape == (1,0)


def test_coh_projection_energy_contract_and_raw_precedence():
    model = compile_model(spec('coh'), interaction=COHERENT, observable=photon.COH_TOTAL)
    point = [[-1.], [2e5]]
    raw = model.raw_prediction({}, point)
    expected = [[Status.INVALID_INPUT, Status.UNSUPPORTED]]
    np.testing.assert_array_equal(raw.value_status, expected)
    np.testing.assert_array_equal(model.evaluate({}, point).gradient_status, expected)
    with pytest.raises(ValueError, match='Derivative unavailable'):
        model.jacobian({}, point)
    with pytest.raises(NotImplementedError, match='sealed'):
        compile_model(spec('coh'), interaction=replace(COHERENT, probe_pdg=-14), observable=photon.COH_TOTAL)


def test_signed_raw_density_is_preserved_without_gradient_promotion(monkeypatch):
    def signed(_tables, p, *args, **kwargs):
        return photon.Prediction(jnp.asarray([-1.]), jnp.asarray([Status.UNQUALIFIED]),
                                 jnp.asarray([Status.UNQUALIFIED]), jnp.asarray([jnp.nan]))

    manifest = spec('res-default', need_assets=False)
    # Isolate the adapter contract while its immutable native spline provider
    # remains independently covered by the sealed table tests.
    knot = type('Spline', (), {'x':jnp.asarray([1e-8,.01])})()
    monkeypatch.setattr(photon, '_tables', lambda _: {(2112,12):knot})
    monkeypatch.setattr(photon.resonance, 'prediction', signed)
    model = compile_model(manifest, interaction=CHARGED, observable=photon.RES_POINT)
    result = model.evaluate(manifest['parameters'], [[1e5,.2,.35]])
    assert result.values[0,0] == -1.
    assert result.value_status[0,0] == result.gradient_status[0,0] == Status.UNQUALIFIED
    assert np.isnan(result.total[0])


def test_replaced_parameter_selection_cannot_bypass_checked_domain(monkeypatch):
    knot = type('Spline', (), {'x':jnp.asarray([1e-8,.01])})()
    monkeypatch.setattr(photon, '_tables', lambda _: {(2112,12):knot})
    charged_spec = spec('res-default', need_assets=False)
    charged = compile_model(charged_spec, interaction=CHARGED, observable=photon.RES_POINT)
    coh = compile_model(spec('coh'), interaction=COHERENT, observable=photon.COH_POINT)
    for model, selection, parameters, points in (
            (charged, ('Xsec-Wmin',), charged_spec['parameters'], [[1e5,.2,.35]]),
            (charged, ('Q2Grid-Min','Q2Grid-Min'), charged_spec['parameters'], [[1e5,.2,.35]]),
            (coh, ('mass_w',), {}, [[1e5,.2,.1,.1]])):
        def unexpected_prediction(*args):
            raise AssertionError('The selection guard must precede prediction')

        altered = replace(model, free_parameters=selection, prediction_kernel=unexpected_prediction)
        with pytest.raises(ValueError, match='unique active owning'):
            altered.jacobian(parameters, points)
        with pytest.raises(ValueError, match='unique active owning'):
            altered.jvp(parameters, points, [1.]*len(selection))
        with pytest.raises(ValueError, match='unique active owning'):
            altered.vjp(parameters, points, [1.])

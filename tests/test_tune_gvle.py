import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import tune_gvle as model, ibd, leptonic
from genie_diff_scanner.core.contracts import Status


def parameters():
    return {'ibd': dict(zip(ibd.KEYS, (.227780466682, -1.267, .99, .84, 2.793, -1.913042))),
            'nue': {'WeinbergAngle': .501716712132}}


def test_native_component_measure_axes_and_independent_coordinates():
    p = parameters()
    result = model.native_totals(p, .02, order=16)
    expected = np.array([ibd.strumia_vissani_integral(p['ibd'], .02, order=16),
                         leptonic.nu_electron_native_total(p['nue'], .02, probe=-12)])
    np.testing.assert_allclose(result.values, expected, rtol=1e-15)
    np.testing.assert_allclose(result.total, expected.sum(), rtol=1e-15)
    assert result.values.shape == (2,) and np.isnan(result.errors).all()
    batch = model.native_totals(p, jnp.array([.005, .02, .08]), order=16)
    assert batch.values.shape == (2, 3) and batch.total.shape == (3,)
    f = lambda angle: model.native_totals(p | {'nue': {'WeinbergAngle': angle}}, .02, order=16).values
    deriv = jax.jit(jax.jacfwd(f))(p['nue']['WeinbergAngle'])
    assert deriv[0] == 0 and deriv[1] != 0 and np.isfinite(deriv).all()


def test_invalid_required_child_cannot_be_hidden_by_zero_or_sum(monkeypatch):
    p = parameters()
    bad = p | {'ibd': p['ibd'] | {'QEL-Ma': jnp.nan}}
    result = model.native_totals(bad, .02, order=4)
    assert np.all(result.value_status == Status.INVALID_INPUT) and np.isnan(result.total)
    monkeypatch.setattr(ibd, 'strumia_vissani_integral', lambda *a, **k: jnp.asarray(jnp.nan))
    result = model.native_totals(p, .02, order=4)
    assert result.value_status[0] == Status.UNQUALIFIED and np.isnan(result.total)
    assert result.value_status[1] == Status.OK


def test_literal_driver_clamp_and_structural_recipe_guard(monkeypatch):
    p = parameters()
    monkeypatch.setattr(ibd, 'strumia_vissani_integral', lambda *a, **k: jnp.asarray(-1.))
    result = model.native_totals(p, .02)
    assert result.values[0] == 0 and result.value_status[0] == Status.PHYSICAL_ZERO
    assert result.total == result.values[1]
    for args in ({'target': 2212}, {'target': 1000060120}, {'probe': 12}):
        with pytest.raises(ValueError): model.native_totals(p, .02, **args)
    with pytest.raises(ValueError): model.native_totals(p | {'extra': {}}, .02)

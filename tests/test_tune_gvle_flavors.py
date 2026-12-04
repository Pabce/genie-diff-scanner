import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import tune_gvle_flavors as model, tune_gvle, ibd
from genie_diff_scanner.core.contracts import Status


def parameters():
    return {'ibd': dict(zip(ibd.KEYS, (.227780466682, -1.267, .99, .84, 2.793, -1.913042))),
            'nue': {'WeinbergAngle': .501716712132}}


def test_accepted_antinue_is_exactly_preserved():
    p=parameters();e=jnp.array([.005,.02,.08])
    old=tune_gvle.native_totals(p,e,order=8)
    new=model.native_totals(p,e,probe=-12,order=8)
    for a,b in zip(old,new):np.testing.assert_array_equal(a,b)


def test_positive_flavors_have_no_ibd_consumer_or_row():
    p={'nue': parameters()['nue']}
    values=[]
    for probe in (12,14,16):
        result=model.native_totals(p,jnp.array([.005,.02,.08]),probe=probe)
        assert result.values.shape==(1,3) and np.all(result.value_status==Status.OK)
        np.testing.assert_array_equal(result.total,result.values[0])
        values.append(np.asarray(result.values))
        with pytest.raises(ValueError):model.native_totals(parameters(),.02,probe=probe)
    np.testing.assert_array_equal(values[1],values[2])
    assert np.all(values[0]>values[1])


def test_rejected_required_ibd_is_unsupported_and_total_not_closed():
    for probe in (-14,-16):
        p={'nue': parameters()['nue']}
        result=jax.jit(lambda angle:model.native_totals({'nue':{'WeinbergAngle':angle}},jnp.array([.005,.02,.08]),probe=probe))(p['nue']['WeinbergAngle'])
        assert result.values.shape==(2,3)
        assert np.all(result.value_status[0]==Status.UNSUPPORTED)
        assert np.all(result.gradient_status[0]==Status.UNSUPPORTED)
        assert np.isnan(result.values[0]).all() and np.isnan(result.total).all()
        assert np.all(result.value_status[1]==Status.OK) and np.isfinite(result.values[1]).all()
        with pytest.raises(ValueError):model.native_totals(parameters(),.02,probe=probe)


def test_invalid_electron_inputs_and_unqualified_failure(monkeypatch):
    bad={'nue':{'WeinbergAngle':jnp.nan}}
    result=model.native_totals(bad,.02,probe=14)
    assert result.value_status[0]==Status.INVALID_INPUT and np.isnan(result.total)
    monkeypatch.setattr(model.leptonic,'nu_electron_native_total',lambda *a,**k:jnp.nan)
    result=model.native_totals({'nue':parameters()['nue']},.02,probe=14)
    assert result.value_status[0]==Status.UNQUALIFIED and np.isnan(result.total)
    for kwargs in ({'probe':11},{'target':2212}):
        with pytest.raises(ValueError):model.native_totals(parameters(),.02,**kwargs)

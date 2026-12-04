"""Versioned finite-result guard tests; prior raw qualification tests unchanged."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import pytest
from genie_diff_scanner.models import dark_dis_integrals as model
from genie_diff_scanner.core.contracts import Prediction,Status

@pytest.mark.parametrize('child_value,expected_status',[(1e308,Status.NONCONVERGED),(0.,Status.PHYSICAL_ZERO)])
def test_finite_child_and_weight_sum_guard(monkeypatch,child_value,expected_status):
    monkeypatch.setattr(model,'nodes',lambda *args,**kwargs:(jnp.array([.2]),jnp.array([.2]),jnp.array([1e308]),jnp.asarray(True)))
    monkeypatch.setattr(model.dark_dis,'prediction',lambda *args,**kwargs:Prediction(jnp.array([child_value]),jnp.array([Status.OK]),jnp.array([Status.UNQUALIFIED]),jnp.array([jnp.nan])))
    result=jax.jit(lambda:model.integral(None,{},20.,w_bounds=(1.4,1.8),q2_bounds=(.5,1.2),hit_mass=.94,dark_mass=.1,neutron_mass=.94,photon_test_mass=1e-6,epsilon=1e-6))()
    assert result.value_status[0]==expected_status
    if expected_status==Status.NONCONVERGED:assert jnp.isnan(result.values[0])
    else:assert result.values[0]==0

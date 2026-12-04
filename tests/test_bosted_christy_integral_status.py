"""Integral child dispositions cannot be hidden by signed cancellation."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.core.contracts import Status
from genie_diff_scanner.models import bosted_christy_integrals as m,bosted_christy_xsec as point
from test_bosted_christy_integrals import geometry


def test_signed_child_cancellation_preserves_unqualified(monkeypatch):
    def signed(p,e,w,q,**kw):
        value=jnp.asarray(w)+jnp.zeros_like(jnp.asarray(q))-1.3
        return point.Result(value,jnp.where(value<0,Status.UNQUALIFIED,Status.OK),Status.UNQUALIFIED,jnp.nan)
    monkeypatch.setattr(point,'density',signed);p,kw=geometry();result=m.supported_box(p,**kw)
    np.testing.assert_allclose(result.value,.168,rtol=2e-13)
    assert result.value_status==Status.UNQUALIFIED


def test_invalid_child_cannot_become_valid_integral(monkeypatch):
    def invalid(p,e,w,q,**kw):
        value=jnp.ones_like(jnp.asarray(w)+jnp.asarray(q))
        return point.Result(value,jnp.where(jnp.asarray(w)>1.7,Status.INVALID_INPUT,Status.OK),Status.UNQUALIFIED,jnp.nan)
    monkeypatch.setattr(point,'density',invalid);p,kw=geometry();result=m.supported_box(p,**kw)
    assert result.value_status==Status.INVALID_INPUT and np.isnan(result.value)

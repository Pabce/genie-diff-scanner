import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models.apfel_zm_storage import narrow,pack


def test_rounding_has_no_straight_through_jvp_or_vjp():
    value=jnp.array([1+2**-26,1+2**-22,-.1])
    np.testing.assert_array_equal(narrow(value),np.asarray(value,dtype=np.float32).astype(float))
    _,tangent=jax.jvp(narrow,(value,),(jnp.ones_like(value),))
    adjoint=jax.grad(lambda v:jnp.sum(narrow(v)))(value)
    assert np.isnan(tangent).all() and np.isnan(adjoint).all()


def test_fresh_terminal_and_invalid_profile_are_explicit():
    values=jnp.ones((3,5))
    result=pack(values,terminal_policy='fresh_process_zero')
    assert result.shape==(4,4,4,2,3)
    assert np.asarray(result[-1]).sum()==0
    assert np.asarray(result[:,:,1]).sum()==0
    assert np.isnan(pack(values.at[0,0].set(jnp.nan),terminal_policy='fresh_process_zero')).all()
    with pytest.raises(ValueError):
        pack(values,terminal_policy='unspecified')

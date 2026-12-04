import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.core.contracts import Status
from genie_diff_scanner.models import nuclear_nieves_averaged_provider as model
from test_nuclear_nieves_coulomb import fixture


def test_native_undefined_on_shell_debug_branch_is_rejected():
    _,row,p,state,spec=fixture('OnShell')
    with pytest.raises(NotImplementedError,match='uninitialized'):
        model.differential_at_potential(p,state,spec,row['energy'],row['cosine'],row['phi'],potential=0.,radius=1.3)


def test_open_below_threshold_has_zero_derivative_and_active_invalid_table_is_invalid():
    _,_,p,state,spec=fixture()
    table={1000180400:jnp.asarray([.25,.26])}
    def evaluate(energy,table=table):
        return model.differential_at_potential(p,state,spec,energy,.6,.9,potential=jnp.nan,radius=1.3,
            do_coulomb=False,do_rpa=False,local_branch=False,table=table)
    result=evaluate(.0001)
    assert result.value_status[0]==Status.PHYSICAL_ZERO and result.values[0]==0
    assert result.gradient_status[0]==Status.UNQUALIFIED and np.isnan(result.errors[0])
    assert jax.grad(lambda e:evaluate(e).values[0])(.0001)==0
    bad=evaluate(.0001,{1000180400:jnp.asarray([.25,jnp.nan])})
    assert bad.value_status[0]==Status.INVALID_INPUT and np.isnan(bad.values[0])

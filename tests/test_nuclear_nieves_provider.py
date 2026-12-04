import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.core.contracts import Status
from genie_diff_scanner.models import nuclear_nieves_provider as model,nuclear_nieves_coulomb as coulomb,nuclear_nieves_medium as medium,nuclear_nieves as plain
from test_nuclear_nieves_coulomb import fixture


def test_local_provider_recovers_sealed_explicit_potential():
    meta,row,p,state,spec=fixture();args=(p,state,spec,row['energy'],row['cosine'],row['phi'])
    for rpa in (False,True):
        options=dict(potential=-.01,radius=row['radius'],relative_q_shift=.05,do_rpa=rpa,hbarc=meta['pauli_hbarc'])
        actual=model.differential_at_potential(*args,**options)
        expected=coulomb.differential_at_potential(*args,**options)
        np.testing.assert_array_equal(actual.values,expected.values)
        np.testing.assert_array_equal(actual.value_status,expected.value_status)
        assert actual.values.shape==(1,) and np.isnan(actual.errors[0])
        assert actual.gradient_status[0]==Status.UNQUALIFIED


def test_coulomb_off_preserves_native_inactive_potential_and_sealed_profiles():
    meta,row,p,state,spec=fixture();args=(p,state,spec,row['energy'],row['cosine'],row['phi'])
    for rpa in (False,True):
        actual=model.differential_at_potential(*args,potential=jnp.nan,radius=row['radius'],do_coulomb=False,do_rpa=rpa,hbarc=meta['pauli_hbarc'])
        expected=medium.differential(*args,radius=row['radius'],hbarc=meta['pauli_hbarc']) if rpa else plain.differential(*args,lindhard_kf_initial=row['lindhard_kf_initial'],lindhard_kf_final=row['lindhard_kf_final'])
        np.testing.assert_allclose(actual.values,expected.values,rtol=3e-13)
        assert actual.value_status[0]==expected.value_status[0]


def test_active_invalid_table_cannot_hide_in_physical_zero_but_on_shell_ignores_it():
    meta,row,p,state,spec=fixture()
    malformed={1000180400:jnp.array([.25,jnp.nan])}
    result=model.differential_at_potential(p,state,spec,.0001,.6,.9,potential=0.,radius=1.3,local_branch=False,table=malformed)
    assert result.value_status[0]==Status.INVALID_INPUT and np.isnan(result.values[0])
    _,row,p,state,spec=fixture('OnShell');args=(p,state,spec,row['energy'],row['cosine'],row['phi'])
    actual=model.differential_at_potential(*args,potential=-.01,radius=jnp.nan,local_branch=False,table=malformed)
    expected=coulomb.differential_at_potential(*args,potential=-.01,radius=jnp.nan)
    np.testing.assert_array_equal(actual.values,expected.values)

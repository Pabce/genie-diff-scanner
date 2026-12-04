import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import nuclear_nieves_fermi as model
from genie_diff_scanner.models.nuclear_general import Target

H=.19732698040000002
C=1000060120;O=1000080160


def test_native_species_order_and_closest_z_tie_are_live():
    def call(values,neutron):
        table={C:values[:2],O:values[2:]}
        r=model.resolve(Target(14,7,neutron),1.3,local_branch=False,hbarc=H,table=table)
        return jnp.asarray((r.kf_initial,r.kf_final))
    values=jnp.asarray((.22,.24,.26,.28))
    np.testing.assert_array_equal(jax.jit(lambda v:call(v,True))(values),[.24,.22])
    np.testing.assert_array_equal(call(values,False),[.22,.24])
    np.testing.assert_array_equal(jax.jacfwd(lambda v:call(v,True))(values),[[0,1,0,0],[1,0,0,0]])
    exact=model.resolve(Target(16,8,True),1.3,local_branch=False,hbarc=H,table={C:values[:2],O:values[2:]})
    assert exact.selected_table_key==O and exact.kf_initial==.28 and exact.kf_final==.26


def test_table_pair_is_radius_independent_but_rpa_density_is_local():
    table={C:jnp.asarray((.22,.24))};target=Target(12,6,True)
    def fn(radius):
        r=model.resolve(target,radius,local_branch=False,hbarc=H,table=table)
        return jnp.asarray((r.density,r.central_density,r.kf_initial,r.kf_final,r.symmetric_kf))
    derivative=np.asarray(jax.jacfwd(fn)(1.3))
    assert derivative[0]!=0 and derivative[4]!=0
    np.testing.assert_array_equal(derivative[1:4],np.zeros(3))
    local=model.resolve(target,1.3,local_branch=True,hbarc=H,table={C:(jnp.nan,jnp.nan)})
    assert local.valid and local.selected_table_key==0
    np.testing.assert_allclose([local.kf_initial,local.kf_final],[local.symmetric_kf]*2,rtol=3e-15)


def test_invalid_selected_inputs_do_not_become_finite_medium():
    target=Target(12,6,True)
    for radius,h,table in [(jnp.inf,H,{C:(.2,.2)}),(1.3,0.,{C:(.2,.2)}),(1.3,H,{C:(jnp.inf,.2)}),(1.3,H,{C:(.2,-.1)})]:
        r=model.resolve(target,radius,local_branch=False,hbarc=h,table=table)
        assert not r.valid and np.isnan(np.asarray(r[:5])).all()
    with pytest.raises(ValueError):model.resolve(target,1.3,local_branch=False,hbarc=H)
    with pytest.raises(TypeError):model.resolve(target,1.3,local_branch=1,hbarc=H)

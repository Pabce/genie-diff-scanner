"""Channel accounting and invalid-versus-zero checks for slow-rescaling charm."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import charm_slow as model
from genie_diff_scanner.core import Current,Target
from test_res_dis import grid

P={'charm':{'Charm-Mass':1.3,'CKM-Vcd':.225,'CKM-Vcs':.973},'pdf':{}}
OPTIONS=dict(target=Target(1000060120,12,6),hit_pdg=2212,probe_pdg=14,mass=.938272081,lepton_mass=.1056583745)


def call(p=P,e=20.,x=.12,y=.6,**options):
    return model.slow_rescaling_dxy(grid(),p,e,x,y,**(OPTIONS|options))


def test_all_selected_quark_channels_recover_inclusive_for_both_signs():
    for probe in (14,-14):
        selected=sum(call(probe_pdg=probe,hit_quark=q) for q in ((1,False),(1,True),(-1,True),(3,True),(-3,True)))
        np.testing.assert_allclose(selected,call(probe_pdg=probe),rtol=2e-14,atol=1e-30)
        assert call(probe_pdg=probe,hit_quark=(2,False))==0
        assert call(probe_pdg=probe,current=Current.NC)==0


def test_free_bit_removes_only_species_multiplicity():
    np.testing.assert_allclose(call(),6*call(assume_free_nucleon=True),rtol=2e-14)


def test_invalid_parameters_are_not_empty_support():
    assert call(e=.2)==0
    assert np.isnan(call(p={'charm':P['charm']|{'Charm-Mass':jnp.nan},'pdf':{}},e=.2))


def test_compiled_zero_support_preserves_finite_forward_reverse_products():
    points=jnp.asarray([[.1,.2,.5],[20.,0.,.3],[20.,.2,0.],[20.,1.,.6]])
    fn=jax.jit(lambda p:jax.vmap(lambda row:call(p,e=row[0],x=row[1],y=row[2]))(points))
    np.testing.assert_array_equal(fn(P),np.zeros(4))
    for transform in (jax.jacfwd,jax.jacrev):
        for leaf in jax.tree_util.tree_leaves(transform(fn)(P)):np.testing.assert_array_equal(leaf,np.zeros_like(leaf))

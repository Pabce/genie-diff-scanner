"""Distinct fresh-native-total flags, child signs and no implicit caller bits."""
import copy
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.core import Current
from genie_diff_scanner.models import dis_native_total as total
from test_dis_general import P,C12,qpm
from test_res_dis import grid


def profile(p=P,e=100.,x=.12,y=.6,**opts):
    kw=dict(target=C12,hit_pdg=2212,probe_pdg=11,current=Current.EM,mass=.938272081,lepton_mass=.0005109989461)
    kw.update(opts)
    return total.qpm_fresh_integrand(grid(),p,e,x,y,**kw)


def test_em_child_retains_valence_for_both_charged_lepton_signs():
    p=copy.deepcopy(P);p['xsec']['DIS-EM-XSecScale']=0.
    # Signed PDF alterations are not needed: isolate the child using the
    # difference from the direct no-nuclear density before its tiny subtraction.
    normal=lambda p:qpm(p,e=100.,current=Current.EM,probe_pdg=11,lepton_mass=.0005109989461,no_nuclear_correction=True)
    removed=normal(P)-profile(P)
    assert removed>0
    np.testing.assert_array_equal(profile(P,probe_pdg=-11),profile(P))
    derivative=jax.grad(lambda p:profile(p))(P)
    assert derivative['charm']['CKM-Vcd']<0 and derivative['charm']['CKM-Vcs']<0
    assert profile(p)==0 and jax.grad(lambda p:profile(p))(p)['xsec']['DIS-EM-XSecScale']==0


@pytest.mark.parametrize('current',(Current.CC,Current.NC))
def test_weak_total_integrand_matches_direct_no_nuclear_density(current):
    opts=dict(current=current,probe_pdg=-14,lepton_mass=.1056583745 if current==Current.CC else 0.)
    np.testing.assert_array_equal(profile(P,**opts),qpm(P,e=100.,no_nuclear_correction=True,**opts))


def test_control_bits_are_not_inherited_and_invalid_input_is_not_physical_zero():
    with pytest.raises(TypeError):profile(assume_free_nucleon=True)
    with pytest.raises(TypeError):profile(no_nuclear_correction=False)
    assert jnp.isnan(profile(x=-.1))
    assert profile(x=0.)==0
    batch=jax.jit(jax.vmap(lambda p,x:profile(p,x=x),in_axes=(None,0)))
    derivative=jax.jacrev(lambda p:batch(p,jnp.array([0.,1.])))(P)
    for leaf in jax.tree_util.tree_leaves(derivative):np.testing.assert_array_equal(leaf,jnp.zeros_like(leaf))

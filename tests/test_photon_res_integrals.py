import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import photon_res_integrals as model
from genie_diff_scanner.models.high_energy_born import Constants
from genie_diff_scanner.numerics.genie_spline import prepare
C=Constants(1.16639e-5,80.385,91.1876,2.085,2.4952)
P={'Xsec-Wmin':2.,'Q2Grid-Min':1.,'XGrid-Min':1e-8}
S=prepare(jnp.geomspace(1e-9,1.,20),jnp.ones(20))

def rule(p=P,**kw):
    opts=dict(hit_mass=.938,outgoing_mass=.000511,outgoing_pdg=11,constants=C)
    opts.update(kw)
    return model.nodes(S,p,1e5,**opts)

def test_rectangular_measure_and_live_edges():
    _,_,w,valid,supported=rule();assert valid and supported
    np.testing.assert_allclose(jnp.sum(w),.9*.15,rtol=2e-14)
    f=lambda hi:jnp.sum(rule(n1_bounds=(-.5,hi))[2])
    np.testing.assert_allclose(jax.grad(f)(.4),.15,rtol=2e-14)

def test_active_x_cut_has_live_moving_boundary():
    p={**P,'XGrid-Min':3e-4};span=np.log(2e5*.938);cut=(np.log(3e-4)+span)/span
    expected=.9*(.45-cut);f=lambda x:jnp.sum(rule({**p,'XGrid-Min':x})[2])
    np.testing.assert_allclose(f(3e-4),expected,rtol=2e-14)
    np.testing.assert_allclose(jax.grad(f)(3e-4),-.9/(3e-4*span),rtol=2e-14)

def test_pion_mass_cut_is_live_without_added_threshold():
    p={**P,'Xsec-Wmin':8.};f=lambda w:jnp.sum(rule({**p,'Xsec-Wmin':w},outgoing_pdg=211,outgoing_mass=.13957)[2])
    span=np.log(2e5*.938)
    np.testing.assert_allclose(jax.grad(f)(8.),-.9*2/(8.*span),rtol=2e-14)

def test_empty_cut_and_invalid_domain_are_distinct():
    _,_,w,valid,supported=rule({**P,'XGrid-Min':.9});assert valid and supported and jnp.sum(w)==0
    _,_,_,valid,_=rule(n2_bounds=(.5,.3));assert not valid

def test_pole_or_mass_branch_is_unsupported_not_truncated():
    _,_,w,valid,supported=rule({**P,'Q2Grid-Min':.1},n2_bounds=(0.,.1));assert valid and not supported and jnp.sum(w)==0
    _,_,_,valid,supported=rule(outgoing_mass=100.);assert valid and not supported

def test_schema_and_discrete_rule_requirements():
    with pytest.raises(ValueError):rule(n1_order=1)
    with pytest.raises(ValueError):rule(n2_bounds=(.3,))

import jax
jax.config.update('jax_enable_x64',True)
import numpy as np
from genie_diff_scanner.models import strange_kaon as density,strange_kaon_projection as model
C=density.Constants(1.16639e-5,.939565413,.938272081,.493677,.497611,1.197449,1.192642,1.115683,.547862,.134977,.13957)

def test_boosted_bounds_saturate_literal_native_recoil_cosine():
    for reaction in ('NN','NP','PP'):
        mass=C.proton_mass if reaction=='PP'else C.neutron_mass
        b=model.support(2.,.6,.96,reaction=reaction,hit_mass=mass,lepton_mass=.105658,constants=C)
        assert b.valid and b.nonempty and b.supported
        for t in (b.lower,b.upper):
            ctx,_,early,_=density.geometry(2.,.6,t,.96,reaction=reaction,hit_mass=mass,lepton_mass=.105658,constants=C)
            assert not early
            np.testing.assert_allclose(abs(ctx['angkq']),1.,rtol=2e-13)
        for f in (.1,.5,.9):
            _,_,early,feasible=density.geometry(2.,.6,b.lower+(b.upper-b.lower)*f,.96,reaction=reaction,hit_mass=mass,lepton_mass=.105658,constants=C)
            assert not early and feasible

def test_live_support_energy_derivative_and_np_event_mass():
    args=dict(reaction='NP',hit_mass=C.neutron_mass,lepton_mass=.105658,constants=C)
    fn=lambda e:model.support(e,.6,.96,**args).upper
    step=1e-5;fd=(fn(2.+step)-fn(2.-step))/(2*step)
    np.testing.assert_allclose(jax.grad(fn)(2.),fd,rtol=2e-9)
    b=model.support(2.,.6,.96,**args)
    ctx,_,_,_=density.geometry(2.,.6,b.upper,.96,**args)
    assert ctx['am']==C.neutron_mass

def test_invalid_empty_and_singular_projection_domains_are_distinct():
    args=dict(reaction='NN',hit_mass=C.neutron_mass,lepton_mass=.105658,constants=C)
    assert not model.support(2.,-.1,.96,**args).valid
    b=model.support(.2,.1,.96,**args);assert b.valid and not b.nonempty and b.supported
    b=model.support(2.,0.,.96,**args);assert b.valid and b.nonempty and not b.supported
    b=model.support(2.,.6,1.,**args);assert b.valid and b.nonempty and not b.supported


def test_finite_inputs_with_derived_overflow_do_not_become_empty_zero():
    large=C._replace(neutron_mass=1e150,proton_mass=1e150,kaon_charged_mass=.5e150)
    b=model.support(3e150,.6e150,.96,reaction='NN',hit_mass=1e150,lepton_mass=.1e150,constants=large)
    assert b.valid and not b.supported and not b.nonempty

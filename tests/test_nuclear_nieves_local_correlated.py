"""Preserve the exact moving acceptance and completed-bin moments."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from genie_diff_scanner.models import nuclear_general as nuclear
from genie_diff_scanner.models import nuclear_nieves_local_correlated as correlated

jax.config.update('jax_enable_x64', True)
TARGET = nuclear.Target(12, 6, True)
SPEC = nuclear.HistogramSpec.at(1.)
MASS = .939565
HBARC = .1973269804


def child(values):
    src, offset = values
    return SimpleNamespace(selection=SimpleNamespace(algorithm=SimpleNamespace(name='genie::LocalFGM')),
        parameters=SimpleNamespace(momentum=nuclear.LocalParameters(1.,.7,src),removal=offset,
                                   src_removal_sigma=.1),
        target=TARGET,spec=SPEC,flags=dict(momentum_dependent=True,force_positive=True))


def test_clipped_uniform_bin_and_full_panels_have_exact_live_moments():
    radius = .8
    centre = jnp.asarray([.2,.02])

    def compressed(values):
        state = correlated.conditional_rule(child(values),radius,initial_mass=MASS,hbarc=HBARC,
                                            panels=12,order=4,momentum_contacts=(.1,.2))
        return jnp.asarray([state.normalization,jnp.sum(state.weights),state.weights@state.momentum,
                           state.weights@(state.momentum**2)]), state.valid

    def literal(values):
        local = child(values)
        kf = nuclear.local_fermi_momentum(radius,TARGET,hbarc=HBARC)
        source = nuclear.local_histogram(local.parameters.momentum,kf,SPEC)
        low,high,mass,acceptance = nuclear.positive_removal_histogram(
            source,kf,MASS,local.parameters.removal,momentum_dependent=True)
        return jnp.asarray([acceptance,jnp.sum(mass),mass@((low+high)/2.),
                            mass@((low*low+low*high+high*high)/3.)])

    result,ok = compressed(centre)
    assert ok and 0.<result[0]<1.
    np.testing.assert_allclose(result,literal(centre),atol=1e-15,rtol=1e-14)
    jac = jax.jit(jax.jacfwd(lambda x:compressed(x)[0]))(centre)
    np.testing.assert_allclose(jac,jax.jacfwd(literal)(centre),atol=5e-13,rtol=5e-13)


def test_finite_empty_stock_mechanism_retains_correlated_atom():
    radius = 3*1.4*12**(1/3)
    state = correlated.conditional_rule(child(jnp.asarray([0.,.02])),
        radius,initial_mass=MASS,hbarc=HBARC,panels=12,order=4)
    assert state.valid
    assert int(jnp.count_nonzero(state.weights))==1
    assert jnp.sum(state.weights)==1. and state.weights@state.momentum==0.
    kf = nuclear.local_fermi_momentum(radius,TARGET,hbarc=HBARC)
    removal = nuclear.local_removal_energy(0.,kf,MASS,.02,momentum_dependent=True)
    np.testing.assert_allclose(state.weights@state.removal,removal,atol=1e-16,rtol=0.)


def test_raw_owner_rejects_invalid_source_before_harmless_quadrature(monkeypatch):
    from genie_diff_scanner.core.contracts import Status
    from genie_diff_scanner.models import nuclear_binding_domain as binding, nuclear_measure as measure
    from genie_diff_scanner.models import nuclear_nieves_local_shape as shape
    from genie_diff_scanner.models import nuclear_nieves_total as total, nuclear_qel_com as com

    law=measure.VertexRule(jnp.asarray([.8]),jnp.ones(1),jnp.asarray(1.),
                           jnp.asarray(True),jnp.asarray(False))
    monkeypatch.setattr(shape,'refined_vertex_rule',lambda *args,**kwargs:law)
    cert=binding.BindingDomain(False,False,True,.5,-1.)
    monkeypatch.setattr(binding,'local_correlated_remnant_domain',lambda *args,**kwargs:cert)
    monkeypatch.setattr(correlated,'fixed_radius',lambda *args,**kwargs:total._status(jnp.asarray(1.),True))
    local=child(jnp.asarray([.2,.02]))
    cfg=total.NativeConfig(do_coulomb=False,do_rpa=False)
    state=com.State(jnp.zeros(3),.02,11.1748631,0.,0.,0.,0.,0.)
    spec=com.Spec(TARGET,14,'UseNuclearModel',True)
    options=dict(config=cfg,radial_order=1,central_order=6,state_panels=12,state_order=6,
        transfer_orders=(32,32,12),atom_rule=total.Rule(),relative_q_shift=.03,
        initial_mass=MASS,final_mass=.938272,lepton_mass=.105658,gf=1.16639e-5,
        pion_mass=.13957,q2_min=.0001,hbarc=HBARC)
    at=lambda model,controls,**updates:correlated.ordinary_integral(
        {},state,spec,1.,model,controls=controls,**dict(options,**updates))
    assert at(local,total.Controls()).value_status[0]==Status.OK
    assert at(local,total.Controls(vertex_r0=jnp.nan)).value_status[0]==Status.INVALID_INPUT
    assert at(local,total.Controls(),initial_mass=-1.).value_status[0]==Status.INVALID_INPUT
    local.parameters.src_removal_sigma=0.
    assert at(local,total.Controls()).value_status[0]==Status.INVALID_INPUT

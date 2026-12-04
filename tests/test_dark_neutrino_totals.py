import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import dark_neutrino as density,dark_neutrino_totals as model
from genie_diff_scanner.core import Target,Status

P={'Dark-KineticMixing':.002,'Dark-Alpha':.1,'Dark-NeutrinoMass':.42,
   'Dark-MediatorMass':.03,'Dark-Mixings2':jnp.array([.001,.002,.003,.8])}
OPTS=dict(target=Target(1000060120,12,6),target_mass=11.17486,probe_pdg=14,
          force_unitarity=False,alpha_em=1/137.035999,fm_unit=5.06773)


def test_unchecked_shared_interior_preserves_ordinary_density():
    eo=1.-.1/(2*OPTS['target_mass'])
    ordinary=density.prediction(P,1.,eo,pdg_dark_mass=.42,**OPTS)
    assert ordinary.value_status[0]==Status.OK
    np.testing.assert_allclose(model.unchecked_density(P,1.,eo,**OPTS),ordinary.values[0],rtol=2e-15)


def test_pdg_threshold_and_integration_mass_are_distinct_consumers():
    opts=dict(**OPTS,pdg_dark_mass=.4,integrator_mass=.35,native_xsec_unit=1.)
    first=model.native_default_total(P,1.,**opts)
    assert first.value_status[0]==Status.OK
    assert first.gradient_status[0]==Status.UNQUALIFIED
    same=model.native_default_total(P,1.,**{**opts,'pdg_dark_mass':.6})
    assert np.array_equal(first.values,same.values)
    assert model.native_default_total(P,.3,**opts).value_status[0]==Status.PHYSICAL_ZERO
    assert model.native_default_total(P,1.,**{**opts,'integrator_mass':2.}).value_status[0]==Status.UNSUPPORTED
    changed=model.native_default_total(P,1.,**{**opts,'integrator_mass':.36})
    assert changed.value_status[0]==Status.OK and not np.array_equal(first.values,changed.values)


def test_literal_rule_keeps_units_and_invalid_status():
    opts=dict(**OPTS,pdg_dark_mass=.4,integrator_mass=.35)
    a=model.native_default_total(P,1.,native_xsec_unit=1.,**opts)
    b=model.native_default_total(P,1.,native_xsec_unit=.01,**opts)
    np.testing.assert_allclose(a.values,b.values,rtol=3e-15)
    invalid=model.native_default_total(P,.1,native_xsec_unit=-1.,**opts)
    assert invalid.value_status[0]==Status.INVALID_INPUT and jnp.isnan(invalid.values[0])


def test_distinct_model_and_integrator_mass_derivatives():
    def fn(v):
        pars={**P,'Dark-NeutrinoMass':v[0]}
        return model.native_default_total(pars,1.,pdg_dark_mass=v[2],integrator_mass=v[1],native_xsec_unit=1.,**OPTS).values[0]
    v=jnp.array([.42,.35,.4]);direction=jnp.array([.03,-.02,.01]);grad=jax.grad(fn)(v);_,jvp=jax.jvp(fn,(v,),(direction,))
    assert jnp.isfinite(grad).all() and grad[2]==0 and grad[0]!=0 and grad[1]!=0
    np.testing.assert_allclose(jvp,jnp.vdot(grad,direction),rtol=1e-10)
    h=1e-4;fd=(fn(v-2*h*direction)-8*fn(v-h*direction)+8*fn(v+h*direction)-fn(v+2*h*direction))/(12*h)
    np.testing.assert_allclose(jvp,fd,rtol=2e-6)

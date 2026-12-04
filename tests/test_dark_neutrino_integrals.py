import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models.dark_neutrino_integrals import nodes,prediction
from genie_diff_scanner.core import Target,Status


def test_exact_measure_and_live_edges():
    def fn(bounds):
        _,w,valid,supported=nodes(4.,target_mass=11.2,dark_mass=.42,mediator_mass=.03,q2_bounds=bounds,order=32)
        return jnp.sum(w)
    bounds=jnp.asarray([.02,.2]);np.testing.assert_allclose(fn(bounds),(.2-.02)/(2*11.2),rtol=1e-13)
    np.testing.assert_allclose(jax.grad(fn)(bounds),[-1/(2*11.2),1/(2*11.2)],rtol=1e-13)


def test_threshold_empty_and_input_distinction():
    for energy in (.1,.42):
        _,w,valid,supported=nodes(energy,target_mass=11.2,dark_mass=.42,mediator_mass=.03)
        assert bool(valid) and bool(supported) and float(jnp.sum(w))==0
    _,w,valid,_=nodes(4.,target_mass=11.2,dark_mass=.42,mediator_mass=.03,q2_bounds=(.2,.1));assert not bool(valid)
    _,w,valid,supported=nodes(4.,target_mass=11.2,dark_mass=.42,mediator_mass=.03,q2_bounds=(.2,.2));assert bool(valid) and bool(supported) and float(jnp.sum(w))==0


def test_shared_mass_contract_and_analytic_scale():
    p={'Dark-KineticMixing':.002,'Dark-Alpha':.2,'Dark-NeutrinoMass':.42,'Dark-MediatorMass':.03,'Dark-Mixings2':jnp.asarray([.1,.2,.3,.4])}
    opts=dict(target=Target(1000060120,12,6),target_mass=11.2,probe_pdg=14,force_unitarity=False,alpha_em=1/137.,fm_unit=5.0677,q2_bounds=(.02,.2))
    fn=lambda alpha:prediction(dict(p,**{'Dark-Alpha':alpha}),4.,**opts).values[0]
    value=fn(.2);assert value>0;assert prediction(p,4.,**opts).value_status[0]==Status.OK;np.testing.assert_allclose(jax.grad(fn)(.2),value/.2,rtol=1e-13)
    r=prediction(p,4.,pdg_dark_mass=.4,**opts);assert r.value_status[0]==Status.UNSUPPORTED and jnp.isnan(r.values[0])


def test_invalid_controls_cannot_hide_below_threshold():
    p={'Dark-KineticMixing':.002,'Dark-Alpha':jnp.nan,'Dark-NeutrinoMass':.42,'Dark-MediatorMass':.03,'Dark-Mixings2':jnp.asarray([.1,.2,.3,.4])}
    opts=dict(target=Target(1000060120,12,6),target_mass=11.2,probe_pdg=14,force_unitarity=False,alpha_em=1/137.,fm_unit=5.0677)
    r=prediction(p,.1,**opts);assert r.value_status[0]==Status.INVALID_INPUT and jnp.isnan(r.values[0])
    p['Dark-Alpha']=.2;r=prediction(p,.1,**opts);assert r.value_status[0]==Status.PHYSICAL_ZERO and r.values[0]==0

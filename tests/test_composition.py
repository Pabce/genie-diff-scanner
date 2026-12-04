import json
from pathlib import Path
import dataclasses
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest

from genie_diff_scanner.core.contracts import Current,Interaction,Target,Status
from genie_diff_scanner.core.compiled import compile_model
from genie_diff_scanner.core.composition import compile_sum

ROOT=Path(__file__).resolve().parents[1]
SPEC=json.loads((ROOT/'config/anomaly-gamma.json').read_text())
DATA=json.loads((ROOT/'audit/full-port-execution-2026-10-31/anomaly-gamma/qualification-v2/fixtures.json').read_text())


def components():
    return {label:compile_model(SPEC,interaction=Interaction(14,Current.NC,Target(1000180400,40,18),'AMNuGamma',hit),observable='total')
            for label,hit in [('proton',2212),('neutron',2112)]}


def test_native_species_sum_and_explicit_shared_parameter_operators():
    models=components();bindings={label:{'AMNuGamma-Gw':'shared_Gw'} for label in models}
    model=compile_sum(models,required_components=('proton','neutron'),parameter_bindings=bindings)
    energies=[.02,.2,.5];p={'shared_Gw':20.};points=np.array(energies)[:,None]
    expected=[sum(v for r,v in zip(DATA['rows'],DATA['native']) if r[0]==1000180400 and r[2]==14 and r[3]==e and r[4]==0) for e in energies]
    result=model.evaluate(p,points)
    np.testing.assert_allclose(result.total,expected,rtol=8e-14,atol=1e-40)
    np.testing.assert_allclose(result.values[0]*22,result.values[1]*18,rtol=1e-14)
    assert not model.native_tune_qualified
    jac=model.jacobian(p,points);value,jvp=model.jvp(p,points,[.2]);_,vjp=model.vjp(p,points,[1.,-2.,3.])
    np.testing.assert_allclose(jvp,.2*jac[:,0],rtol=1e-13)
    np.testing.assert_allclose(vjp,jac.T@jnp.array([1.,-2.,3.]),rtol=1e-13)
    np.testing.assert_allclose(value,result.total,rtol=1e-14)


def test_equal_xml_names_are_independent_until_explicitly_bound():
    model=compile_sum(components(),required_components=('proton','neutron'))
    assert len(model.parameter_names)==2
    p={('proton','AMNuGamma-Gw'):20,('neutron','AMNuGamma-Gw'):10}
    x=[[.2]];result=model.evaluate(p,x)
    np.testing.assert_allclose(result.values[0]/result.values[1],18/22*16,rtol=1e-14)
    assert model.jacobian(p,x).shape==(1,2)


def test_missing_duplicate_and_incompatible_components_fail():
    models=components()
    with pytest.raises(ValueError,match='required'):compile_sum({'proton':models['proton']},required_components=('proton','neutron'))
    with pytest.raises(ValueError,match='Duplicate'):compile_sum({'a':models['proton'],'b':models['proton']},required_components=('a','b'))
    bad=dataclasses.replace(models['neutron'],point_coordinates=('lab_energy',))
    with pytest.raises(ValueError,match='coordinates'):compile_sum({'proton':models['proton'],'neutron':bad},required_components=('proton','neutron'))
    with pytest.raises(ValueError,match='local XML'):compile_sum(models,required_components=tuple(models),parameter_bindings={k:{} for k in models})


def test_equal_integral_units_do_not_hide_different_bin_coordinates():
    spec=json.loads((ROOT/'config/free-ibd-strumia-vissani.json').read_text())
    state=Interaction(-12,Current.CC,Target(2212,1,1,'nucleon'),'IBD',2212)
    q=compile_model(spec,interaction=state,observable='Q2_bin')
    e=compile_model(spec,interaction=state,observable='lepton_energy_bin')
    assert q.measure.units==e.measure.units and q.point_coordinates!=e.point_coordinates
    with pytest.raises(ValueError,match='coordinates'):
        compile_sum({'q':q,'e':e},required_components=('q','e'))


def test_invalid_component_cannot_be_hidden_by_valid_sum():
    models=components();models['neutron']=dataclasses.replace(models['neutron'],kernel=lambda p,x:jnp.full(x.shape[0],jnp.nan))
    model=compile_sum(models,required_components=tuple(models))
    p={key:20. for key in model.parameter_names};result=model.evaluate(p,[[.2]])
    assert result.value_status[1,0]==Status.INVALID_INPUT and jnp.isnan(result.total[0])
    with pytest.raises(ValueError):model.jacobian(p,[[.2]])


def test_shared_vjp_cannot_cancel_component_refinement_errors():
    models=components()
    for i,label in enumerate(models):
        sign=1 if i==0 else -1
        models[label]=dataclasses.replace(models[label],
            kernel=lambda p,x:jnp.ones(x.shape[0])*(1+2*(p['AMNuGamma-Gw']-20)),
            coarse_kernel=lambda p,x,s=sign:jnp.ones(x.shape[0])*(1+(2+s)*(p['AMNuGamma-Gw']-20)))
    model=compile_sum(models,required_components=tuple(models),parameter_bindings={k:{'AMNuGamma-Gw':'Gw'} for k in models})
    p={'Gw':20.};points=[[.2]]
    assert model.evaluate(p,points).total[0]==2
    for operation in (lambda:model.jacobian(p,points),lambda:model.jvp(p,points,[1.]),lambda:model.vjp(p,points,[1.])):
        with pytest.raises(ValueError,match='refinement'):operation()


def test_bounded_identifiable_h3_synthetic_fit_uses_common_jacobian():
    models=components();model=compile_sum(models,required_components=tuple(models),parameter_bindings={k:{'AMNuGamma-Gw':'Gw'} for k in models})
    points=np.array([.02,.1,.2,.4])[:,None];truth={'Gw':17.};data=np.asarray(model.evaluate(truth,points).total)
    value=20.;history=[]
    for _ in range(7):
        p={'Gw':value};residual=np.asarray(model.evaluate(p,points).total)/data-1
        jac=np.asarray(model.jacobian(p,points))[:,0]/data
        step=-np.dot(jac,residual)/np.dot(jac,jac);value=float(np.clip(value+step,1.,30.));history.append(value)
    np.testing.assert_allclose(value,17.,rtol=2e-13)
    assert abs(history[-1]-17.)<abs(history[0]-17.)

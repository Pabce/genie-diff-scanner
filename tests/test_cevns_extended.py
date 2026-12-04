"""Full Patton chart, separate native Default and live flux checks."""
from dataclasses import replace
import json
from pathlib import Path

import jax
import numpy as np
import pytest

from genie_diff_scanner.core import Current, Interaction, Status, Target, compile_model, load_model_manifest
from genie_diff_scanner.core.cevns import UPPER
from genie_diff_scanner.core.cevns_extended import CEvNSExtendedNumerics, make_cevns_manifest
from genie_diff_scanner.models.cevns_extended import recoil

jax.config.update('jax_enable_x64', True)
ROOT=Path(__file__).resolve().parents[1]


def compile_profile(target=1000010020,observable='support_split_total',*,profile='converged',
                    upper=.2,flux=None,free_parameters=None,numerics=None,probe=-16):
    spec=make_cevns_manifest(target,numerical_profile=profile,upper_multiplier=upper,flux=flux)
    interaction=Interaction(probe,Current.NC,Target(target,target//10%1000,target//10000%1000),'CEvNS')
    return compile_model(spec,interaction=interaction,observable=observable,
                         free_parameters=free_parameters,numerics=numerics),spec


def test_catalogue_branches_and_honest_derivative_selection():
    model,spec=compile_profile(target=1001182950)
    p,x=spec['parameters'],[[.03],[1.]]
    assert np.all(model.evaluate(p,x).gradient_status==Status.OK)
    jac=model.jacobian(p,x)
    np.testing.assert_allclose(model.jvp(p,x,[2.])[1],jac[:,0]*2,rtol=1e-15)
    np.testing.assert_allclose(model.vjp(p,x,[1.,-.3])[1],np.array([1.,-.3])@jac,rtol=1e-15)
    empty=replace(model,free_parameters=())
    assert empty.jacobian(p,x).shape==(2,0)
    np.testing.assert_array_equal(empty.jvp(p,x,[])[1],[0.,0.])
    assert empty.vjp(p,x,[1.,-.3])[1].shape==(0,)
    with pytest.raises(ValueError,match='active'):
        replace(model,free_parameters=('WeinbergAngle',)).jacobian(p,x)
    with pytest.raises(ValueError,match='absent'):
        make_cevns_manifest(1000010010)
    with pytest.raises(ValueError,match='mass'):
        compile_model({**spec,'target_mass_GeV':1.},interaction=model.interaction,
                      observable=model.observable)


def test_recoil_measure_bin_and_threshold():
    q,spec=compile_profile(observable='dSigma_dQ2')
    native,_=compile_profile(observable='native_dSigma_dTA')
    ta,_=compile_profile(observable='dSigma_dTA')
    qb,_=compile_profile(observable='Q2_bin')
    tb,_=compile_profile(observable='recoil_bin')
    p,mass=spec['parameters'],spec['target_mass_GeV']
    e,lo,hi=.2,.0001,.01
    tlo,thi=float(recoil(lo,e,mass)),float(recoil(hi,e,mass))
    np.testing.assert_allclose(ta.evaluate(p,[[e,tlo]]).total,native.evaluate(p,[[e,lo]]).total,rtol=2e-13)
    np.testing.assert_allclose(q.evaluate(p,[[e,lo]]).total,native.evaluate(p,[[e,lo]]).total*
                               2*mass/(2*mass+lo/e)**2,rtol=2e-13)
    np.testing.assert_allclose(qb.evaluate(p,[[e,lo,hi]]).total,tb.evaluate(p,[[e,tlo,thi]]).total,rtol=2e-13)
    np.testing.assert_allclose(qb.jacobian(p,[[e,lo,hi]]),tb.jacobian(p,[[e,tlo,thi]]),rtol=2e-12)
    total,_=compile_profile()
    prediction=total.evaluate(p,[[4.99e-7],[5e-7],[5.01e-7]])
    np.testing.assert_array_equal(prediction.value_status[0],[Status.INVALID_INPUT,Status.INVALID_INPUT,Status.OK])
    assert prediction.total[-1]>0
    assert ta.evaluate(p,[[e,e]]).value_status[0,0]==Status.INVALID_INPUT
    zero=q.evaluate(p,[[e,0.]])
    assert zero.value_status[0,0]==Status.PHYSICAL_ZERO
    assert zero.gradient_status[0,0]==Status.UNDEFINED_DERIVATIVE


def test_native_default_is_distinct_and_owning_can_miss_support():
    args=dict(target=1000822080,upper=10.)
    owner,spec=compile_profile(**args,observable='native_default_owning_integral',profile='native_default')
    convergence,_=compile_profile(**args)
    p,x=spec['parameters'],[[.2],[10.]]
    loose=owner.evaluate(p,x)
    tight=convergence.evaluate(p,x)
    assert loose.value_status[0,0]==Status.OK and tight.value_status[0,0]==Status.OK
    assert not np.isclose(loose.total[0],tight.total[0],rtol=1e-6,atol=0)
    assert loose.value_status[0,1]==Status.NONCONVERGED
    assert loose.values[0,1]==0. and np.isnan(loose.total[1]) and tight.total[1]>0.
    neutronless,zero_spec=compile_profile(target=1000030030,upper=10.,
                                           observable='native_default_owning_integral',profile='native_default')
    assert neutronless.evaluate(zero_spec['parameters'],[[10.]]).value_status[0,0]==Status.PHYSICAL_ZERO
    assert np.isfinite(loose.errors[0,0])
    failed,_=compile_profile(**args,observable='dSigma_dQ2',profile='native_default',
                             numerics=CEvNSExtendedNumerics(native_max_panels=1))
    assert failed.evaluate(p,[[.2,.01]]).value_status[0,0]==Status.NONCONVERGED


def test_flux_refinement_live_support_and_invalid_bin():
    flux={'energy_knots_GeV':[0.,.01,.05,.2,1.],'heights':[0.,1.,2.,.3,0.],
          'normalize':True,'units':'arbitrary/GeV'}
    model,spec=compile_profile(target=1000180400,observable='flux_average_recoil_bin',flux=flux)
    p,x=spec['parameters'],[[.0001,.005]]
    result=model.evaluate(p,x)
    assert result.value_status[0,0]==result.gradient_status[0,0]==Status.OK
    jac=model.jacobian(p,x)[0,0]
    step=1e-5
    fd=(model.evaluate({UPPER:p[UPPER]+step},x).total[0]
        -model.evaluate({UPPER:p[UPPER]-step},x).total[0])/(2*step)
    np.testing.assert_allclose(jac,fd,rtol=2e-6,atol=1e-26)
    assert model.evaluate(p,[[.1,.01]]).value_status[0,0]==Status.INVALID_INPUT
    total,_=compile_profile(observable='flux_average_total',flux=flux)
    assert total.evaluate(p,[[]]).value_status[0,0]==Status.OK
    with pytest.raises(ValueError,match='Points require'):
        total.evaluate(p,[[1.]])


def test_manifest_loader_and_metadata_ownership(tmp_path):
    _,spec=compile_profile()
    path=tmp_path/'test.json'
    path.write_text(json.dumps(spec))
    frozen=load_model_manifest(path)
    interaction=Interaction(12,Current.NC,Target(1000010020,2,1),'CEvNS')
    model=compile_model(frozen,interaction=interaction,observable='support_split_total')
    assert model.evaluate(frozen['parameters'],[[.03]]).value_status[0,0]==Status.OK


def test_adaptive_decision_boundary_and_actual_route():
    import jax.numpy as jnp
    from genie_diff_scanner.core.cevns_dispatch import compile_cevns_dispatch
    from genie_diff_scanner.models.cevns_native_numerics import _panel, adaptive_gk31

    def integrand(x):
        return 1.+jnp.exp(-300*(x-.21)**2)
    threshold=_panel(integrand,0.,1.).error
    tied=adaptive_gk31(integrand,0.,1.,threshold,0.,32)
    assert tied.converged and not tied.regular
    regular=adaptive_gk31(integrand,0.,1.,threshold*1.1,0.,32)
    assert regular.converged and regular.regular

    interaction=Interaction(12,Current.NC,Target(1000180400,40,18),'CEvNS')
    kwargs=dict(tune='GVLE18_01a_00_000',generator_list='CEvNS',interaction=interaction,
                observable='native_default_owning_integral')
    adapter=compile_cevns_dispatch(**kwargs)
    assert adapter.reference_profile=='GVLE18_01a_00_000/CEvNS/CEvNS/native_default'
    assert adapter.evaluate({UPPER:10.},[[.03]]).total[0]>0
    with pytest.raises(NotImplementedError,match='verified'):
        compile_cevns_dispatch(**{**kwargs,'tune':'G21_11a_00_000'})
    h1=Interaction(12,Current.NC,Target(1000010010,1,1),'CEvNS')
    with pytest.raises(ValueError,match='no channel'):
        compile_cevns_dispatch(**{**kwargs,'interaction':h1})

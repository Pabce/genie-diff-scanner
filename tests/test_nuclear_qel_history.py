"""Finite-history estimator versus independent one-step state recurrences."""
from types import SimpleNamespace
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import nuclear_qel_history as owner,nuclear_qel_general as general
from genie_diff_scanner.models import nuclear_spectral1d_sampler as sampler,nuclear_qel_invariants as angular
from genie_diff_scanner.core.contracts import Prediction,Status
from test_nuclear_qel_local import fixture


def synthetic(monkeypatch):
    child=SimpleNamespace(selection=SimpleNamespace(algorithm=SimpleNamespace(name='genie::SpectralFunc1d')),parameters=None,spec=None)
    monkeypatch.setattr(sampler,'proposal_acceptance',lambda assets,*args:sampler.ProposalAcceptance(assets,jnp.isfinite(assets)&(assets>=0)&(assets<=1)))
    monkeypatch.setattr(sampler,'cutoff_boundary',lambda *args,**kwargs:jnp.asarray(False))
    def response(parameters,*args,assets=None,**opts):
        prior=opts.get('_prior_momentum') is not None
        # The conditional response genuinely has no definition at success0.
        value=parameters['amplitude']*(2. if prior else jnp.where(assets>0,5.,jnp.nan))
        status=jnp.where(jnp.isfinite(value),Status.OK,Status.INVALID_INPUT)
        return Prediction(jnp.atleast_1d(value),jnp.atleast_1d(status),jnp.atleast_1d(Status.UNQUALIFIED),jnp.array([jnp.nan]))
    monkeypatch.setattr(general,'integral',response)
    def evaluate(a,n,energy=.8,**options):
        return owner.sf1d_finite_expectation({'amplitude':3.},child,None,SimpleNamespace(binding_mode='UseNuclearModel'),energy,
            prior_momentum=[.1,0.,.2],prior_removal=.02,num_throws=n,assets=a,**options)
    return evaluate


@pytest.mark.parametrize('n',[1,4,31])
def test_expected_finite_mean_matches_state_recurrence(monkeypatch,n):
    evaluate=synthetic(monkeypatch);a=.001;f=(1-a)**1001
    state=2.;total=0.
    for _ in range(n):
        state=f*state+(1-f)*5.;total+=state
    result=jax.jit(lambda x:evaluate(x,n))(a)
    np.testing.assert_allclose(result.total,3*total/n,rtol=2e-14)
    above=evaluate(a,n,20.)
    np.testing.assert_allclose(above.total,3*(2*f+5*(1-f)),rtol=2e-14)
    derivative=jax.jit(jax.grad(lambda x:evaluate(x,n).total))(a)
    for step in (1e-7,3e-8):
        fd=(evaluate(a+step,n).total-evaluate(a-step,n).total)/(2*step)
        np.testing.assert_allclose(derivative,fd,rtol=1e-7)


def test_zero_acceptance_is_stale_only_and_malformed_probability_is_invalid(monkeypatch):
    evaluate=synthetic(monkeypatch)
    zero=jax.jit(lambda:evaluate(0.,4))()
    assert zero.total==6 and zero.prediction.value_status[0]==Status.OK
    assert zero.mixture.stale==1 and zero.mixture.accepted==0
    for a in (-.1,jnp.nan,1.1):
        result=evaluate(a,4)
        assert result.prediction.value_status[0]==Status.INVALID_INPUT and np.isnan(result.total)


def test_selected_fixed_cutoff_retains_smooth_columns_and_other_boundaries(monkeypatch):
    evaluate=synthetic(monkeypatch)
    monkeypatch.setattr(sampler,'cutoff_boundary',lambda *args,**kwargs:jnp.asarray(True))
    raw=evaluate(.001,4)
    selected=evaluate(.001,4,selected_nuclear_fields=())
    moving=evaluate(.001,4,selected_nuclear_fields=('cutoff',))
    assert raw.prediction.gradient_status[0]==Status.UNDEFINED_DERIVATIVE
    assert selected.prediction.gradient_status[0]==Status.UNQUALIFIED
    assert moving.prediction.gradient_status[0]==Status.UNDEFINED_DERIVATIVE
    assert raw.total==selected.total==moving.total
    # A constant accepted removal still differs from the supplied prior's
    # removal. The above-cutoff p-only reset cannot erase its mixture weight.
    above=evaluate(.001,4,20.,selected_nuclear_fields=('cutoff',))
    assert above.prediction.gradient_status[0]==Status.UNDEFINED_DERIVATIVE
    assert jax.grad(lambda a:evaluate(a,4,20.).total)(.001)!=0
    ordinary=general.integral
    def angular_boundary(*args,**kwargs):
        result=ordinary(*args,**kwargs)
        return result._replace(gradient_status=jnp.array([Status.UNDEFINED_DERIVATIVE]))
    monkeypatch.setattr(general,'integral',angular_boundary)
    assert evaluate(.001,4,selected_nuclear_fields=()).prediction.gradient_status[0]==Status.UNDEFINED_DERIVATIVE


def test_prior_state_keeps_direction_and_cutoff_retains_removal():
    parameters,medium,spec=fixture()
    child=SimpleNamespace(target=spec.target,selection=SimpleNamespace(algorithm=SimpleNamespace(name='genie::SpectralFunc1d')))
    momentum=jnp.array([.05,.03,.1]);removal=.025;radius=1.3
    config=general.NativeConfig();rule=general.Rule(2,2,2,32,2,4)
    fn=jax.jit(lambda zero:general.fixed_radius(parameters,child,medium,spec,.8,radius,
        config=config,rule=rule,zero_momentum=zero,_prior_momentum=momentum,_prior_removal=removal),static_argnums=0)
    for zero in (False,True):
        actual=fn(zero)
        state=general.state(child,jnp.asarray(0.),removal,jnp.asarray(0.),radius,medium,spec)._replace(momentum=jnp.zeros(3) if zero else momentum)
        expected=angular.integral(parameters,state,spec,.8,order=32,fixed_collinear=zero)
        np.testing.assert_allclose(actual.total,expected.total,rtol=2e-13)
        assert actual.value_status[0]==Status.OK

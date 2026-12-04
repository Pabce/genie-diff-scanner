"""Numerical acceptance/status semantics with explicit inexpensive fixtures."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.core.contracts import Prediction,Status
from genie_diff_scanner.models import nuclear_qel_radial as raw,nuclear_qel_radial_checked as checked

COARSE=checked.Rule(2,4,8,12,12)
FINE=checked.Rule(4,4,8,12,12)


def result(value,status=Status.OK,gradient=Status.UNQUALIFIED,unresolved=0.):
    prediction=Prediction(jnp.atleast_1d(value),jnp.array([status]),jnp.array([gradient]),jnp.array([jnp.nan]))
    return raw.RadialAverage(prediction,jnp.asarray(0.) if status==Status.INVALID_INPUT else value,
                             jnp.asarray(unresolved),jnp.asarray(.079),jnp.asarray(4))


def call(parameters=None,**options):
    return checked.average({} if parameters is None else parameters,None,None,None,None,None,.8,
                           coarse=COARSE,fine=FINE,**options)


def test_zero_value_does_not_certify_a_nonzero_gradient(monkeypatch):
    def fixture(parameters,*args,radial_order,**options):
        value=parameters['scale']*radial_order
        prediction=Prediction(jnp.atleast_1d(value),jnp.atleast_1d(jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK)),jnp.array([Status.OK]),jnp.array([jnp.nan]))
        return raw.RadialAverage(prediction,value,jnp.asarray(0.),jnp.asarray(.079),jnp.asarray(4))
    monkeypatch.setattr(raw,'average',fixture)
    evaluated=jax.jit(lambda scale:call({'scale':scale}))(0.)
    assert float(evaluated.total)==0.
    assert int(evaluated.prediction.gradient_status[0])==Status.UNQUALIFIED
    assert float(jax.grad(lambda scale:call({'scale':scale}).prediction.values[0])(0.))==4.
    assert float(evaluated.prediction.errors[0])==0.


def test_value_refinement_and_nonconvergence_are_distinct(monkeypatch):
    monkeypatch.setattr(raw,'average',lambda *args,radial_order,**kw:result(1. if radial_order==4 else 1.001))
    good=call(rtol=.01)
    assert float(good.total)==1. and int(good.prediction.gradient_status[0])==Status.UNQUALIFIED
    np.testing.assert_allclose(good.prediction.errors,[.001],atol=2e-16)
    bad=call(rtol=1e-5)
    assert int(bad.prediction.value_status[0])==Status.NONCONVERGED and np.isnan(float(bad.total))
    assert float(bad.fine.total)==1. and float(bad.prediction.values[0])==1.


def test_invalid_coarse_measure_and_tolerance_cannot_be_accepted(monkeypatch):
    monkeypatch.setattr(raw,'average',lambda *args,radial_order,**kw:result(1.) if radial_order==4 else result(jnp.nan,Status.INVALID_INPUT,Status.INVALID_INPUT,.2))
    bad=call(rtol=1.)
    assert int(bad.prediction.value_status[0])==Status.INVALID_INPUT and np.isnan(float(bad.total))
    assert float(bad.coarse.unresolved_radial_probability)==.2
    monkeypatch.setattr(raw,'average',lambda *args,**kw:result(1.))
    for tolerance in (-1.,jnp.nan,jnp.inf):
        invalid=call(rtol=tolerance)
        assert int(invalid.prediction.value_status[0])==Status.INVALID_INPUT and np.isnan(float(invalid.total))


def test_undefined_derivative_and_rule_order_contract(monkeypatch):
    monkeypatch.setattr(raw,'average',lambda *args,radial_order,**kw:result(1.,gradient=Status.UNDEFINED_DERIVATIVE if radial_order==2 else Status.OK))
    evaluated=call()
    assert float(evaluated.total)==1. and int(evaluated.prediction.gradient_status[0])==Status.UNDEFINED_DERIVATIVE
    for counts in ((True,2,2,2,2),(1,2,2,2,2),(2.,2,2,2,2)):
        with pytest.raises(ValueError):checked.Rule(*counts)
    for fine in (COARSE,checked.Rule(4,2,8,12,12)):
        with pytest.raises(ValueError):checked.average({},None,None,None,None,None,.8,coarse=COARSE,fine=fine)
    with pytest.raises(ValueError):call(rtol=jnp.array([.1,.2]))

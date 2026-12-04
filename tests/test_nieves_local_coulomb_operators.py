"""Required signed pieces, independent term gates and checked contractions."""
from dataclasses import replace

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
import pytest

from genie_diff_scanner.core.compiled import Numerics
from genie_diff_scanner.core.contracts import Current, Interaction, Measure, Parameter, Status, Target
from genie_diff_scanner.core.prediction_adapter import compile_prediction, scalar_prediction
from genie_diff_scanner.core.nieves_local_coulomb_operators import (
    CoulombCorrectionPiece, with_local_coulomb_correction,
)

P = {'CoulombScale': 1.5, 'QEL-CC-XSecScale': 2., 'fixed': .4}
POINTS = [[1.], [2.]]


def fixture(*, baseline_shift=0., correction_shift=0., column_shift=0., available=None):
    scale = 'QEL-CC-XSecScale'
    def fine(p, row):
        return scalar_prediction(p[scale]*(10+row[0]))
    def coarse(p, row):
        return scalar_prediction(fine(p, row).total+baseline_shift)
    adapter = compile_prediction(
        dict(schema_version=1, algorithm='test', configuration='test',
             reference_profile='signed normalized Coulomb pieces', parameters=P),
        interaction=Interaction(14, Current.CC, Target(1000060120,12,6),'QEL',2112),
        observable='nieves_owning_total', coordinates=('energy',),
        measure=Measure((), 'GeV^-2', 'per_nucleus', kind='total'),
        fine=fine, coarse=coarse, numerics=Numerics(relative_tolerance=3e-6),
        registry=tuple(Parameter('test','test',k,activity='active') for k in P),
        free_parameters=(scale, 'CoulombScale'), available=available)
    weights = {'coarse':jnp.array([.5,-.25,.5,-.25,.5]),
               'fine':jnp.array([.5,-.25,.5,-.25,.25,.25,0.])}
    def correction(p, points, rule, start, stop):
        weight = jnp.sum(weights[rule][start:stop])
        derivative = p[scale]*points[:,0]*weight
        value = p['CoulombScale']*derivative
        if rule == 'coarse' and start == 0:
            value = value+correction_shift
            derivative = derivative+column_shift
        status = jnp.where(value == 0, Status.PHYSICAL_ZERO, Status.OK)
        return CoulombCorrectionPiece(value, derivative, status, status)
    return with_local_coulomb_correction(adapter, coulomb_coordinate='CoulombScale',
        correction_kernel=correction, correction_sizes=(5,7), piece_size=2)


def test_complete_signed_rules_and_public_products_survive_checkpoint_replay():
    model = fixture();saved={};calls=[]
    def executor(key, evaluate, parameters, points):
        np.testing.assert_array_equal(points, POINTS)
        assert set(parameters) == set(P)
        if key not in saved:
            saved[key] = evaluate();calls.append(key)
        return saved[key]
    cached = model.with_correction_executor(executor)
    rate = np.array([25.,30.]);jac = np.array([[12.5,2.],[15.,4.]])
    prediction=cached.evaluate(P,POINTS)
    np.testing.assert_allclose(prediction.total,rate)
    assert np.all(prediction.gradient_status==Status.OK)
    np.testing.assert_allclose(cached.jacobian(P,POINTS),jac)
    np.testing.assert_allclose(cached.jvp(P,POINTS,[.3,-.7])[1],jac@np.array([.3,-.7]))
    np.testing.assert_allclose(cached.vjp(P,POINTS,[.4,-.2])[1],np.array([.4,-.2])@jac)
    assert calls == [('correction','coarse',0,2),('correction','coarse',2,4),
                     ('correction','coarse',4,5),('correction','fine',0,2),
                     ('correction','fine',2,4),('correction','fine',4,6),
                     ('correction','fine',6,7)]
    np.testing.assert_allclose(model.kernel(P,jnp.asarray(POINTS)),rate)
    # The raw differentiable kernel also includes the correction, while the
    # public replay remains host-checked and does not trace the cache.
    actual=jax.jacfwd(lambda c:model.kernel(dict(P,CoulombScale=c),jnp.asarray(POINTS)))(P['CoulombScale'])
    np.testing.assert_allclose(actual,jac[:,1])


def test_opposing_value_errors_and_zero_directions_cannot_hide_failed_terms():
    model=fixture(baseline_shift=.1,correction_shift=-.1)
    result=model.evaluate(P,POINTS)
    assert np.all(result.value_status==Status.NONCONVERGED)
    np.testing.assert_allclose(result.values,[np.array([25.,30.])])
    with pytest.raises(ValueError,match='required Coulomb'):model.jvp(P,POINTS,[0.,0.])
    derivative=fixture(column_shift=.01)
    assert np.all(derivative.evaluate(P,POINTS).value_status==Status.OK)
    with pytest.raises(ValueError,match='yield-scaled'):derivative.jvp(P,POINTS,[0.,0.])
    with pytest.raises(ValueError,match='yield-scaled'):derivative.vjp(P,POINTS,[1.,-1.])


def test_piece_failures_and_physical_boundaries_preserve_valid_value_distinctions():
    original=fixture()
    def changed(status, gradient, value=None):
        def execute(key,evaluate,*unused):
            piece=evaluate()
            if key==('correction','fine',2,4):
                return piece._replace(value=piece.value if value is None else jnp.full(2,value),
                    value_status=jnp.full(2,status,dtype=int),gradient_status=jnp.full(2,gradient,dtype=int))
            return piece
        return original.with_correction_executor(execute)
    missing=changed(Status.MISSING_ASSET,Status.MISSING_ASSET,jnp.nan).evaluate(P,POINTS)
    assert np.all(missing.value_status==Status.MISSING_ASSET) and np.isnan(missing.total).all()
    invalid=changed(Status.PHYSICAL_ZERO,Status.OK,1.).evaluate(P,POINTS)
    assert np.all(invalid.value_status==Status.INVALID_INPUT)
    boundary=changed(Status.OK,Status.UNDEFINED_DERIVATIVE)
    result=boundary.evaluate(P,POINTS)
    assert np.all(result.value_status==Status.OK) and np.all(result.gradient_status==Status.UNDEFINED_DERIVATIVE)
    with pytest.raises(ValueError,match='required Coulomb'):boundary.jvp(P,POINTS,[0.,0.])
    unavailable=fixture(available=lambda p,x,names:x[:,0]<1.5)
    assert unavailable.evaluate(P,POINTS).gradient_status[0,1]==Status.UNQUALIFIED


def test_bad_replay_payload_and_nonqualified_selection_are_rejected():
    model=fixture()
    bad=model.with_correction_executor(lambda key,evaluate,*unused:evaluate()._replace(column=jnp.zeros(1)))
    with pytest.raises(ValueError,match='Incomplete batched'):bad.jacobian(P,POINTS)
    fractional=model.with_correction_executor(lambda key,evaluate,*unused:evaluate()._replace(value_status=jnp.full(2,.5)))
    with pytest.raises(ValueError,match='status payload'):fractional.evaluate(P,POINTS)
    with pytest.raises(ValueError,match='Unqualified Local Coulomb'):
        replace(model,free_parameters=('fixed',)).jacobian(P,POINTS)
    with pytest.raises(ValueError,match='JVP direction'):model.jvp(P,POINTS,[1.])
    with pytest.raises(ValueError,match='VJP cotangent'):model.vjp(P,POINTS,[jnp.nan,1.])

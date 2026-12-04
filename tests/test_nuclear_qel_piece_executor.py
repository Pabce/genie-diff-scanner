"""Resumable public operations preserve live kernels and complete-sum gates."""
from dataclasses import replace
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.core.contracts import Prediction,Status
from test_compiled_nuclear_qel import compile,held_fixture


def test_live_executor_matches_public_value_and_all_three_operators():
    spec,row=held_fixture()
    model=compile(spec,free_parameters=('axial::QEL-Ma','QEL-CC-XSecScale'))
    calls=[]
    def execute(piece,kernel,p,x):
        calls.append(piece)
        return kernel(p,x)
    resumed=model.with_piece_executor(execute)
    p=spec['parameters'];x=[[row['energy']]]
    ordinary=model.evaluate(p,x)
    result=resumed.evaluate(p,x)
    np.testing.assert_allclose(result.values,ordinary.values,rtol=2e-14)
    np.testing.assert_array_equal(result.value_status,ordinary.value_status)
    jac=model.jacobian(p,x)
    np.testing.assert_allclose(resumed.jacobian(p,x),jac,rtol=2e-13)
    np.testing.assert_allclose(resumed.jvp(p,x,[.3,.7])[1],jac@np.array([.3,.7]),rtol=2e-13)
    np.testing.assert_allclose(resumed.vjp(p,x,[.6])[1],np.array([.6])@jac,rtol=2e-13)
    assert set(calls)=={(kind,axis,0,1) for kind in ('value','derivative') for axis in ('coarse','fine')}
    changed=dict(p);changed['axial::QEL-Ma']+=.02
    np.testing.assert_allclose(resumed.evaluate(changed,x).values,model.evaluate(changed,x).values,rtol=2e-14)
    assert float(resumed.evaluate(changed,x).total[0])!=float(result.total[0])


def fixture_pieces():
    spec,row=held_fixture()
    model=compile(spec,free_parameters=('axial::QEL-Ma',))
    # Three distinct complete normalized contributions test collection/gates.
    def piece(value,status=Status.OK):
        return lambda p,x:Prediction(jnp.full((len(x),1),value),
            jnp.full((len(x),1),status,dtype=jnp.int32),
            jnp.full((len(x),1),Status.UNQUALIFIED,dtype=jnp.int32),jnp.zeros((len(x),1)))
    parts=(piece(0.,Status.PHYSICAL_ZERO),piece(2.),piece(3.))
    derivatives=tuple((lambda p,x:jnp.ones((len(x),1))) for _ in parts)
    return replace(model,partial_value_kernels=(parts,parts),
        partial_derivative_kernels=(derivatives,derivatives)),spec['parameters'],[[row['energy']]],piece


def test_piece_ids_cover_all_contributions_and_zero_does_not_mark_total_zero():
    model,p,x,_=fixture_pieces();calls=[]
    def execute(key,kernel,p,x):
        calls.append(key);return kernel(p,x)
    resumed=model.with_piece_executor(execute)
    assert float(resumed.evaluate(p,x).total[0])==5.
    assert int(resumed.evaluate(p,x).value_status[0,0])==Status.OK
    assert float(resumed.jacobian(p,x)[0,0])==3.
    assert set(calls)=={(kind,axis,i,3) for kind in ('value','derivative') for axis in ('coarse','fine') for i in range(3)}


@pytest.mark.parametrize('failure',[Status.INVALID_INPUT,Status.MISSING_ASSET,Status.NONCONVERGED])
def test_failed_required_piece_prevents_a_total_and_derivative(failure):
    model,p,x,piece=fixture_pieces()
    parts=(model.partial_value_kernels[1][0],piece(float('nan'),failure),model.partial_value_kernels[1][2])
    model=replace(model,partial_value_kernels=(model.partial_value_kernels[0],parts))
    resumed=model.with_piece_executor(lambda key,kernel,p,x:kernel(p,x))
    value=resumed.evaluate(p,x)
    assert int(value.value_status[0,0])==failure and np.isnan(value.total[0])
    with pytest.raises(ValueError,match='invalid or nonconverged'):
        resumed.jacobian(p,x)


def test_value_convergence_cannot_bypass_derivative_gate_or_support_contact():
    model,p,x,_=fixture_pieces()
    bad=(lambda p,x:jnp.full((len(x),1),2.),)*3
    resumed=replace(model,partial_derivative_kernels=(model.partial_derivative_kernels[0],bad)).with_piece_executor(
        lambda key,kernel,p,x:kernel(p,x))
    assert float(resumed.evaluate(p,x).total[0])==5.
    with pytest.raises(ValueError,match='did not converge'):
        resumed.jvp(p,x,[1.])
    def boundary(key,kernel,p,x):
        result=kernel(p,x)
        if key[0]=='value' and key[2]==1:
            result=result._replace(gradient_status=jnp.full((len(x),1),Status.UNDEFINED_DERIVATIVE,dtype=jnp.int32))
        return result
    with pytest.raises(ValueError,match='support boundary'):
        model.with_piece_executor(boundary).vjp(p,x,[1.])


def test_missing_piece_result_is_not_accepted():
    model,p,x,_=fixture_pieces()
    with pytest.raises(ValueError,match='complete raw Prediction'):
        model.with_piece_executor(lambda *args:None).evaluate(p,x)


def test_invalid_piece_retains_native_average_precedence_over_other_failures():
    model,p,x,piece=fixture_pieces()
    parts=(piece(float('nan'),Status.INVALID_INPUT),piece(float('nan'),Status.MISSING_ASSET))
    model=replace(model,partial_value_kernels=(parts,parts))
    result=model.with_piece_executor(lambda key,kernel,p,x:kernel(p,x)).evaluate(p,x)
    assert int(result.value_status[0,0])==Status.INVALID_INPUT and np.isnan(result.total[0])

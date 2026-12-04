"""Contracts for opt-in composition of actual child Prediction objects."""
from dataclasses import dataclass, replace

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
import pytest

from genie_diff_scanner.core.compiled import CompiledModel, Numerics
from genie_diff_scanner.core.composition import CompiledSum, compile_sum
from genie_diff_scanner.core.checked_composition import CheckedCompiledSum, compile_checked_sum
from genie_diff_scanner.core.contracts import Current, Interaction, Measure, Prediction, Status, Target


@dataclass(frozen=True)
class StatusChild(CompiledModel):
    prediction_function: object = None

    def _prediction(self, p, x):
        return self.prediction_function(p, x) if self.prediction_function else super()._prediction(p, x)


def child(label, *, kernel=None, coarse=None, prediction=None, keys=('a', 'b')):
    return StatusChild(label, 'Default', 'synthetic contract, not physics',
        Interaction(14, Current.NC, Target(1000060120, 12, 6), label), 'total',
        ('energy_GeV',), Measure((), 'GeV^-2', 'per_nucleus', kind='total'),
        keys, keys, kernel or (lambda p, x: p['a']*x[:, 0] + p['b']), coarse,
        Numerics(4, 1e-8, 1e-30), prediction)


def compose(models, *, shared=False, selected=None):
    return compile_checked_sum(models, required_components=tuple(models),
        parameter_bindings={name:{key:key for key in model.parameter_names} for name, model in models.items()} if shared else None,
        free_parameters=selected)


def operations(model, p, x, *, zero=False):
    return (lambda:model.jacobian(p, x),
            lambda:model.jvp(p, x, np.zeros(len(model.free_parameters)) if zero else np.ones(len(model.free_parameters))),
            lambda:model.vjp(p, x, np.zeros(len(x)) if zero else np.ones(len(x))))


@pytest.mark.parametrize('status', [Status.INVALID_INPUT, Status.UNSUPPORTED, Status.MISSING_ASSET,
    Status.NONCONVERGED, Status.UNDEFINED_DERIVATIVE, Status.UNQUALIFIED, Status.NATIVE_PLACEHOLDER])
def test_finite_child_gradient_failure_survives_and_blocks_all_operators(status):
    def prediction(p, x):
        value=jnp.full((1, len(x)), -2.)
        return Prediction(value, jnp.full(value.shape, Status.OK), jnp.full(value.shape, status),
                          jnp.full_like(value, .125))
    models={'good':child('good'), 'failed':child('failed', prediction=prediction)}
    model=compose(models);p={key:1. for key in model.parameter_names};x=[[1.], [3.]]
    result=model.evaluate(p, x)
    np.testing.assert_array_equal(result.gradient_status[1], status)
    np.testing.assert_array_equal(result.values[1], -2.)
    np.testing.assert_array_equal(result.errors[1], .125)
    assert np.isfinite(result.total).all()  # Values and derivative availability are independent.
    for operation in operations(model, p, x, zero=True):
        with pytest.raises(ValueError, match='required component'):operation()
    # Document the legacy failure that motivates the separate checked API.
    old=compile_sum(models, required_components=tuple(models))
    np.testing.assert_array_equal(old.evaluate(p, x).gradient_status, Status.OK)


def test_all_prediction_arrays_are_preserved_without_status_or_error_reconstruction():
    def prediction(p, x):
        return Prediction(jnp.array([[-3., 0., 4.]]),
            jnp.array([[Status.OK, Status.PHYSICAL_ZERO, Status.UNSUPPORTED]]),
            jnp.array([[Status.UNQUALIFIED, Status.PHYSICAL_ZERO, Status.UNDEFINED_DERIVATIVE]]),
            jnp.array([[jnp.nan, 0., .75]]))
    first=child('first', prediction=prediction);second=child('second')
    model=compose({'first':first, 'second':second});p={key:1. for key in model.parameter_names};x=[[1.], [2.], [3.]]
    result=model.evaluate(p, x)
    for actual, expected in zip(result, first.evaluate({'a':1., 'b':1.}, x)):
        np.testing.assert_array_equal(actual[:1], expected)
    np.testing.assert_array_equal(result.total[:2], [-1., 3.])
    assert np.isnan(result.total[2])


def test_coarse_only_status_failure_is_preserved_before_any_ad():
    # Synthetic richer adapter: its nominal kernel is finite and agrees with
    # the coarse value; only the coarse derivative certificate fails.
    def prediction(p, x):
        values=jnp.ones((1, len(x)))
        return Prediction(values, jnp.full(values.shape, Status.OK),
                          jnp.full(values.shape, Status.UNDEFINED_DERIVATIVE), jnp.zeros_like(values))
    model=compose({'fine':child('fine'), 'coarse_failed':child('coarse_failed', prediction=prediction)})
    p={key:1. for key in model.parameter_names};x=[[1.], [2.]]
    assert np.isfinite(model.evaluate(p, x).total).all()
    for operation in operations(model, p, x):
        with pytest.raises(ValueError, match='required component'):operation()


def test_failed_required_zero_value_cannot_hide_under_zero_or_canceling_weights():
    def prediction(p, x):
        value=jnp.zeros((1, len(x)))
        return Prediction(value, jnp.full(value.shape, Status.UNSUPPORTED),
                          jnp.full(value.shape, Status.UNSUPPORTED), jnp.full_like(value, jnp.nan))
    model=compose({'a':child('first'), 'b':child('failed', prediction=prediction)}, shared=True)
    p={'a':0., 'b':0.};x=[[1.], [2.]]
    assert np.isnan(model.evaluate(p, x).total).all()
    for operation in operations(model, p, x, zero=True):
        with pytest.raises(ValueError, match='required component'):operation()
    with pytest.raises(ValueError, match='required component'):model.vjp(p, x, [1., -1.])


def test_component_refinement_failure_cannot_cancel_in_shared_coordinates():
    models={}
    for label, sign in [('positive', 1.), ('negative', -1.)]:
        models[label]=child(label, keys=('a',),
            kernel=lambda p, x:1. + 2.*p['a']*x[:, 0],
            coarse=lambda p, x, sign=sign:1. + (2.+sign)*p['a']*x[:, 0])
    model=compose(models, shared=True);p={'a':0.};x=[[1.], [2.], [4.]]
    np.testing.assert_array_equal(model.evaluate(p, x).total, 2.)
    for operation in operations(model, p, x):
        with pytest.raises(ValueError, match='refinement'):operation()
    # A second point-axis weighting must not accidentally broadcast component
    # rows into points or permit cancellation between the two child pullbacks.
    with pytest.raises(ValueError, match='refinement'):model.vjp(p, x, [1., -1., 2.])


def test_two_local_consumers_bound_to_one_identity_are_checked_before_vjp_reduction():
    a=child('aliased', kernel=lambda p,x:1.+2.*p['a']*x[:,0]+2.*p['b'],
            coarse=lambda p,x:1.+3.*p['a']*x[:,0]+p['b'])
    model=compile_checked_sum({'one':a}, required_components=('one',),
        parameter_bindings={'one':{'a':'shared', 'b':'shared'}})
    assert model.evaluate({'shared':0.}, [[1.]]).total[0]==1.
    with pytest.raises(ValueError, match='refinement'):model.jacobian({'shared':0.}, [[1.]])
    with pytest.raises(ValueError, match='refinement'):model.vjp({'shared':0.}, [[1.]], [1.])


@pytest.mark.parametrize('shared', [False, True])
@pytest.mark.parametrize('selected', [None, ()])
def test_valid_case_preserves_legacy_values_metadata_and_all_operator_axes(shared, selected):
    models={'one':child('one'), 'two':child('two', kernel=lambda p,x:p['a']*x[:,0]**2-p['b'])}
    model=compose(models, shared=shared, selected=selected)
    old=CompiledSum(model.labels, model.components, model.bindings, model.operator)
    assert isinstance(model, CheckedCompiledSum) and isinstance(model, CompiledSum)
    assert model.parameter_names==old.parameter_names and model.free_parameters==old.free_parameters
    assert model.measure==old.measure and model.point_coordinates==old.point_coordinates
    assert not model.native_tune_qualified
    p={key:1. for key in model.parameter_names};x=[[.5], [1.], [2.]]
    for actual, expected in zip(model.evaluate(p, x), old.evaluate(p, x)):
        np.testing.assert_array_equal(actual, expected)
    jac=model.jacobian(p, x);np.testing.assert_array_equal(jac, old.jacobian(p, x))
    direction=np.arange(1.,len(model.free_parameters)+1.)
    for actual, expected in zip(model.jvp(p, x, direction), old.jvp(p, x, direction)):
        np.testing.assert_array_equal(actual, expected)
    for cotangent in ([1., -2., 3.], *np.eye(len(x))):
        for actual, expected in zip(model.vjp(p, x, cotangent), old.vjp(p, x, cotangent)):
            np.testing.assert_array_equal(actual, expected)


def test_jvp_vjp_do_not_construct_dense_jacobians(monkeypatch):
    model=compose({'one':child('one'), 'two':child('two')}, shared=True)
    def forbidden(*args, **kwargs):raise AssertionError('dense Jacobian fallback')
    monkeypatch.setattr(jax, 'jacfwd', forbidden);monkeypatch.setattr(jax, 'jacrev', forbidden)
    np.testing.assert_array_equal(model.jvp({'a':1., 'b':2.}, [[1.], [3.]], [2., -1.])[1], [2., 10.])
    np.testing.assert_array_equal(model.vjp({'a':1., 'b':2.}, [[1.], [3.]], [1., -2.])[1], [-10., -2.])


def test_structural_checks_and_binding_order_are_inherited():
    models={'one':child('one'), 'two':child('two')}
    with pytest.raises(ValueError, match='required'):compile_checked_sum(models, required_components=('one',))
    with pytest.raises(ValueError, match='Duplicate'):compile_checked_sum({'a':models['one'], 'b':models['one']}, required_components=('a','b'))
    for field,value in [('measure', Measure((), 'cm^2', 'per_nucleus', kind='total')),
                        ('point_coordinates', ('other_energy',)),
                        ('interaction', replace(models['two'].interaction, probe_pdg=-14)),
                        ('interaction', replace(models['two'].interaction, target=Target(1000180400,40,18)))]:
        bad={**models, 'two':replace(models['two'], **{field:value})}
        with pytest.raises(ValueError, match='coordinates'):compile_checked_sum(bad, required_components=tuple(bad))
    with pytest.raises(ValueError, match='local XML'):
        compile_checked_sum(models, required_components=tuple(models), parameter_bindings={'one':{}, 'two':{}})
    model=compose(models, shared=True, selected=('b','a'))
    np.testing.assert_array_equal(model.jacobian({'a':1., 'b':2.}, [[2.], [4.]]), [[2.,4.], [2.,8.]])
    for call in (lambda:model.jvp({'a':1., 'b':2.}, [[1.]], [1.]),
                 lambda:model.vjp({'a':1., 'b':2.}, [[1.]], [1.,2.])):
        with pytest.raises(ValueError):call()


def test_checked_child_selection_is_not_expanded():
    selected=replace(child('one'),free_parameters=('a',))
    model=compose({'one':selected})
    assert model.free_parameters == (('one','a'),)
    assert set(model.parameter_names) == {('one','a'),('one','b')}
    p={('one','a'):2.,('one','b'):3.}
    np.testing.assert_array_equal(model.jacobian(p,[[2.],[3.]]),[[2.],[3.]])
    np.testing.assert_array_equal(model.jvp(p,[[2.],[3.]],[.5])[1],[1.,1.5])
    np.testing.assert_array_equal(model.vjp(p,[[2.],[3.]],[1.,2.])[1],[8.])
    with pytest.raises(ValueError,match='child selections'):
        compose({'one':selected},selected=(('one','b'),))
    empty=compose({'one':replace(selected,free_parameters=())})
    assert empty.jacobian(p,[[2.]]).shape==(1,0)


def test_shared_identity_cannot_drop_an_unselected_dependency():
    models={'one':child('one'),'two':replace(child('two'),free_parameters=('a',))}
    with pytest.raises(ValueError,match='unselected child leaf'):
        compose(models,shared=True)
    ok=compose(models,shared=True,selected=('a',))
    np.testing.assert_array_equal(ok.jacobian({'a':1.,'b':2.},[[3.]]),[[6.]])


def test_shared_identity_may_omit_proven_inactive_leaf():
    @dataclass(frozen=True)
    class InactiveChild(StatusChild):
        inactive_parameters: tuple = ('b',)
    base=child('inactive',kernel=lambda p,x:p['a']*x[:,0])
    inactive=InactiveChild(**{**base.__dict__,'free_parameters':('a',)})
    model=compose({'one':child('one'),'two':inactive},shared=True)
    np.testing.assert_array_equal(model.jacobian({'a':1.,'b':2.},[[3.]]),[[6.,1.]])


def test_checked_sum_only_checks_selected_derivative_domains():
    @dataclass(frozen=True)
    class CutChild(StatusChild):
        def _prediction(self,p,x):
            result=super()._prediction(p,x)
            tie=(p['b']==0)&('b' in self.free_parameters)
            gradient=jnp.where(tie,Status.UNDEFINED_DERIVATIVE,result.gradient_status)
            return result._replace(gradient_status=gradient)

    base=child('cut',kernel=lambda p,x:p['a']*x[:,0]+jnp.maximum(p['b'],0.))
    cut=CutChild(**base.__dict__)
    models={'cut':cut,'regular':child('regular')}
    p={(label,key):1. for label,model in models.items() for key in model.parameter_names}
    p[('cut','b')]=0.
    points=[[2.],[3.]]
    empty=compose(models,selected=())
    assert empty.jacobian(p,points).shape==(2,0)
    np.testing.assert_array_equal(empty.jvp(p,points,[])[1],[0.,0.])
    assert empty.vjp(p,points,[1.,2.])[1].shape==(0,)
    smooth=compose(models,selected=(('cut','a'),('regular','b')))
    np.testing.assert_array_equal(smooth.jacobian(p,points),[[2.,1.],[3.,1.]])
    np.testing.assert_array_equal(smooth.jvp(p,points,[2.,-1.])[1],[3.,5.])
    np.testing.assert_array_equal(smooth.vjp(p,points,[1.,2.])[1],[8.,3.])
    for operation in operations(compose(models),p,points,zero=True):
        with pytest.raises(ValueError,match='required component'):
            operation()
    bad=replace(cut,kernel=lambda p,x:jnp.full((len(x),),jnp.nan))
    for operation in operations(compose({'cut':bad,'regular':models['regular']},selected=()),p,points):
        with pytest.raises(ValueError,match='required component'):
            operation()

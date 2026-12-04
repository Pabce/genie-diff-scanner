"""Persistent derivative failures remain visible through empty and nested AD."""
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from genie_diff_scanner.core import Current, Interaction, Measure, Status, Target
from genie_diff_scanner.core.checked_composition import compile_checked_sum
from genie_diff_scanner.core.compiled import CompiledModel, Numerics


@dataclass(frozen=True)
class PersistentStatus(CompiledModel):
    gradient_status: Status = Status.OK

    def _prediction(self, p, x):
        result = super()._prediction(p, x)
        return result._replace(gradient_status=jnp.full(result.values.shape, self.gradient_status))


def _child(label, status):
    return PersistentStatus('test-provider-'+label, 'Default', 'Explicit derivative status witness',
        Interaction(14, Current.NC, Target(1000060120, 12, 6), label), 'total',
        ('energy_GeV',), Measure((), 'GeV^-2', 'per_nucleus', kind='total'), ('a',), ('a',),
        lambda p, x: p['a']*x[:, 0], None, Numerics(), status)


def _reject(model, p, rows):
    np.testing.assert_array_equal(model.evaluate(p, rows).value_status, Status.OK)
    for operator, tail in ((model.jacobian, ()),
                           (model.jvp, (np.ones(len(model.free_parameters)),)),
                           (model.vjp, (np.ones(len(rows)),))):
        with pytest.raises(ValueError, match='Derivative unavailable'):
            operator(p, rows, *tail)


@pytest.mark.parametrize('status', (Status.INVALID_INPUT, Status.UNSUPPORTED, Status.MISSING_ASSET, Status.NONCONVERGED,
    Status.UNDEFINED_DERIVATIVE, Status.UNQUALIFIED, Status.NATIVE_PLACEHOLDER, Status.DIVERGENT))
def test_direct_and_two_level_checked_sums_preserve_persistent_gradient_status(status):
    with jax.enable_x64():
        bad, good = _child('bad', status), _child('good', Status.OK)
        rows = [[1.], [2.]]
        for selected in ((), ('a',)):
            _reject(replace(bad, free_parameters=selected), {'a': 1.}, rows)
        inner = compile_checked_sum({'bad': bad, 'good': good}, required_components=('bad', 'good'))
        third = _child('third', Status.OK)
        components = {'inner': inner, 'third': third}
        labels = ('inner', 'third')
        for selected in (None, (), (('third', 'a'),), (('inner', ('good', 'a')),)):
            outer = compile_checked_sum(components, required_components=labels, free_parameters=selected)
            assert outer.component_labels == (('inner', 'bad'), ('inner', 'good'), 'third')
            p = dict.fromkeys(outer.parameter_names, 1.)
            np.testing.assert_array_equal(outer.evaluate(p, rows).gradient_status[0], status)
            _reject(outer, p, rows)


def test_pending_empty_concrete_operator_runs_after_required_value_gate():
    class Pending(PersistentStatus):
        checks_gradient_status_in_operator = True

        def jacobian(self, p, x):
            raise ValueError('Derivative unavailable from concrete pending check')

        def jvp(self, p, x, v):
            raise ValueError('Derivative unavailable from concrete pending check')

        def vjp(self, p, x, w):
            raise ValueError('Derivative unavailable from concrete pending check')

    with jax.enable_x64():
        model = Pending(**_child('pending', Status.UNQUALIFIED).__dict__)
        checked = compile_checked_sum({'actual': model}, required_components=('actual',), free_parameters=())
        _reject(checked, dict.fromkeys(checked.parameter_names, 1.), [[2.]])
        other = _child('unrelated', Status.OK)
        for selected in ((), (('other', 'a'),)):
            nested = compile_checked_sum({'inner': checked, 'other': other},
                required_components=('inner', 'other'), free_parameters=selected)
            _reject(nested, dict.fromkeys(nested.parameter_names, 1.), [[2.]])

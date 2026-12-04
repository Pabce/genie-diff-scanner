"""Public single-kaon binding, status, refinement and composition checks."""
from dataclasses import replace
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from genie_diff_scanner.core.compiled import compile_model
from genie_diff_scanner.core.contracts import Current, Interaction, Prediction, Status
from genie_diff_scanner.core.strange_kaon import CARBON, OUTGOING, POINT, SUM, TOTAL, StrangeKaonNumerics

jax.config.update('jax_enable_x64', True)
ROOT = Path(__file__).resolve().parents[1]
SUM_INTERACTION = Interaction(14, Current.CC, CARBON, 'SingleKaon')
NN = replace(SUM_INTERACTION, hit_pdg=2112, native_channel='NN')


def manifest():
    return json.loads((ROOT/'config/strange-kaon-c12.json').read_text())


def compile_at(observable, interaction=NN, **kw):
    return compile_model(manifest(), interaction=interaction, observable=observable, **kw)


def test_manifest_and_native_reaction_validation():
    with pytest.raises(NotImplementedError, match='positive-muon'):
        compile_at(POINT, replace(NN, probe_pdg=-14))
    with pytest.raises(ValueError, match='matching'):
        compile_at(TOTAL, replace(NN, hit_pdg=2212))
    with pytest.raises(ValueError, match='matching'):
        compile_at(OUTGOING, SUM_INTERACTION)
    with pytest.raises(ValueError, match='no hit'):
        compile_at(SUM)
    with pytest.raises(NotImplementedError, match='deterministic'):
        compile_at('owning_stochastic_integral')
    with pytest.raises(ValueError, match='unique active'):
        compile_at(TOTAL, free_parameters=('CKM-Vus', 'CKM-Vus'))
    spec = manifest()
    spec['constants']['neutron_mass'] = 1.
    with pytest.raises(NotImplementedError, match='pinned'):
        compile_model(spec, interaction=NN, observable=POINT)


def test_declared_axes_units_and_sum_bindings():
    assert compile_at(POINT).measure.coordinates == ('Tl', 'Tk', 'costheta', 'phi_kq')
    assert compile_at(POINT).measure.units == 'GeV^-4'
    assert compile_at(OUTGOING).measure.coordinates == ('Tl', 'costheta')
    assert compile_at(OUTGOING).measure.units == 'GeV^-3'
    total = compile_at(TOTAL)
    assert total.measure.kind == 'total' and total.measure.units == 'GeV^-2'
    selected = ('SU3-F', 'CKM-Vus')
    model = compile_at(SUM, SUM_INTERACTION, free_parameters=selected)
    assert model.interaction == SUM_INTERACTION and model.observable == SUM
    assert model.labels == ('NN', 'NP', 'PP')
    assert tuple(m.interaction.hit_pdg for m in model.components) == (2112, 2112, 2212)
    assert model.free_parameters == selected
    assert model.parameter_names == total.parameter_names
    assert all(set(row.values()) == set(total.parameter_names) for row in model.bindings)
    assert model.measure.normalization == 'per_nucleus'
    assert not model.native_tune_qualified


def test_live_density_boundary_invalid_and_open_zero():
    p = manifest()['parameters']
    model = compile_at(POINT)
    x = [[2., .4, .2, .97, .3], [2., .4, .2, 1., .3], [.01, .4, .2, .97, .3],
         [2., -.4, .2, .97, .3]]
    raw = model.raw_prediction(p, x)
    assert raw.gradient_status[0, 0] == Status.UNQUALIFIED
    checked = model.evaluate(p, x)
    assert checked.gradient_status[0, 0] == Status.OK
    assert checked.gradient_status[0, 1] == Status.UNDEFINED_DERIVATIVE
    assert checked.value_status[0, 2] == checked.gradient_status[0, 2] == Status.PHYSICAL_ZERO
    assert checked.value_status[0, 3] == checked.gradient_status[0, 3] == Status.INVALID_INPUT
    np.testing.assert_array_equal(raw.values, checked.values)
    with pytest.raises(ValueError, match='Derivative unavailable'):
        model.jacobian(p, x)
    # The native phase-space flag is read but does not alter the species factor.
    changed = manifest()
    changed['selectors']['assume_free_nucleon'] = True
    free = compile_model(changed, interaction=NN, observable=POINT)
    np.testing.assert_array_equal(free.raw_prediction(p, [x[0]]).values, raw.values[:, :1])


def analytic_child(model, multiplier, status=Status.OK):
    def kernel(p, x):
        return multiplier * (p['CKM-Vus']*x[:, 0] + p['SU3-F']**2)

    def prediction(p, x):
        shape = (1, len(x))
        return Prediction(kernel(p, x)[None, :], jnp.full(shape, status),
                          jnp.full(shape, Status.UNQUALIFIED), jnp.full(shape, jnp.nan))

    return replace(model, kernel=kernel, coarse_kernel=kernel,
                   prediction_kernel=prediction, coarse_prediction_kernel=prediction)


def test_alternate_total_rules_and_unreviewed_energy_are_unqualified():
    p = manifest()['parameters']
    nominal = analytic_child(compile_at(TOTAL), 1.)
    alternate = analytic_child(compile_at(TOTAL, numerics=StrangeKaonNumerics(order=4, fine_order=8)), 1.)
    assert nominal.evaluate(p, [[2.]]).gradient_status[0, 0] == Status.OK
    assert nominal.evaluate(p, [[3.]]).gradient_status[0, 0] == Status.UNQUALIFIED
    assert alternate.evaluate(p, [[2.]]).gradient_status[0, 0] == Status.UNQUALIFIED
    with pytest.raises(ValueError, match='Derivative unavailable'):
        alternate.jvp(p, [[2.]], [1., 0., 0., 0., 0., 0.])


def test_sum_checks_each_required_component_and_selected_chain():
    p = manifest()['parameters']
    selected = ('SU3-F', 'CKM-Vus')
    model = compile_at(SUM, SUM_INTERACTION, free_parameters=selected)
    children = tuple(analytic_child(child, factor) for child, factor in zip(model.components, (1., 2., 4.), strict=True))
    model = replace(model, components=children)
    x = [[2.]]
    checked = model.evaluate(p, x)
    raw = model.raw_prediction(p, x)
    np.testing.assert_array_equal(raw.values, checked.values)
    np.testing.assert_array_equal(raw.gradient_status, Status.UNQUALIFIED)
    np.testing.assert_array_equal(checked.gradient_status, Status.OK)
    jacobian = np.array([[14*p['SU3-F'], 14.]])
    np.testing.assert_allclose(model.jacobian(p, x), jacobian)
    np.testing.assert_allclose(model.jvp(p, x, [.4, -.5])[1], jacobian@np.array([.4, -.5]))
    np.testing.assert_allclose(model.vjp(p, x, [-.3])[1], jacobian.T@np.array([-.3]))
    np.testing.assert_array_equal(model.vjp(p, x, [0.])[1], [0., 0.])
    failed = replace(model, components=(children[0], analytic_child(children[1], 2., Status.UNSUPPORTED), children[2]))
    assert np.isnan(failed.evaluate(p, x).total[0])
    with pytest.raises(ValueError, match='Derivative unavailable'):
        failed.jacobian(p, x)

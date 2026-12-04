"""Focused stock dispatch tests. Two physical rows suffice for these operator contracts."""
from dataclasses import replace
from importlib.resources import files
import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from genie_diff_scanner.core import Current, Interaction, Target, compile_model
from genie_diff_scanner.core.contracts import Status
from genie_diff_scanner.models import nuclear_general as nuclear

jax.config.update('jax_enable_x64', True)
SIGN = Interaction(-14, Current.CC, Target(1000060120, 12, 6), 'QEL', 2212)
ANGLE, SCALE = 'CabibboAngle', 'QEL-CC-XSecScale'
INACTIVE = ('nuclear::SRC-Ermv-C', 'nuclear::LFG-MomentumCutOff',
            'IntegralNuclearInfluenceCutoffEnergy', 'nuclear::SRC-Ermv-sigma')
POINT = [[1.]]


@pytest.fixture(scope='module')
def stock():
    manifest = json.loads(files('genie_diff_scanner.assets').joinpath('nieves_g18_signed_manifest.json').read_text())
    selected = (INACTIVE[0], SCALE, ANGLE, *INACTIVE[1:], 'CoulombScale')
    model = compile_model(manifest, interaction=SIGN, observable='nieves_owning_total', free_parameters=selected)
    assert model.piece_sizes == (544, 816)
    return model, manifest['parameters']


@pytest.mark.parametrize('index, rate, tangent', [
    (0, 2.7165352913837492e-11, -7.617852235736703e-13),
    (542, 1.7115638115944223e-11, 5.521600350356941e-13)])
def test_saved_moving_and_stationary(stock, index, rate, tangent):
    # Retained portable central row 0 and original coarse row 536 (stationary).
    model, parameters = stock
    p, x = model._validate(parameters, POINT)
    value, columns, status, gradient, mass = model.piece_kernel(p, x, 0, index, index + 1)
    assert int(status[0]) == int(gradient[0]) == Status.OK
    np.testing.assert_allclose(value / mass, rate, rtol=1e-9, atol=0)
    np.testing.assert_allclose(columns[0, 1] / mass, tangent, rtol=1e-8, atol=0)


@pytest.fixture(scope='module')
def single_atom(stock):
    # Run the actual stationary physics and public reduction with a unit-mass
    # atom fixture. Both rules use that atom to isolate the operator contract.
    model, parameters = stock
    def atom(p, x, rule, start, stop):
        value, columns, status, gradient, mass = model.piece_kernel(p, x, 0, 542, 543)
        return value / mass, columns / mass, status, gradient, jnp.ones_like(mass)
    return replace(model, piece_sizes=(1, 1), piece_kernel=atom), parameters


def test_prefactors_and_inactive_controls(single_atom):
    model, parameters = single_atom
    p = {**parameters, SCALE: 1.17, ANGLE: .31}
    baseline = np.asarray(model.evaluate(p, POINT).total)
    assert baseline[0] > 0
    columns = np.asarray(model.jacobian(p, POINT))[0]
    for key in (SCALE, ANGLE, *INACTIVE):
        col = columns[model.free_parameters.index(key)]
        if key in INACTIVE:
            assert col == 0.
            for factor in (.9, 1.1):
                varied = {**p, key: p[key]*factor}
                np.testing.assert_array_equal(model.evaluate(varied, POINT).total, baseline)
        else:
            for step in (1e-4, 5e-5):
                high = model.evaluate({**p, key: p[key] + step}, POINT).total
                low = model.evaluate({**p, key: p[key] - step}, POINT).total
                np.testing.assert_allclose((high-low)/(2*step), col, rtol=2e-8, atol=0)
    direction = np.arange(1., len(columns)+1)
    np.testing.assert_allclose(model.jvp(p, POINT, direction)[1], columns @ direction, atol=0)
    np.testing.assert_allclose(model.vjp(p, POINT, [-2.])[1], -2*columns, atol=0)
    zero = model.evaluate({**p, SCALE: 0.}, POINT)
    assert zero.value_status.item() == Status.PHYSICAL_ZERO
    assert zero.gradient_status.item() == Status.UNDEFINED_DERIVATIVE


def test_inactive_source_domain(stock):
    model, parameters = stock
    for key, value in [('IntegralNuclearInfluenceCutoffEnergy', 1.), ('nuclear::LFG-MomentumCutOff', .1),
                       ('nuclear::SRC-Fraction', .01), ('nuclear::RFG-NucRemovalE@Pdg=1000060120', -.025)]:
        with pytest.raises(ValueError):
            model.evaluate({**parameters, key: value}, POINT)
    spec = nuclear.HistogramSpec.at(1.)
    for radius in (.014853199940993916, 7.976277473102788):
        kf = nuclear.local_fermi_momentum(radius, nuclear.Target(12, 6))
        def source(cut):
            p = nuclear.LocalParameters(cutoff=cut)
            hist = nuclear.local_histogram(p, kf, spec)
            return hist, nuclear.local_empty_histogram(p, kf, spec)
        hist, atom = source(.7)
        for cutoff in (.63, .77):
            other, other_atom = source(cutoff)
            np.testing.assert_array_equal(hist.masses, other.masses)
            assert atom == other_atom


@pytest.mark.parametrize('bad_rule', [0, 1])
@pytest.mark.parametrize('failure', [Status.INVALID_INPUT, Status.NONCONVERGED])
def test_failed_rule_reaches_public_operators(stock, bad_rule, failure):
    model, p = stock
    def packet(params, points, rule, start, stop):
        status = failure if rule == bad_rule else Status.OK
        return (jnp.ones(1), jnp.zeros((1, 2)), jnp.array([status]),
                jnp.array([Status.OK]), jnp.ones(1))
    reduced = replace(model, piece_sizes=(1, 1), piece_kernel=packet)
    result = reduced.evaluate(p, POINT)
    assert result.value_status.item() == result.gradient_status.item() == failure
    assert np.isnan(result.total.item())
    for fn, args in [(reduced.jacobian, ()), (reduced.jvp, (np.ones(7),)), (reduced.vjp, ([1.],))]:
        with pytest.raises(ValueError):
            fn(p, POINT, *args)


def test_paired_rate_disagreement(stock):
    model, p = stock
    def packet(params, points, rule, start, stop):
        return (jnp.array([1. + rule*.01]), jnp.zeros((1, 2)), jnp.array([Status.OK]),
                jnp.array([Status.OK]), jnp.ones(1))
    reduced = replace(model, piece_sizes=(1, 1), piece_kernel=packet)
    result = reduced.evaluate(p, POINT)
    assert result.value_status.item() == result.gradient_status.item() == Status.NONCONVERGED
    assert np.isnan(result.total.item())


def test_resolved_removal_law(stock):
    from genie_diff_scanner.core.nuclear_input import resolve_nuclear
    from genie_diff_scanner.models.nuclear_measure import conditional_rule

    _, p = stock
    assets = files('genie_diff_scanner.assets')
    manifest = json.loads(assets.joinpath('nieves_g18_signed_manifest.json').read_text())
    resolved = resolve_nuclear(manifest['nuclear_inputs'], target=nuclear.Target(12, 6), base_dir=assets)

    def draw(child, radius):
        return conditional_rule(child, radius, mass=manifest['constants']['initial_mass'],
                                nucleus_mass=manifest['state']['nucleus_mass'], order=2)
    for radius in (.014853199940993916, 7.976277473102788):
        expected = draw(resolved.rebind(p), radius)
        assert expected.valid
        active = np.asarray(expected.weights) > 0
        np.testing.assert_array_equal(np.asarray(expected.removal)[active], .025)
        for key in ('nuclear::SRC-Ermv-C', 'nuclear::SRC-Ermv-sigma'):
            varied = draw(resolved.rebind({**p, key: 1.1*p[key]}), radius)
            for a, b in zip(expected, varied, strict=True):
                np.testing.assert_array_equal(a, b)


def test_dispatch_guards(stock):
    manifest = json.loads(files('genie_diff_scanner.assets').joinpath('nieves_g18_signed_manifest.json').read_text())
    def compile(doc, interaction=SIGN, selected=()):
        return compile_model(doc, interaction=interaction, observable='nieves_owning_total',
                             free_parameters=selected)
    assert compile(manifest).free_parameters == ()
    with pytest.raises(ValueError):
        compile(manifest, Interaction(14, Current.CC, SIGN.target, 'QEL', 2112))
    with pytest.raises(ValueError):
        compile(manifest, selected=('unknown-coordinate',))
    with pytest.raises(ValueError):
        compile({**manifest, 'state': {**manifest['state'], 'removal': .024}})


@pytest.mark.parametrize('failure', [Status.INVALID_INPUT, Status.NONCONVERGED])
def test_node_failure_propagates(monkeypatch, failure):
    from genie_diff_scanner.core.contracts import Prediction
    from genie_diff_scanner.models import nuclear_nieves_local_coulomb

    def failed(*args, **kwargs):
        return Prediction(jnp.array([1.]), jnp.array([failure]), jnp.array([failure]), jnp.array([0.]))
    monkeypatch.setattr(nuclear_nieves_local_coulomb, 'moving_response', failed)
    manifest = json.loads(files('genie_diff_scanner.assets').joinpath('nieves_g18_signed_manifest.json').read_text())
    owner = compile_model(manifest, interaction=SIGN, observable='nieves_owning_total', free_parameters=(ANGLE,))
    def reduced(p, x, rule, start, stop):
        rate, cols, status, gradient, mass = owner.piece_kernel(p, x, rule, 0, 1)
        return rate / mass, cols / mass, status, gradient, jnp.ones_like(mass)
    model = replace(owner, piece_sizes=(1, 1), piece_kernel=reduced)
    prediction = model.evaluate(manifest['parameters'], POINT)
    assert prediction.value_status.item() == prediction.gradient_status.item() == failure
    assert np.isnan(prediction.total.item())


@pytest.mark.parametrize('index', [0, 542])
def test_stock_tensor_columns(index):
    manifest = json.loads(files('genie_diff_scanner.assets').joinpath('nieves_g18_signed_manifest.json').read_text())
    selected = ('QEL-Ma', 'CoulombScale', 'BBA07-Gep-a1', 'nuclear::RFG-NucRemovalE@Pdg=1000060120')
    model = compile_model(manifest, interaction=SIGN, observable='nieves_owning_total',
                          free_parameters=selected)
    parameters = manifest['parameters']

    rate_model = compile_model(manifest, interaction=SIGN, observable='nieves_owning_total', free_parameters=())

    def piece(parameters, owner=model):
        p, x = owner._validate(parameters, POINT)
        value, columns, status, gradient, _ = owner.piece_kernel(p, x, 0, index, index + 1)
        assert int(status[0]) == int(gradient[0]) == Status.OK
        return np.asarray(value)[0], np.asarray(columns)[0]

    value, columns = piece(parameters)
    # Linked stock GENIE, centered displacements of 0.1 and 0.05 MeV.
    native = {0: (-1.0403159607832301e-10, -1.0403159802368379e-10),
              542: (-2.8569973630691085e-11, -2.856998248355928e-11)}
    p, x = rate_model._validate(parameters, POINT)
    mass = float(rate_model.piece_kernel(p, x, 0, index, index+1)[4][0])
    np.testing.assert_allclose(columns[-1]/mass, native[index], rtol=3.e-5, atol=0.)
    for k, derivative in zip(selected, columns, strict=True):
        for h in (1.e-4, 5.e-5):
            high, _ = piece({**parameters, k: parameters[k] + h}, rate_model)
            low, _ = piece({**parameters, k: parameters[k] - h}, rate_model)
            np.testing.assert_allclose((high-low)/(2*h), derivative, rtol=3.e-5, atol=1.e-8*value)


@pytest.mark.parametrize('key,expected', [('nuclear::SRC-Fraction', Status.UNDEFINED_DERIVATIVE),
                                          ('nuclear::LFG-MomentumMax', Status.UNQUALIFIED)])
def test_nominal_source_edge_status(key, expected):
    manifest = json.loads(files('genie_diff_scanner.assets').joinpath('nieves_g18_signed_manifest.json').read_text())
    model = compile_model(manifest, interaction=SIGN, observable='nieves_owning_total', free_parameters=(key,))
    def packet(p, x, rule, start, stop):
        return jnp.ones(1), jnp.zeros((1,0)), jnp.zeros(1,int), jnp.zeros(1,int), jnp.ones(1)
    model = replace(model, piece_sizes=(1,1), piece_kernel=packet)
    p = manifest['parameters']
    prediction = model.evaluate(p, POINT)
    assert prediction.value_status.item() == Status.OK and prediction.gradient_status.item() == expected
    with pytest.raises(ValueError):
        model.jacobian(p, POINT)


@pytest.mark.parametrize('index', [0, 542])
def test_radius_weight_and_potential(index):
    manifest = json.loads(files('genie_diff_scanner.assets').joinpath('nieves_g18_signed_manifest.json').read_text())
    model = compile_model(manifest, interaction=SIGN, observable='nieves_owning_total', free_parameters=('NUCL-R0',))
    rate = compile_model(manifest, interaction=SIGN, observable='nieves_owning_total', free_parameters=())
    def evaluate(owner, displacement):
        p, x = owner._validate({**manifest['parameters'], 'NUCL-R0': 1.4+displacement}, POINT)
        value, columns, status, gradient, _ = owner.piece_kernel(p, x, 0, index, index+1)
        assert int(status[0]) == int(gradient[0]) == Status.OK
        return float(value[0]), np.asarray(columns)[0]
    central, (slope,) = evaluate(model, 0.)
    for step in (.00005,.000025):
        upper, _ = evaluate(rate, step)
        lower, _ = evaluate(rate, -step)
        np.testing.assert_allclose((upper-lower)/(2*step), slope, atol=3.e-6*central, rtol=3.e-6)


def test_unresolved_column_preserves_converged_rate(stock):
    model, parameters = stock
    def packet(p, x, rule, start, stop):
        return jnp.ones(1), jnp.full((1,2), rule*1.e-4), jnp.zeros(1,int), jnp.zeros(1,int), jnp.ones(1)
    model = replace(model, piece_sizes=(1,1), piece_kernel=packet)
    result = model.evaluate(parameters, POINT)
    assert result.value_status.item() == Status.OK and result.total.item() == 1.
    assert result.gradient_status.item() == Status.NONCONVERGED
    with pytest.raises(ValueError):
        model.jvp(parameters, POINT, np.ones(len(model.free_parameters)))


def test_contact_rule_rate_is_independent_of_selected_columns():
    manifest = json.loads(files('genie_diff_scanner.assets').joinpath('nieves_g18_signed_manifest.json').read_text())
    manifest['stock_radius_contact_rule'] = True
    def compile_owner(selected):
        return compile_model(manifest, interaction=SIGN, observable='nieves_owning_total',
                             free_parameters=selected)
    value_only = compile_owner(())
    with_radius = compile_owner(('NUCL-R0',))
    def evaluate(owner, r0):
        parameters, points = owner._validate({**manifest['parameters'], 'NUCL-R0': r0}, POINT)
        rate, columns, status, gradient, mass = owner.piece_kernel(parameters, points, 0, 542, 543)
        assert int(status[0]) == int(gradient[0]) == Status.OK
        assert float(mass[0]) > 0.
        return float(rate[0]), np.asarray(columns)[0]
    r0 = manifest['parameters']['NUCL-R0']
    rate, (column,) = evaluate(with_radius, r0)
    np.testing.assert_allclose(evaluate(value_only, r0)[0], rate, rtol=1e-13, atol=0.)
    for step in (5e-5, 2.5e-5):
        upper, _ = evaluate(value_only, r0+step)
        lower, _ = evaluate(value_only, r0-step)
        np.testing.assert_allclose((upper-lower)/(2*step), column, rtol=3e-6, atol=3e-6*rate)

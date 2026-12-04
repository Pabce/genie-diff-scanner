"""Small geometry and measure checks; response convergence is a separate audit."""

import json
import math
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from genie_diff_scanner.core.contracts import Prediction, Status
from genie_diff_scanner.models import free_weak as w
from genie_diff_scanner.models import nuclear_general as n
from genie_diff_scanner.models import nuclear_qel_com as q
from genie_diff_scanner.models import nuclear_qel_local as l
from genie_diff_scanner.models import nuclear_radial as radial

jax.config.update('jax_enable_x64', True)

MEDIUM = l.Medium(11.1748631, 10.2540193, 11.1916902, .1973269804, .1973269804)
SPEC = q.Spec(n.Target(12, 6, True), 14)
LOCAL = n.LocalParameters(1.0005, .70037, .2)
RADIAL_SPEC = radial.RadialSpec(n.HistogramSpec.at(LOCAL.pmax), momentum_dependent=True,
                               force_positive=True)
ETA, RADIUS, ENERGY = .0317, .6697202237296183, .8
FIXTURE = (Path(__file__).resolve().parents[1] / 'audit/full-port-execution-2026-10-31'
           / 'nuclear-qel-local/standalone-v1/fixture.json')


@pytest.fixture
def parameters():
    return json.loads(FIXTURE.read_text())['parameters']


def _scalar_geometry(p, eta, radius):
    """Independent scalar evaluation of threshold and recoil kinematics."""
    u = (radius / 1.69)**2
    density = (1 + 1.08*u)*math.exp(-u)/((5.568 + 8.353*1.08)*1.69**3)
    k = MEDIUM.local_hbarc*(18*math.pi**2*density)**(1/3)
    mi, mf = w.NEUTRON_MASS, w.PROTON_MASS
    removal = math.hypot(mi, k) + eta - math.hypot(mi, p)
    bound = MEDIUM.nucleus_mass - math.hypot(MEDIUM.nucleus_mass + removal - mi, p)
    pauli = math.hypot(mf, k)
    join = math.sqrt(pauli**2-mi**2)
    cap = math.sqrt((math.hypot(mi, k) + eta)**2-mi**2)
    return k, bound, pauli, join, cap


def _scalar_root(eta, radius):
    """Bracket the orientation cosine from collinear momenta, not H itself."""
    _, _, _, join, cap = _scalar_geometry(0., eta, radius)
    lo, hi = .1, join
    for _ in range(50):
        p = (lo + hi)/2
        k, bound, pauli, _, _ = _scalar_geometry(p, eta, radius)
        lp = math.sqrt((ENERGY + bound - pauli)**2-w.LEPTON_MASSES[14]**2)
        if lp + k > ENERGY + p:
            lo = p
        else:
            hi = p
    return (lo + hi)/2, join, cap


def _boundary(eta, radius):
    return l.pauli_forward_boundary(radius, eta, MEDIUM, SPEC, ENERGY)


def _rule(eta, radius, *, order=4):
    return l.pauli_forward_momentum_rule(
        LOCAL, radial.RadialParameters(1.4, eta), MEDIUM, SPEC, RADIAL_SPEC,
        ENERGY, radius, order=order)


def test_forward_boundary_enters_orientation_and_moves_live():
    boundary = _boundary(ETA, RADIUS)
    p, join = boundary.momentum, boundary.join
    expected, expected_join, _ = _scalar_root(ETA, RADIUS)
    assert bool(boundary.valid) and bool(boundary.competing_roots_clear)
    assert abs(float(boundary.residual)) < 5e-14
    assert boundary.bracket_residuals[0] > 0 > boundary.bracket_residuals[1]
    assert boundary.slope < 0
    assert float(p) == pytest.approx(expected, abs=5e-14)
    assert float(join) == pytest.approx(expected_join, abs=5e-14)
    assert .16359855 < p < .169696876 < join

    for offset, panels in ((-1e-5, 1), (1e-5, 2)):
        momentum = p + offset
        k, _, _, _, _ = _scalar_geometry(float(momentum), ETA, RADIUS)
        removal = math.hypot(w.NEUTRON_MASS, k) + ETA - math.hypot(w.NEUTRON_MASS, momentum)
        rule = l.orientation_rule(momentum, removal, RADIUS, MEDIUM, SPEC, ENERGY, order=3)
        assert bool(rule.valid) and not bool(rule.degenerate)
        assert np.count_nonzero(np.diff(rule.edges) > 1e-12) == panels

    live = jax.jit(lambda x: _boundary(x[0], x[1]).momentum)
    x = jnp.array([ETA, RADIUS])
    for i, step in enumerate((1e-5, 1e-4)):
        tangent = jnp.eye(2)[i]
        _, actual = jax.jvp(live, (x,), (tangent,))
        plus = _scalar_root(*(x + step*tangent).tolist())[0]
        minus = _scalar_root(*(x - step*tangent).tolist())[0]
        assert float(actual) == pytest.approx((plus-minus)/(2*step), rel=3e-7, abs=2e-10)


def _histogram_oracle(eta, radius):
    """Integrate the original uniform bins directly, before any compression."""
    p, join, cap = _scalar_root(eta, radius)
    k, _, _, _, _ = _scalar_geometry(0., eta, radius)
    hist = n.local_histogram(LOCAL, jnp.asarray(k), RADIAL_SPEC.histogram)
    edges, masses = np.asarray(hist.edges), np.asarray(hist.masses)
    density = masses/np.diff(edges)
    moments = []
    for left, right in zip((0., p, join), (p, join, cap)):
        lo = np.maximum(edges[:-1], left)
        hi = np.maximum(lo, np.minimum(edges[1:], right))
        moments.append([density @ ((hi**d-lo**d)/d) for d in (1, 3, 6)])
    moments = np.asarray(moments)
    acceptance = moments[:, 0].sum()
    return np.r_[acceptance, (moments/acceptance).ravel()]


def test_split_preserves_piece_moments_and_their_removal_radius_derivatives():
    order = 4
    rule, degenerate, supported = _rule(ETA, RADIUS, order=order)
    assert bool(supported) and bool(rule.valid) and not bool(degenerate)
    p, join, cap = _scalar_root(ETA, RADIUS)
    for nodes, lo, hi in zip(np.asarray(rule.momentum).reshape(3, order),
                             (0., p, join), (p, join, cap)):
        assert np.all((nodes > lo) & (nodes < hi))
    assert np.all(np.asarray(rule.weights) > 0.)
    assert float(jnp.sum(rule.weights)) == pytest.approx(1., abs=3e-14)
    k, _, _, _, _ = _scalar_geometry(0., ETA, RADIUS)
    expected_removal = math.hypot(w.NEUTRON_MASS, k) + ETA - np.hypot(w.NEUTRON_MASS, rule.momentum)
    np.testing.assert_allclose(rule.removal, expected_removal, rtol=0, atol=5e-15)

    @jax.jit
    def observable(x):
        rule, _, _ = _rule(x[0], x[1], order=order)
        nodes = rule.momentum.reshape(3, order)
        weights = rule.weights.reshape(3, order)
        moments = jnp.stack([jnp.sum(weights*nodes**d, axis=1) for d in (0, 2, 5)], axis=1)
        return jnp.r_[rule.acceptance, moments.ravel()]

    x = jnp.array([ETA, RADIUS])
    got = observable(x)
    np.testing.assert_allclose(got, _histogram_oracle(ETA, RADIUS), rtol=0, atol=3e-13)
    legacy, _ = l.momentum_rule(LOCAL, radial.RadialParameters(1.4, ETA), MEDIUM, SPEC,
                               RADIAL_SPEC, RADIUS, order=order)
    np.testing.assert_allclose(got[1:].reshape(3, -1).sum(axis=0),
                               [jnp.sum(legacy.weights*legacy.momentum**d) for d in (0, 2, 5)],
                               rtol=0, atol=3e-13)
    for i, step in enumerate((1e-5, 1e-4)):
        tangent = jnp.eye(2)[i]
        _, actual = jax.jvp(observable, (x,), (tangent,))
        plus = _histogram_oracle(*(x + step*tangent).tolist())
        minus = _histogram_oracle(*(x - step*tangent).tolist())
        np.testing.assert_allclose(actual, (plus-minus)/(2*step), rtol=2e-6, atol=3e-9)
        assert float(actual[1::3].sum()) == pytest.approx(0., abs=3e-13)


@pytest.mark.parametrize(('spec', 'radial_spec'), [
    (replace(SPEC, do_pauli=False), RADIAL_SPEC),
    (SPEC, replace(RADIAL_SPEC, momentum_dependent=False)),
])
def test_unsupported_static_partition_does_not_fall_back(spec, radial_spec, parameters):
    with pytest.raises(NotImplementedError, match='Pauli-forward'):
        l.fixed_radius(parameters, LOCAL, radial.RadialParameters(1.4, ETA), MEDIUM, spec,
                       radial_spec, ENERGY, RADIUS, momentum_partition='pauli-forward')


def test_fixed_radius_preserves_default_and_reports_unsupported_dynamic_profile(monkeypatch, parameters):
    # Exercise the public momentum partition, status propagation and forward
    # fold dispatch without evaluating the expensive physical angular response.
    def toy_response(_parameters, initial, _spec, _energy, *args, **kwargs):
        value = jnp.atleast_1d(jnp.exp(4*jnp.dot(initial.momentum, initial.momentum)))
        status = jnp.array([Status.OK])
        return Prediction(value, status, status, jnp.full((1,), jnp.nan))

    monkeypatch.setattr(l.q, 'differential', toy_response)
    monkeypatch.setattr(l.angular, 'integral', toy_response)

    def evaluate(eta, energy=ENERGY, **options):
        return l.fixed_radius(parameters, LOCAL, radial.RadialParameters(1.4, eta), MEDIUM, SPEC,
                              RADIAL_SPEC, energy, RADIUS, momentum_order=2,
                              orientation_order=3, angular_order=2, phi_order=2, **options)

    default = evaluate(ETA)
    explicit = evaluate(ETA, momentum_partition='join')
    for got, expected in zip(default, explicit):
        np.testing.assert_array_equal(got, expected)
    assert int(default.value_status[0]) == Status.OK
    split = evaluate(ETA, momentum_partition='pauli-forward')
    assert int(split.value_status[0]) == int(split.gradient_status[0]) == Status.OK
    assert np.isfinite(split.total)
    assert float(split.total) != float(default.total)

    # eta=.3 leaves a valid histogram but removes the interior forward crossing.
    assert bool(l.momentum_rule(LOCAL, radial.RadialParameters(1.4, .3), MEDIUM, SPEC,
                                RADIAL_SPEC, RADIUS, order=2)[0].valid)
    unsupported = evaluate(.3, momentum_partition='pauli-forward')
    assert int(unsupported.value_status[0]) == int(unsupported.gradient_status[0]) == Status.UNSUPPORTED
    assert np.isnan(unsupported.total)

    invalid = evaluate(ETA, energy=-ENERGY, momentum_partition='pauli-forward')
    assert int(invalid.value_status[0]) == int(invalid.gradient_status[0]) == Status.INVALID_INPUT
    assert np.isnan(invalid.total)

"""Geometry and rule checks for the opt-in prejoin/postjoin branch."""
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from genie_diff_scanner.models import nuclear_general as n, nuclear_qel_com as q
from genie_diff_scanner.models import nuclear_qel_local as l, nuclear_radial as radial

sys.path.insert(0, str(Path(__file__).resolve().parents[1] /
                      'audit/full-port-execution-2026-11-09/prejoin-radius-v1'))
from geometry import ANCHORS, ETA, geometry

jax.config.update('jax_enable_x64', True)
MEDIUM = l.Medium(11.1748631, 10.2540193, 11.1916902, .19732698040000002, .19732698040000002)
SPEC = q.Spec(n.Target(12, 6, True), 14)
LOCAL = n.LocalParameters(1.0005, .70037, .2)
RADIAL = radial.RadialSpec(n.HistogramSpec.at(LOCAL.pmax), momentum_dependent=True, force_positive=True)


def boundary(v):
    return l.q0_forward_boundary(v[1], v[0], MEDIUM, SPEC, .8)


def rule(v):
    return l.q0_forward_momentum_rule(LOCAL, radial.RadialParameters(1.4, v[0]),
                                      MEDIUM, SPEC, RADIAL, .8, v[1], order=4)


@pytest.mark.parametrize('anchor', tuple(ANCHORS))
def test_q0_forward_root_and_implicit_tangents(anchor):
    v = jnp.asarray([ETA, ANCHORS[anchor]])
    actual = jax.jit(boundary)(v)
    expect = geometry(ANCHORS[anchor])
    assert actual.valid and actual.competing_roots_clear
    assert float(actual.momentum) == pytest.approx(expect['momentum'], abs=2e-13)
    assert float(actual.join) == pytest.approx(expect['join'], abs=2e-13)
    assert float(actual.residual) == pytest.approx(0., abs=5e-15)
    assert float(actual.slope) == pytest.approx(expect['slope'], abs=2e-13)
    f = jax.jit(lambda point: boundary(point).momentum)
    directions = [expect['momentum_eta'], expect['momentum_radius']]
    np.testing.assert_allclose(jax.jacfwd(f)(v), directions, atol=1e-12, rtol=1e-11)
    np.testing.assert_allclose(jax.grad(f)(v), directions, atol=1e-12, rtol=1e-11)


@pytest.mark.parametrize('anchor', ('center', 'outer'))
def test_q0_forward_measure_and_empty_piece(anchor):
    v = jnp.asarray([ETA, ANCHORS[anchor]])
    expect = geometry(ANCHORS[anchor])
    measure,degenerate,supported = jax.jit(rule)(v)
    assert supported and measure.valid and not degenerate
    assert float(jnp.sum(measure.weights)) == pytest.approx(1., abs=2e-14)
    assert bool(jnp.all(measure.weights[4:] > 0.))
    if anchor == 'outer':
        np.testing.assert_array_equal(measure.weights[:4], 0.)
        np.testing.assert_array_equal(measure.momentum[:4], 0.)
    else:
        assert bool(jnp.all((measure.momentum[:4] > 0)&(measure.momentum[:4] < expect['join'])))
    assert bool(jnp.all((measure.momentum[4:8] > expect['join'])&(measure.momentum[4:8] < expect['momentum'])))
    assert bool(jnp.all((measure.momentum[8:] > expect['momentum'])&(measure.momentum[8:] < expect['cap'])))
    jac = jax.jacfwd(lambda point: rule(point)[0].weights)(v)
    np.testing.assert_allclose(np.sum(jac, axis=0), 0., atol=1e-12)
    if anchor == 'outer':
        np.testing.assert_array_equal(jac[:4], 0.)


def test_dense_input_does_not_fall_back_to_q0_forward():
    measure,_,supported = rule(jnp.asarray([ETA, .6697202237296183]))
    assert measure.valid and not supported

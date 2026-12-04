"""Physical-basis identities for the isolated massless operator layer."""
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import apfel_zm_operators as m
from genie_diff_scanner.core.contracts import Status


def parameters():
    values = (.974, .225, .0037, .224, .973, .041, .0088, .04, .999,
              .23126, 80.379, 91.1876, 0.)
    return {k: jnp.asarray(v, dtype=jnp.float64) for k, v in zip(m.PARAMETER_KEYS, values)}


def basis(plus, minus, gluon):
    # Independent definition in flavor order u,d,s,c,b,t.
    sums = lambda p: [sum(p[:k-1])-(k-1)*p[k-1] for k in range(2, 7)]
    return jnp.asarray([0., sum(plus), gluon, sum(minus), *sums(minus), *sums(plus)])


def test_cc_lo_physical_pairs_and_target_sign():
    p = parameters(); coeff = jnp.zeros((3, 5)); plus = np.array([1., 2., 3., 4., 5., 6.])
    minus = np.array([.2, .3, .4, .5, .6, .7]); ev = basis(plus, minus, .8)
    groups = [[(0, 1, 'Mud'), (0, 2, 'Mus')],
              [(3, 1, 'Mcd'), (3, 2, 'Mcs')],
              [(0, 4, 'Mub'), (3, 4, 'Mcb')],
              [(5, 1, 'Mtd'), (5, 2, 'Mts'), (5, 4, 'Mtb')]]
    for target in ('proton', 'neutron'):
        qp, qm = plus.copy(), minus.copy()
        if target == 'neutron':
            qp[[0, 1]] = qp[[1, 0]]; qm[[0, 1]] = qm[[1, 0]]
        for eta in (-1, 1):
            result = m.assemble(coeff, 0., 100., p, nf=6, current='CC',
                                target=target, probe_sign=eta)
            actual = np.asarray(jnp.einsum('hps,p->hs', result.operators[0], ev))
            expected = [[sum(float(p[k])**2*(qp[i]+qp[j]+eta*(qm[j]-qm[i])) for i,j,k in group),
                         0., sum(float(p[k])**2*(qm[i]+qm[j]+eta*(qp[j]-qp[i])) for i,j,k in group)]
                        for group in groups]
            np.testing.assert_allclose(actual, expected, rtol=2e-15, atol=2e-15)
            assert np.all(np.asarray(result.operators[1:]) == 0)


def test_nc_nf_projection_retains_inactive_singlet():
    p = parameters(); plus = np.array([1., 2., 3., 4., 5., 6.]); minus = plus/10
    ev = basis(plus, minus, 0.)
    r = m.assemble(jnp.zeros((2, 5)), 0., 4., p, nf=3, current='NC',
                   target='proton', probe_sign=1)
    actual = np.asarray(jnp.einsum('hps,p->hs', r.operators[0], ev))
    s = float(p['Sin2ThW']); z = 4/(4+float(p['MassZ'])**2)/(4*s*(1-s))
    v = np.array([.5-4*s/3, -.5+2*s/3, -.5+2*s/3]); a = np.array([.5, -.5, -.5])
    projected = plus[:3]+sum(plus[3:])/3
    expected = np.sum(.5*(v*v+a*a)*z*z*projected)
    assert actual[0, 0] == pytest.approx(expected, rel=2e-15)
    assert np.all(actual[1:] == 0)


def test_literal_operator_cast_has_no_straight_through_ad():
    p = parameters(); coeff = jnp.ones((2, 5))
    def fn(theta):
        return m.assemble(coeff, .2, 100., p | {'Mud': theta}, nf=6,
            current='CC', target='proton', probe_sign=1,
            operator_storage='float32').operators
    primal, tangent = jax.jvp(jax.jit(fn), (p['Mud'],), (jnp.asarray(1.),))
    assert np.isfinite(primal).all()
    assert np.isnan(tangent).all()
    assert np.isnan(jax.grad(lambda z: jnp.sum(fn(z)))(p['Mud']))


def test_invalid_input_is_not_inactive_zero():
    p = parameters() | {'Mtb': jnp.nan}
    r = m.assemble(jnp.zeros((2, 5)), 0., 1., p, nf=3,
                   current='CC', target='proton', probe_sign=1)
    assert r.value_status == Status.INVALID_INPUT and np.isnan(r.operators).all()

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import quad
from genie_diff_scanner.models import strange_kaon as density, strange_kaon_integrals as model
from genie_diff_scanner.core import Prediction, Status, Target

C = density.Constants(1.16639e-5, .939565413, .938272081, .493677, .497611,
                      1.197449, 1.192642, 1.115683, .547862, .134977, .13957)
ARGS = dict(reaction='NN', hit_mass=C.neutron_mass, lepton_mass=.105658, constants=C)


def test_full_outgoing_edges_and_native_support_intersections():
    for e in (.8, 2., 4.):
        b = model.support(e, **ARGS)
        assert b.valid and b.nonempty and b.supported
        m, ml, r = C.neutron_mass, ARGS['lepton_mass'], C.neutron_mass+C.kaon_charged_mass
        def w2(p, ct):
            el = np.sqrt(p*p+ml*ml)
            return m*m+ml*ml+2*m*e-2*(e+m)*el+2*e*p*ct
        np.testing.assert_allclose(w2(b.momentum_upper, 1.), r*r, atol=4e-15)
        if b.momentum_backward>0:
            np.testing.assert_allclose(w2(b.momentum_backward, -1.), r*r, atol=4e-15)
            assert b.momentum_lower==0
        else:
            assert b.momentum_lower>0
            np.testing.assert_allclose(w2(b.momentum_lower, 1.), r*r, atol=4e-15)
        points, weights, _ = model.rule(e, **ARGS, momentum_order=5, angular_order=5, kaon_order=5)
        for (tl, tk, ct), wt in zip(points, weights):
            if wt==0:
                continue
            context, _, early, feasible = density.geometry(e, tl, tk, ct, **ARGS)
            assert not early and feasible and abs(context['angkq'])<1
            assert -1<ct<1 and tl>0 and tk>0


def test_rule_ordinary_measure_matches_independent_energy_integral():
    # Integrate dTl dTk dct for a constant dphi-integrated density. The oracle
    # solves the squared recoil-cosine quadratic, separately from the boost map.
    e, ml, m, mk = 2., ARGS['lepton_mass'], C.neutron_mass, C.kaon_charged_mass
    b = model.support(e, **ARGS)
    emax = np.sqrt(float(b.momentum_upper)**2+ml*ml)
    eback = np.sqrt(float(b.momentum_backward)**2+ml*ml)
    def outer(el):
        p = np.sqrt(el*el-ml*ml)
        cl = max(-1., ((m+mk)**2-m*m-ml*ml-2*m*e+2*(e+m)*el)/(2*e*p))
        def inner(ct):
            q2 = p*p+e*e-2*e*p*ct
            h = e-el+m
            w2 = h*h-q2
            d = w2+mk*mk-m*m
            qa, qb, qc = w2, -h*d, (d*d+4*q2*mk*mk)/4
            disc = max(0., qb*qb-4*qa*qc)
            hi = (-qb+np.sqrt(disc))/(2*qa)
            lo = qc/(qa*hi)
            return min(hi-mk, e-el-mk)-max(0., lo-mk)
        return quad(inner, cl, 1., epsabs=1e-12, epsrel=2e-10)[0]
    reference = quad(outer, ml, emax, points=[eback], epsabs=2e-10, epsrel=2e-9)[0]
    _, weights, _ = model.rule(e, **ARGS, momentum_order=64, angular_order=64, kaon_order=2)
    np.testing.assert_allclose(jnp.sum(weights), reference, rtol=3e-8)


def test_full_measure_all_six_derivatives_and_species_count_once(monkeypatch):
    def polynomial(parameters, energy, tl, tk, ct, **kwargs):
        p = jnp.asarray([parameters[k] for k in density.KEYS])
        v = kwargs['target'].A-kwargs['target'].Z
        value = v*jnp.sum(p*p*jnp.arange(1, 7))
        return Prediction(value[None], jnp.asarray([Status.OK]),
                          jnp.asarray([Status.UNQUALIFIED]), jnp.asarray([jnp.nan]))
    monkeypatch.setattr(model.azimuth, 'azimuth', polynomial)
    p = jnp.asarray([.2, .1, .8, .4, 2.7, -1.9])
    opts = dict(**ARGS, target=Target(1000060120, 12, 6), probe_pdg=14,
                momentum_order=4, angular_order=4, kaon_order=2)
    fn = lambda v: model.prediction(dict(zip(density.KEYS, v)), 2., **opts).values[0]
    _, weights, _ = model.rule(2., **ARGS, momentum_order=4, angular_order=4, kaon_order=2)
    measure = float(jnp.sum(weights))
    np.testing.assert_allclose(fn(p), 6*measure*np.sum(np.asarray(p)**2*np.arange(1, 7)))
    np.testing.assert_allclose(jax.jacfwd(fn)(p), 12*measure*p*jnp.arange(1, 7))


def test_threshold_invalid_overflow_and_unimplemented_channels_distinct():
    threshold = ((C.neutron_mass+ARGS['lepton_mass']+C.kaon_charged_mass)**2-C.neutron_mass**2)/(2*C.neutron_mass)
    b = model.support(threshold, **ARGS)
    assert b.valid and not b.nonempty and b.supported
    assert not model.support(float('nan'), **ARGS).valid
    large = C._replace(neutron_mass=1e150, kaon_charged_mass=.5e150)
    b = model.support(3e150, reaction='NN', hit_mass=1e150, lepton_mass=.1e150, constants=large)
    assert b.valid and not b.nonempty and not b.supported
    with pytest.raises(NotImplementedError):
        model.support(2., **dict(ARGS, reaction='NP'))
    with pytest.raises(ValueError):
        model.rule(2., **ARGS, momentum_order=1)

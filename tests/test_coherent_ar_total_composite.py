"""Full-support composite-rule measure and padded-child failure checks."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from test_coherent_ar_integrals import options
from genie_diff_scanner.models import coherent_ar_total_composite as model,coherent_ar_projection as child
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
from genie_diff_scanner.core.contracts import Status


def test_padded_rule_skips_child_at_zero_weight_midpoints(monkeypatch):
    opts=options();edges,_=model.energy_edges(1.,**opts)
    midpoints=(edges[:-1]+edges[1:])/2
    # Even-order Gauss nodes avoid exact midpoints; padded nodes use u=1/2.
    def density(e,el,*args,**kwargs):
        bad=jnp.any(el==midpoints)
        return child.Result(jnp.where(bad,jnp.nan,el),jnp.where(bad,Status.UNQUALIFIED,Status.OK),jnp.asarray(Status.UNQUALIFIED),jnp.nan)
    monkeypatch.setattr(model.projection,'outgoing_density',density)
    rule=model.panel_rule((2,4,2,8,2,2,2,2,2));qr=gauss_legendre(96)
    actual=model.integral(1.,rule,qr,**opts)
    reference=model.integral(1.,gauss_legendre(4),qr,**opts)
    assert actual.value_status[0]==Status.OK and np.isfinite(actual.total)
    np.testing.assert_allclose(actual.total,reference.total,rtol=5e-14)


def test_composite_live_energy_derivative_preserves_measure(monkeypatch):
    monkeypatch.setattr(model.projection,'outgoing_density',lambda e,el,*a,**k:child.Result(el,jnp.asarray(Status.OK),jnp.asarray(Status.UNQUALIFIED),jnp.nan))
    opts=options();rule=model.panel_rule((2,4,2,8,2,2,2,2,2));qr=gauss_legendre(96)
    fn=lambda e:model.integral(e,rule,qr,**opts).total
    ref=lambda e:model.integral(e,gauss_legendre(4),qr,**opts).total
    np.testing.assert_allclose(jax.jacfwd(fn)(1.),jax.jacfwd(ref)(1.),rtol=3e-13)
    np.testing.assert_allclose(jax.jacrev(fn)(1.),jax.jacfwd(ref)(1.),rtol=3e-13)


def test_malformed_rule_policies_and_negative_weights(monkeypatch):
    for orders in ((2,)*8,(2,)*8+(True,),(2,)*8+(0,)):
        with pytest.raises(ValueError):model.panel_rule(orders)
    monkeypatch.setattr(model.projection,'outgoing_density',lambda *a,**k:child.Result(jnp.asarray(1.),jnp.asarray(Status.OK),jnp.asarray(Status.UNQUALIFIED),jnp.nan))
    rule=model.panel_rule((2,)*9);bad=(rule[0],rule[1].at[0,0].set(-.5))
    r=model.integral(1.,bad,gauss_legendre(2),**options())
    assert r.value_status[0]==Status.INVALID_INPUT and np.isnan(r.total)


def test_exact_energy_operator_reverse_and_second_derivative(monkeypatch):
    monkeypatch.setattr(model.projection,'outgoing_density',lambda e,el,*a,**k:child.Result(e*el,jnp.asarray(Status.OK),jnp.asarray(Status.UNQUALIFIED),jnp.nan))
    opts=options();er=model.panel_rule((2,4,2,8,2,2,2,2,2));qr=gauss_legendre(96)
    raw=lambda e:model.integral(e,er,qr,**opts).total
    selected=model.incident_energy_operator(er,qr,**opts)
    np.testing.assert_allclose(selected(1.),raw(1.),rtol=1e-14)
    want=jax.jacfwd(raw)(1.)
    np.testing.assert_allclose(jax.jacfwd(selected)(1.),want,rtol=2e-13)
    np.testing.assert_allclose(jax.jacrev(selected)(1.),want,rtol=2e-13)
    np.testing.assert_allclose(jax.grad(jax.grad(selected))(1.),jax.jacfwd(jax.jacfwd(raw))(1.),rtol=2e-12)


def test_explicit_panel_sum_equals_full_total_and_derivative(monkeypatch):
    monkeypatch.setattr(model.projection,'outgoing_density',lambda e,el,*a,**k:child.Result(el,jnp.asarray(Status.OK),jnp.asarray(Status.UNQUALIFIED),jnp.nan))
    opts=options();er=model.panel_rule((2,4,2,8,2,2,2,2,2));qr=gauss_legendre(96)
    full=lambda e:model.integral(e,er,qr,**opts).total
    parts=lambda e:sum(model.panel_contribution(e,k,er,qr,**opts).total for k in range(9))
    np.testing.assert_allclose(parts(1.),full(1.),rtol=1e-14)
    np.testing.assert_allclose(jax.jacfwd(parts)(1.),jax.jacfwd(full)(1.),rtol=2e-13)

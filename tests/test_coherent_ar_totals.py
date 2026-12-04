"""Independent analytic support-area checks for the raw AR full total."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from test_coherent_ar_integrals import options
from genie_diff_scanner.models import coherent_ar_totals as model,coherent_ar_projection as child
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
from genie_diff_scanner.core.contracts import Status


def constant_child(*args,**kwargs):
    return child.Result(jnp.asarray(1.),jnp.asarray(Status.OK),jnp.asarray(Status.UNQUALIFIED),jnp.asarray(jnp.nan))


def exact_nc_area(e,opts):
    wc=opts['wrapper_constants'];m=wc.nucleon_mass;eps=wc.epsilon
    lo=eps*e;hi=(1-eps)*e-wc.pion_mass
    split=m*(1-eps)*e/(2*e+m*(1-eps))
    # Below split the physical backward bound wins; above it native x<1-eps.
    low=(2+eps*m/e)*(split-lo)-eps*m*jnp.log(split/lo)
    high=m*(1-2*eps)*(jnp.log(hi/split)-(hi-split)/e)
    return low+high


def test_full_nc_area_and_live_energy_derivative(monkeypatch):
    monkeypatch.setattr(model.projection,'outgoing_density',constant_child)
    opts=options();rule=gauss_legendre(32);fn=lambda e:model.integral(e,rule,rule,**opts).total
    r=model.integral(1.,rule,rule,**opts)
    assert r.values.shape==(1,) and r.value_status[0]==Status.OK and r.gradient_status[0]==Status.UNQUALIFIED and np.isnan(r.errors[0])
    np.testing.assert_allclose(jax.jit(fn)(1.),exact_nc_area(1.,opts),rtol=1e-12)
    np.testing.assert_allclose(jax.jacfwd(fn)(1.),jax.grad(lambda e:exact_nc_area(e,opts))(1.),rtol=2e-11,atol=1e-13)
    np.testing.assert_allclose(jax.jacrev(fn)(1.),jax.grad(lambda e:exact_nc_area(e,opts))(1.),rtol=2e-11,atol=1e-13)


def test_invalid_inputs_survive_threshold_zero(monkeypatch):
    monkeypatch.setattr(model.projection,'outgoing_density',constant_child)
    opts=options();rule=gauss_legendre(2)
    for e in (.01,1.):
        r=model.integral(e,rule,rule,**(opts|{'target_mass':jnp.nan}))
        assert r.value_status[0]==Status.INVALID_INPUT and np.isnan(r.total)
    r=model.integral(.01,rule,rule,**opts)
    assert r.value_status[0]==Status.PHYSICAL_ZERO and r.total==0
    assert jax.grad(lambda e:model.integral(e,rule,rule,**opts).total)(.01)==0


def test_child_failure_and_malformed_rules(monkeypatch):
    opts=options();rule=gauss_legendre(2)
    monkeypatch.setattr(model.projection,'outgoing_density',lambda *a,**k:child.Result(jnp.nan,jnp.asarray(Status.INVALID_INPUT),jnp.asarray(Status.INVALID_INPUT),jnp.nan))
    r=model.integral(1.,rule,rule,**opts)
    assert r.value_status[0]==Status.INVALID_INPUT and np.isnan(r.total)
    with pytest.raises(ValueError):model.integral(1.,(jnp.array([]),jnp.array([])),rule,**opts)
    r=model.integral(1.,(jnp.array([0.]),jnp.array([1.])),rule,**opts)
    assert r.value_status[0]==Status.INVALID_INPUT

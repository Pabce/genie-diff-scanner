import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import bardin_quadrature as q


def test_native_numeric_domain_endpoints_preserve_value_but_not_two_sided_derivative():
    for z in (-1e5,0.,1.):
        result=jax.jit(q.native_li2)(z)
        assert bool(result.defined) and np.isfinite(result.value)
        assert not bool(result.derivative_branch_defined)
    for z in (-1e5-1.,1.0001,np.nan,np.inf):
        result=q.native_li2(z)
        assert not bool(result.defined) and np.isnan(result.value)


def test_second_panel_acceptance_tie_is_not_certified(monkeypatch):
    def rule(z,lo,hi):
        whole=(hi-lo)>.9
        return q.EmbeddedRule(jnp.asarray(1.),jnp.asarray(2. if whole else .5),
                              jnp.asarray(1.),jnp.asarray(3.),jnp.asarray(.01))
    monkeypatch.setattr(q,'embedded_rule',rule)
    # A fresh wrapper prevents reuse of the first test's trace, which predates
    # the deliberately injected estimator tie.
    result=jax.jit(lambda z:q.native_li2(z))(-.5)
    assert bool(result.defined) and int(result.panels)==2
    assert float(result.estimated_error)==1.
    assert not bool(result.derivative_branch_defined)


def test_conditioned_mesh_switch_and_tiny_arguments_are_not_certified():
    # Native adjacent-float switch bracket and a wider guard neighborhood.
    # The native/JAX error estimators differ more than an unconditioned eps test.
    for z in (-1250.9109818892541,-1250.9109818892540,-1250.910981889254+1e-8,
              -1250.910981889254-1e-8,-1e-8,1e-8):
        result=q.native_li2(z)
        assert bool(result.defined) and np.isfinite(result.value)
        assert not bool(result.derivative_branch_defined)
    for z in (-1000.,-2000.,-.5,.5):
        assert bool(q.native_li2(z).derivative_branch_defined)

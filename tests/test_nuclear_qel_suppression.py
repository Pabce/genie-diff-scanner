import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from diff_xsec.models.nuclear_qel_suppression import rqefg
from diff_xsec.core.contracts import Status


def test_native_branch_values_and_vectorization():
    path=Path(__file__).parents[1]/'audit/full-port-execution-2026-10-31/mec-general/empirical-nc-pilot-v1/rqefg-points.json'
    fixture=json.loads(path.read_text());rows=jnp.asarray(fixture['rows'],dtype=jnp.float64)
    result=jax.jit(jax.vmap(lambda x:rqefg(*x[:4],pmax=x[4])))(rows)
    np.testing.assert_allclose(result.value,[r['value'] for r in fixture['native']],rtol=3e-12,atol=2e-14)
    assert np.all(np.asarray(result.value_status)<=Status.PHYSICAL_ZERO)


def test_forward_reverse_and_native_input_derivatives_agree():
    x=jnp.array([.12,.938272081,.242,.259,.5])
    fn=lambda x:rqefg(*x[:4],pmax=x[4]).value
    np.testing.assert_allclose(jax.jacfwd(fn)(x),jax.jit(jax.jacrev(fn))(x),rtol=3e-12,atol=2e-13)
    path=Path(__file__).parents[1]/'audit/full-port-execution-2026-10-31/mec-general/empirical-nc-pilot-v1/rqefg-derivatives.json'
    for check in json.loads(path.read_text()):
        assert abs(float(jax.jacfwd(fn)(x)[check['coordinate']])-check['native_fd'])*float(x[check['coordinate']])<2e-8


def test_invalid_inputs_and_native_singular_endpoint_remain_distinct():
    assert rqefg(-.1,.938,.22,.22).value_status==Status.INVALID_INPUT
    assert rqefg(.1,.938,.6,.22).value_status==Status.INVALID_INPUT
    assert rqefg(.1,.938,.22,jnp.nan).value_status==Status.INVALID_INPUT
    singular=rqefg(0.,.938,.22,.22)
    assert singular.value_status==Status.UNQUALIFIED and np.isnan(singular.value)


def test_open_saturated_branch_has_zero_forward_reverse_derivatives():
    fn=lambda x:rqefg(*x[:4],pmax=x[4]).value
    for q2 in (1.,1e100,1e200):
        x=jnp.array([q2,.938,.22,.22,.5]);result=rqefg(*x[:4],pmax=x[4])
        assert result.value==1. and result.value_status==Status.OK
        np.testing.assert_array_equal(jax.jit(jax.jacfwd(fn))(x),jnp.zeros(5))
        np.testing.assert_array_equal(jax.jit(jax.jacrev(fn))(x),jnp.zeros(5))


def test_join_is_explicitly_not_a_qualified_derivative():
    mass=.938;q=.5+.22;q2=2*q*q/(np.sqrt(1+(q/mass)**2)+1)
    result=rqefg(q2,mass,.22,.22)
    assert result.value_status<=Status.PHYSICAL_ZERO
    assert result.gradient_status==Status.UNDEFINED_DERIVATIVE

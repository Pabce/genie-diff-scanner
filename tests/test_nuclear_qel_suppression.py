import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models.nuclear_qel_suppression import rqefg
from genie_diff_scanner.core.contracts import Status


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


def test_equal_species_tail_roundoff_preserves_native_arithmetic_and_strict_status():
    # Exact linked C12 outer-shell witness. Native binary64 returned one here.
    row = jnp.asarray([.23833868883821505, .9208423400222157, .0051157414350013804])
    def result(x, allow):
        q2, mass, kf = x
        return rqefg(q2, mass, kf, kf, qualify_tail_upper_roundoff=allow)

    strict = jax.jit(lambda x: result(x, False))(row)
    elastic = jax.jit(lambda x: result(x, True))(row)
    np.testing.assert_array_equal(elastic.value, strict.value)
    np.testing.assert_allclose(strict.value, 1., rtol=1e-15)
    assert strict.value_status == (Status.UNQUALIFIED if strict.value > 1 else Status.OK)
    assert elastic.value_status == Status.OK
    for derivative in (jax.jacfwd, jax.jacrev):
        fn = lambda x: result(x, False).value
        guarded = lambda x: result(x, True).value
        np.testing.assert_array_equal(jax.jit(derivative(fn))(row), jax.jit(derivative(guarded))(row))

    assert rqefg(.1,.938,.6,.6,qualify_tail_upper_roundoff=True).value_status == Status.INVALID_INPUT
    assert rqefg(0.,.938,.22,.22,qualify_tail_upper_roundoff=True).value_status == Status.UNQUALIFIED


def test_named_table_tail_roundoff_preserves_the_raw_response():
    # This active node in the generated BR energy-bin fixture is one ULP
    # above unity in both standalone and linked native binary64.
    row = jnp.asarray([.4605004685892212,.8557383196156627,.229998])
    def law(x, eligible):
        q2,mass,k = x
        return rqefg(q2,mass,k,k,qualify_tail_upper_roundoff=eligible)
    strict = jax.jit(lambda x:law(x,False))(row)
    admitted = jax.jit(lambda x:law(x,True))(row)
    assert admitted.value_status == Status.OK
    assert strict.value_status == (Status.UNQUALIFIED if strict.value>1. else Status.OK)
    np.testing.assert_array_equal(admitted.value,strict.value)
    for derivative in (jax.jacfwd,jax.jacrev):
        strict_op = jax.jit(derivative(lambda x:law(x,False).value))
        admitted_op = jax.jit(derivative(lambda x:law(x,True).value))
        np.testing.assert_array_equal(admitted_op(row),strict_op(row))


def test_tail_roundoff_opt_in_leaves_unequal_species_strict():
    witnesses = (
        (.23833868883821505, .9208423400222157, .0051157414350013804),
        (.5054531587768799, .91709667912652582, .26249155601602092),
    )
    rows = jnp.asarray([[q2, mass, k, np.nextafter(k, np.inf)]
                        for q2, mass, k in witnesses])
    for strict, guarded in zip(
        jax.jit(jax.vmap(lambda x:rqefg(*x)))(rows),
        jax.jit(jax.vmap(lambda x:rqefg(*x,qualify_tail_upper_roundoff=True)))(rows),
        strict=True,
    ):
        np.testing.assert_array_equal(strict,guarded)


def test_equal_species_terminal_tail_above_half_the_native_cutoff():
    # The first contact is a linked C12 SRC=0 ring node.
    cutoff = .5
    q = .8 - 1e-12
    rows = (
        jnp.asarray([.5054531587768799, .91709667912652582, .26249155601602092]),
        jnp.asarray([2*q*q/(np.hypot(1.,q/.938)+1), .938, .3]),
    )

    def law(x, allow):
        q2, mass, k = x
        return rqefg(q2, mass, k, k, qualify_tail_upper_roundoff=allow)

    for row in rows:
        q2, mass, k = np.asarray(row)
        q3 = np.sqrt(q2) * np.hypot(1., np.sqrt(q2)/(2*mass))
        assert 2*k > cutoff
        assert max(2*k,cutoff-k) < q3 < cutoff+k
        strict = jax.jit(lambda x:law(x,False))(row)
        guarded = jax.jit(lambda x:law(x,True))(row)
        np.testing.assert_array_equal(strict.value,guarded.value)
        assert strict.value_status == (Status.UNQUALIFIED if strict.value>1. else Status.OK)
        assert guarded.value_status == guarded.gradient_status == Status.OK
        for derivative in (jax.jacfwd,jax.jacrev):
            raw = jax.jit(derivative(lambda x:law(x,False).value))
            qualified = jax.jit(derivative(lambda x:law(x,True).value))
            np.testing.assert_array_equal(raw(row),qualified(row))

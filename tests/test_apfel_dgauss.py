import math
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.numerics.apfel_dgauss import integrate


def test_polynomial_forward_reverse_and_empty():
    fn = lambda x: 2*x**6-3*x**3+5
    exact = 2/7-3/4+5
    for a,b,sign in ((0.,1.,1),(1.,0.,-1)):
        result = jax.jit(lambda:integrate(fn,a,b,tolerance=1e-12))()
        assert bool(result.accepted) and result.panels==1
        np.testing.assert_allclose(result.value,sign*exact,rtol=2e-15)
        assert not bool(result.gradient_defined)
    empty=integrate(fn,.2,.2)
    assert bool(empty.accepted) and empty.value==0 and empty.panels==0


def test_refined_exponential_and_explicit_cap():
    result = integrate(lambda x:jnp.exp(12*x),0.,1.,tolerance=1e-12)
    assert bool(result.accepted) and result.panels>1
    np.testing.assert_allclose(result.value,math.expm1(12)/12,rtol=2e-14)
    failed = integrate(lambda x:jnp.exp(12*x),0.,1.,tolerance=1e-12,max_iterations=1)
    assert not bool(failed.accepted) and failed.failure==3 and np.isnan(failed.value)


def test_nonfinite_and_invalid_are_not_physical_zero():
    failed=integrate(lambda x:jnp.nan,0.,1.)
    assert failed.failure==2 and np.isnan(failed.value)
    for tolerance in (0.,-1.,jnp.nan):
        failed=integrate(lambda x:x,0.,1.,tolerance=tolerance)
        assert failed.failure==1 and np.isnan(failed.value)
    with pytest.raises(ValueError):
        integrate(lambda x:x,0.,1.,max_iterations=0)

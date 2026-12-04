from decimal import Decimal, localcontext
import math

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import apfel_zm_convolution as c


def knots(step=.5, n=4, degree=3):
    return jnp.exp(step*(jnp.arange(n+degree+1)-n)).at[n].set(1.)


def analytic_first_cell_moment(power, step, degree):
    # Integral of y**power * product_{j=1}^degree(1+log(y)/(step*j))
    # over exp(-step)<y<1, from incomplete exponential moments. Decimal
    # avoids cancellation in the closed form; no numerical quadrature used.
    with localcontext() as context:
        context.prec = 70
        h, q = Decimal(str(step)), Decimal(power+1)
        coefficients = [Decimal(1)]
        for j in range(1,degree+1):
            updated = [Decimal(0)]*(len(coefficients)+1)
            for k,value in enumerate(coefficients):
                updated[k] += value
                updated[k+1] += value/(h*j)
            coefficients = updated
        result = Decimal(0)
        for k, coefficient in enumerate(coefficients):
            tail = sum((q*h)**j/Decimal(math.factorial(j)) for j in range(k+1))
            moment = Decimal((-1)**k*math.factorial(k))/q**(k+1)*(1-(-q*h).exp()*tail)
            result += coefficient*moment
        return float(result)


def test_first_cell_closed_form_moments_and_plus_cancellation():
    step, degree = .5,3
    row = np.asarray(c.first_row(knots(step),step,degree,order=64))[0]
    cf, tr = 4/3,.5
    m0,m1,m2 = [analytic_first_cell_moment(k,step,degree) for k in range(3)]
    np.testing.assert_allclose(row[2],4*cf*m1,rtol=2e-13)
    np.testing.assert_allclose(row[3],16*tr*(m1-m2),rtol=2e-13)
    # C2-C3 cancels identical singular/local terms, leaving 2CF(1+y).
    np.testing.assert_allclose(row[0]-row[4],2*cf*(m0+m1),rtol=2e-12)


def test_invalid_input_cannot_be_a_zero_convolution():
    good = knots()
    for bad, step in ((good.at[0].set(jnp.nan),.5),
                      (good.at[2].set(good[1]),.5),
                      (good.at[4].set(.99),.5),(good,0.),(good,jnp.inf)):
        assert np.isnan(np.asarray(c.first_row(bad,step,3,order=8))).all()


def test_unsupported_static_rule_rejected():
    for degree, order in ((2,32),(3,1),(5,129),(3,3.5)):
        with pytest.raises(ValueError):
            c.first_row(knots(),.5,degree,order=order)

from decimal import Decimal,localcontext
import math
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import apfel_zm_log_convolution as c
from genie_diff_scanner.models.apfel_zm_coefficients import Constants


def test_closed_form_cubic_first_cell_moments():
    # For h=1/2, the first basis is 1+11log(y)/3+4log²(y)+4log³(y)/3.
    with localcontext() as context:
        context.prec=70
        coeff=[Decimal(1),Decimal(11)/3,Decimal(4),Decimal(4)/3]
        moments=[]
        for power in (0,1,2):
            q=Decimal(power+1);h=Decimal('.5');total=Decimal(0)
            for k,a in enumerate(coeff):
                tail=sum((q*h)**j/Decimal(math.factorial(j)) for j in range(k+1))
                total+=a*Decimal((-1)**k*math.factorial(k))/q**(k+1)*(1-(-q*h).exp()*tail)
            moments.append(float(total))
    row=np.asarray(c.first_row(.5,4,3))[0];m0,m1,m2=moments
    np.testing.assert_allclose(row[2],16/3*m1,rtol=2e-13)
    np.testing.assert_allclose(row[3],8*(m1-m2),rtol=2e-13)
    np.testing.assert_allclose(row[0]-row[4],8/3*(m0+m1),rtol=2e-12)


def test_plus_endpoint_evaluation_retains_small_one_minus_y():
    t=1e-20
    values=c._coefficients_log(jnp.asarray(t),Constants())
    assert np.isfinite(values).all()
    with localcontext() as context:
        context.prec=70
        td=Decimal('1e-20');one=1-(-td).exp();singular=Decimal(8)/3*(2*one.ln()-Decimal('1.5'))/one
    np.testing.assert_allclose(values[1],float(singular),rtol=3e-15)


def test_invalid_rule_and_step():
    for step in (0.,-1.,jnp.inf,jnp.nan,1000.):
        assert np.isnan(c.first_row(step,4,3,order=8)).all()
    with pytest.raises(ValueError):c.first_row(.5,4,2)
    with pytest.raises(ValueError):c.first_row(.5,4,3,order=1)

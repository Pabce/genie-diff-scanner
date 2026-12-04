import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.core import Prediction,Status
from genie_diff_scanner.models import strange_kaon_channel_sum as model

def p(v,s=Status.OK,g=Status.UNQUALIFIED,error=jnp.nan):
    return Prediction(jnp.asarray([v]),jnp.asarray([s]),jnp.asarray([g]),jnp.asarray([error]))

def test_required_components_fixed_order_and_no_extra_counts():
    out=model.combine(dict(PP=p(5.),NN=p(2.),NP=p(3.)))
    assert out.total==10
    np.testing.assert_array_equal(out.values,[2.,3.,5.])
    np.testing.assert_array_equal(out.value_status,[0,0,0])
    with pytest.raises(ValueError):model.combine(dict(NN=p(2.),NP=p(3.)))

@pytest.mark.parametrize('status',[Status.INVALID_INPUT,Status.UNSUPPORTED,Status.NONCONVERGED,Status.UNQUALIFIED])
def test_failure_not_hidden_by_zero_or_successful_channels(status):
    out=model.combine(dict(NN=p(2.),NP=p(-3.,status),PP=p(0.,Status.PHYSICAL_ZERO)))
    assert np.isnan(out.total)
    np.testing.assert_array_equal(out.values,[2.,-3.,0.])
    np.testing.assert_array_equal(out.value_status,[0,status,1])

def test_all_six_linear_operators_and_physical_zero():
    fn=lambda v:model.combine({k:p(jnp.sum(v*v)*(i+1)) for i,k in enumerate(model.REACTIONS)}).total
    v=jnp.arange(1.,7.);jac=jax.jacfwd(fn)(v)
    np.testing.assert_allclose(jac,12*v)
    assert model.combine({k:p(0.,Status.PHYSICAL_ZERO) for k in model.REACTIONS}).total==0

def test_undefined_gradient_and_each_error_are_preserved():
    out=model.combine(dict(NN=p(2.,g=Status.UNQUALIFIED,error=.1),NP=p(3.,g=Status.UNDEFINED_DERIVATIVE,error=.2),PP=p(5.,g=Status.UNQUALIFIED,error=.3)))
    assert out.total==10
    np.testing.assert_array_equal(out.gradient_status,[Status.UNQUALIFIED,Status.UNDEFINED_DERIVATIVE,Status.UNQUALIFIED])
    np.testing.assert_array_equal(out.errors,[.1,.2,.3])

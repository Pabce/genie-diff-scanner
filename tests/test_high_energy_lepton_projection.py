import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import high_energy_born as born,high_energy_lepton as density,high_energy_lepton_projection as model
from genie_diff_scanner.core.contracts import Target,Status

C=born.Constants(1.16639e-5,80.385,91.1876,2.07002,2.48009)
OPTIONS=dict(constants=C,electron_mass=.0005109989461,outgoing_mass=.13957039,target=Target(1000060120,12,6))
CHANNEL=density.Channel('GLRES',-12,'CC',211)


def test_hadronic_boundary_moves_with_wmin():
    lo,hi,zeta,s=model.inner_limits({'Xsec-Wmin':2.},CHANNEL,1e4,.2,**{k:v for k,v in OPTIONS.items() if k!='target'})
    np.testing.assert_allclose(s*(1-hi**(1/zeta)),4.,rtol=2e-14)
    derivative=jax.grad(lambda cut:model.inner_limits({'Xsec-Wmin':cut},CHANNEL,1e4,.2,**{k:v for k,v in OPTIONS.items() if k!='target'})[1])(2.)
    assert derivative<0 and np.isfinite(derivative)


def test_closed_hadronic_support_zero_but_bad_cut_invalid():
    good=model.prediction({'Xsec-Wmin':10.},CHANNEL,1e4,.2,order=4,**OPTIONS)
    bad=model.prediction({'Xsec-Wmin':jnp.nan},CHANNEL,1e4,.2,order=4,**OPTIONS)
    assert good.value_status[0]==Status.PHYSICAL_ZERO and good.values[0]==0
    assert bad.value_status[0]==Status.INVALID_INPUT and np.isnan(bad.values[0])


def test_clipped_zero_power_has_finite_zero_tangent():
    assert jax.grad(lambda z:model._positive_power(0.,z))(.1)==0
    assert jax.grad(lambda x:model._positive_power(x,.1))(0.)==0

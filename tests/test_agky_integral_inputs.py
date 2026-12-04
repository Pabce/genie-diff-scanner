import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.core import Current
from genie_diff_scanner.models import agky_integrals,agky_kno

P={k:1. for k in agky_kno.KEYS}
P.update(Wcut=1.7)
OPTS=dict(probe_pdg=14,hit_pdg=2212,current=Current.CC)


def test_empty_integral_keeps_finite_parameter_contract():
    fn=jax.jit(lambda p:agky_integrals.histogram_integral(p,(1.1,1.1),order=4,**OPTS))
    np.testing.assert_array_equal(fn(P),np.zeros(17))
    for key in agky_kno.KEYS:
        for invalid in (jnp.nan,jnp.inf,-jnp.inf):
            assert np.all(np.isnan(fn({**P,key:invalid}))),key
    gradient=jax.grad(lambda p:jnp.sum(fn(p)))(P)
    assert all(v==0 for v in gradient.values())


def test_empty_integral_keeps_finite_constants_contract():
    fn=jax.jit(lambda m:agky_integrals.histogram_integral(P,(1.1,1.1),order=4,constants=agky_kno.Constants(proton_mass=m),**OPTS))
    assert np.all(np.isnan(fn(jnp.nan)))

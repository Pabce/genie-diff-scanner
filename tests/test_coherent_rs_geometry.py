"""Analytic native-rectangle/PCAC area tests, independent of RS density."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import coherent_rs as m

C=m.Constants(1.16639e-5,.938918747,.13957018,.1349766,5.067730717679395,2.5681894626911315,1e-6)
TABLE=m.PionTable(jnp.ones(60),jnp.ones(60),-.975,.05,.1059)


def exact_area(energy,ml,pcac):
    eps=C.epsilon;low=C.pion_mass/energy+eps;high=1-ml/energy-eps;top=1-eps
    if not pcac:return (top-eps)*(high-low)
    a=ml*ml/(2*C.nucleon_mass*energy)
    high=jnp.minimum(high,1-a/top)
    crossing=jnp.clip(1-a/eps,low,high)
    return (top-eps)*(crossing-low)+top*(high-crossing)+a*jnp.log((1-high)/(1-crossing))


@pytest.mark.parametrize('ml,pcac',[(.0005109989461,True),(.1056583745,True),(.1056583745,False)])
def test_native_measure_and_energy_derivative_match_closed_form_area(ml,pcac):
    def numerical(e):
        nodes=m.nodes(e,target_mass=11.17,lepton_mass=ml,current='CC',modified_pcac=pcac,table=TABLE,constants=C,y_order=48,x_order=16)
        return jnp.sum(nodes.weights)
    value,gradient=jax.jit(jax.value_and_grad(numerical))(1.)
    expected,derivative=jax.value_and_grad(lambda e:exact_area(e,ml,pcac))(1.)
    np.testing.assert_allclose(value,expected,rtol=2e-12,atol=1e-14)
    np.testing.assert_allclose(gradient,derivative,rtol=2e-11,atol=1e-14)
    if ml<.001 and pcac:
        crossing=1-ml*ml/(2*C.nucleon_mass*C.epsilon)
        assert C.pion_mass+C.epsilon<crossing<1-ml-C.epsilon

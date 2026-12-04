"""The CDF direction partition preserves the original isotope/threshold law."""
from dataclasses import replace
import jax
jax.config.update('jax_enable_x64',True)
import numpy as np
import jax.numpy as jnp
from genie_diff_scanner.models import nuclear_qel_vertex_orientation as orientation
from genie_diff_scanner.models import nuclear_qel_com as com,nuclear_general as nuclear
from genie_diff_scanner.models import nuclear_vertex_cdf as cdf


def test_pauli_cdf_direction_joins_preserve_uniform_moments_and_live_mass():
    target=nuclear.Target(12,6,True);spec=com.Spec(target,14,'UseNuclearModel',False)
    law=cdf.PauliMeasure(1.4,nuclear.Target(12,6,False))
    initial=com.State(jnp.array([.16,0.,0.]),.0317,11.1748631,10.2540193,11.1916902,0.,0.,0.)
    for energy in (.13,.8):
        rule=orientation.rule(initial,.16,spec,energy,law,order=8)
        assert rule.valid
        high=2*rule.threshold_fraction-1
        for power in range(5):
            expected=(high**(power+1)-(-1.)**(power+1))/(2*(power+1))
            np.testing.assert_allclose(rule.weights@(rule.cosine**power),expected,rtol=2e-13,atol=2e-15)
        coarse=orientation.rule(initial,.16,spec,energy,law,order=2)
        np.testing.assert_allclose(coarse.weights.sum(),coarse.threshold_fraction,rtol=2e-14,atol=2e-15)
    def masses(energy):
        rule=orientation.rule(initial,.16,spec,energy,law,order=2)
        return jnp.array([rule.weights.sum(),rule.threshold_fraction])
    derivatives=jax.jit(jax.jacfwd(masses))(.13)
    np.testing.assert_allclose(derivatives[0],derivatives[1],rtol=2e-13,atol=2e-15)

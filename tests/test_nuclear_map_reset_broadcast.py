"""An off-asset joint Prob keeps the ordinary vectorized p,w contract."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np

from genie_diff_scanner.models import nuclear_general as nuclear, nuclear_map as mapping


def resolved(name,target):
    return mapping.resolve_child(mapping.Selection(mapping.Algorithm('genie::'+name,'Default'),
        'IntegralNuclearModel'),{'FermiMomentumTable':'Default','UseRFGMomentumCutoff':True,
        'UseRFGRemovalE':True,'RFG-MomentumCutOff':.65},target)


def test_joint_reset_probability_preserves_mesh_and_scalar_broadcast():
    child=resolved('SpectralFunc',nuclear.Target(13,6))
    call=jax.jit(lambda p,w:mapping.public_probability(child,p,w,1.3))
    p=jnp.array([[.1],[.4]])
    w=jnp.array([.01,.02,.03])
    np.testing.assert_array_equal(call(p,w),np.zeros((2,3)))
    np.testing.assert_array_equal(call(.1,w),np.zeros(3))
    # The native missing-target lookup returns before consulting coordinates.
    np.testing.assert_array_equal(call(jnp.nan,w),np.zeros(3))
    derivative=jax.jacfwd(lambda x:call(x,w))(p)
    np.testing.assert_array_equal(derivative,np.zeros((2,3,2,1)))


def test_one_dimensional_reset_still_ignores_removal_shape():
    child=resolved('SpectralFunc1d',nuclear.Target(40,18))
    value=mapping.public_probability(child,jnp.array([.1,.4]),jnp.ones((3,1)),1.3)
    np.testing.assert_array_equal(value,np.zeros(2))

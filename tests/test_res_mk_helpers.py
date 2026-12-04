import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import res_mk_resonance as resonance


def test_spin_half_wigner_selection_and_azimuthal_harmonic_content():
    value=resonance.wigner(jnp.array([-.7,.2,.8]),1)
    assert value.shape==(3,4,2,2)
    # spin 1/2 cannot carry the transverse |lambda|=3/2 amplitude.
    np.testing.assert_array_equal(value[:,0,:,1],0.)
    np.testing.assert_array_equal(value[:,1,:,0],0.)
    phases=np.array([[[base-l2-l1 for l1 in range(2)] for l2 in range(2)] for base in (0,2,1,1)])
    delta=phases[:,None,:,:]-phases[None,:,:,:]
    assert np.max(abs(delta))==2
    grid=np.arange(4)*np.pi/2
    sums=np.exp(1j*grid[:,None]*np.arange(-2,3)[None,:]).mean(axis=0)
    np.testing.assert_allclose(sums,[0,0,1,0,0],atol=2e-16)

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.assets.tensors import Tensor
from genie_diff_scanner.models.tensor_weak import kinematics, rosenbluth_contraction


def test_guard_and_contraction_incident_mass_conventions_differ():
    k=kinematics(1.,.6,.8,.2,.1)
    kf=np.sqrt(.6**2+2*.6*.1);ki=np.sqrt(1-.2**2)
    np.testing.assert_allclose(k.guard_q3,np.sqrt(1+kf*kf-2*kf*.8))
    np.testing.assert_allclose(k.tensor_q3,np.sqrt(ki*ki+kf*kf-2*ki*kf*.8))
    assert k.guard_q3!=k.tensor_q3


def test_antisymmetric_response_flips_for_antineutrinos():
    axis=jnp.array([0.,1.]);tensor=Tensor(axis,axis,jnp.broadcast_to(jnp.array([.4,.1,1.,-.3,.2]),(2,2,5)))
    def sigma(probe):return rosenbluth_contraction(tensor,1.,.6,.8,0.,probe=probe,incident_mass=0.,final_mass=.1056583745,ckm_vud=.97417)
    assert sigma(14)>sigma(-14)>0
    tensor_symmetric=tensor._replace(values=tensor.values.at[:,:,3].set(0.))
    def symmetric(probe):return rosenbluth_contraction(tensor_symmetric,1.,.6,.8,0.,probe=probe,incident_mass=0.,final_mass=.1056583745,ckm_vud=.97417)
    np.testing.assert_allclose(symmetric(14),symmetric(-14),rtol=0,atol=0)
